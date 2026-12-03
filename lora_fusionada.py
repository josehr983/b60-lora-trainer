# -*- coding: utf-8 -*-
"""lora_fusionada.py — capa LoRA de PEFT con UNA sola multiplicación grande (misma cuenta, mismo dropout).

PEFT: y = x·Wᵀ + escala·B(A(dropout(x))) → escribe la salida de B entera ([N, O], p. ej. 8K × 9216 en el MLP), la multiplica
por la escala y la suma a la salida base: tres pasadas por memoria del tamaño de la salida, en cada capa, adelante y atrás.
Aquí: u = dropout(x)·Aᵀ (chico, [N, r]) y y = [x | escala·u] · [W | B]ᵀ en una sola GEMM (K = in + r).
Atrás (a mano): g = dy·[W | B] → dx = g[:, :in] ; du = escala·g[:, in:] ; d(dropout(x)) = du·A ; dA = duᵀ·dropout(x) ;
dB = dyᵀ·(escala·u). El dropout lo aplica el MISMO módulo de PEFT (misma máscara con la misma semilla); su gradiente lo
propaga autograd. W queda congelado (sin gradiente), como en LoRA.

  instalar()   reemplaza peft.tuners.lora.layer.Linear.forward (solo el caso simple: un adaptador, sin fusionar, sin variantes;
               cualquier otro caso usa el forward original de PEFT)."""
import torch


class _LoraLineal(torch.autograd.Function):
    """Precisión mixta estándar: A y B maestros en fp32 (PEFT los guarda así), cálculo en bf16 con acumulación fp32 en la GEMM,
    gradientes de A y B devueltos en fp32. PEFT, en cambio, pasa x a fp32 y hace las matmuls de LoRA en fp32 (sin XMX en la B60)
    y escribe la salida de B entera en fp32 ([N, O]) para sumarla."""

    @staticmethod
    def forward(ctx, x, xd, W, A, B, escala):
        sh = x.shape
        dt = W.dtype
        x2, xd2 = x.reshape(-1, sh[-1]), xd.reshape(-1, sh[-1]).to(dt)
        Ab, Bb = A.to(dt), B.to(dt)
        us = ((xd2 @ Ab.t()).float() * escala).to(dt)                # [N, r]
        y = torch.cat([x2, us], 1) @ torch.cat([W, Bb], 1).t()
        ctx.save_for_backward(xd2, us, W, Ab, Bb)
        ctx.escala, ctx.sh, ctx.dtx, ctx.dtxd, ctx.dtA = escala, sh, x.dtype, xd.dtype, A.dtype
        return y.reshape(*sh[:-1], W.shape[0]).to(x.dtype)

    @staticmethod
    def backward(ctx, dy):
        xd2, us, W, Ab, Bb = ctx.saved_tensors
        dt = W.dtype
        dy2 = dy.reshape(-1, W.shape[0]).to(dt)
        g = dy2 @ torch.cat([W, Bb], 1)                               # [N, in + r]
        k = W.shape[1]
        dx = g[:, :k]
        du = g[:, k:].float() * ctx.escala                            # dL/du en fp32
        dxd = du.to(dt) @ Ab                                          # dL/d dropout(x)
        dA = du.t() @ xd2.float()                                     # fp32 [r, in]
        dB = (dy2.t() @ us).float()                                   # [out, r]
        sh = ctx.sh
        return dx.reshape(sh).to(ctx.dtx), dxd.reshape(sh).to(ctx.dtxd), None, dA.to(ctx.dtA), dB.to(ctx.dtA), None


class _LoraLinealExacta(torch.autograd.Function):
    """Variante EXACTA: la salida va fusionada en bf16 (una sola GEMM: [x | escala·u]·[W | B]ᵀ, sin escribir la salida de B en
    fp32 ni sumarla aparte), pero u, du, dA, dB y d dropout(x) se calculan en fp32 como en PEFT (misma precisión de los
    gradientes de LoRA)."""

    @staticmethod
    def forward(ctx, x, xd, W, A, B, escala):
        sh = x.shape
        dt = W.dtype
        x2 = x.reshape(-1, sh[-1])
        xd32 = xd.reshape(-1, sh[-1]).float()
        u32 = xd32 @ A.float().t()                                    # [N, r] fp32 (como PEFT)
        us = (u32 * escala).to(dt)
        y = torch.cat([x2, us], 1) @ torch.cat([W, B.to(dt)], 1).t()
        ctx.save_for_backward(xd.reshape(-1, sh[-1]), u32, W, A, B)
        ctx.escala, ctx.sh, ctx.dtx, ctx.dtxd = escala, sh, x.dtype, xd.dtype
        return y.reshape(*sh[:-1], W.shape[0]).to(x.dtype)

    @staticmethod
    def backward(ctx, dy):
        xd2, u32, W, A, B = ctx.saved_tensors
        dt = W.dtype
        dy2 = dy.reshape(-1, W.shape[0])
        dx = dy2.to(dt) @ W                                           # camino base en bf16 (como la capa base)
        dy32 = dy2.float()
        du = (dy32 @ B.float()) * ctx.escala                          # fp32
        dxd = du @ A.float()                                          # fp32
        dA = du.t() @ xd2.float()
        dB = (dy32.t() @ u32) * ctx.escala
        sh = ctx.sh
        return dx.reshape(sh).to(ctx.dtx), dxd.reshape(sh).to(ctx.dtxd), None, dA.to(A.dtype), dB.to(B.dtype), None


def _partir(t):
    """fp32 → (alto, bajo) en bf16: alto + bajo ≈ t con ~16 bits de mantisa (precisión casi fp32 usando GEMM bf16)."""
    hi = t.to(torch.bfloat16)
    return hi, (t - hi.float()).to(torch.bfloat16)


def _mm32(a, b):
    return torch.mm(a, b, out_dtype=torch.float32)


class _LoraLinealExacta2(torch.autograd.Function):
    """Variante EXACTA v2 (sin copias fp32 grandes): A y B (fp32) se parten en alto+bajo bf16 y las GEMM devuelven fp32
    (torch.mm out_dtype=float32, soportado en XPU): u, du, dA, dB con precisión ~fp32 como PEFT, sin crear dy.float() [N, O] ni
    x.float() [N, in]. Adelante: [x | escala·u]·[W | B]ᵀ si la salida es ancha; si la entrada es ancha, addmm sobre la salida.
    Atrás: dx = dy·W (como la capa base), sin concatenar."""

    @staticmethod
    def forward(ctx, x, xd, W, A, B, escala):
        sh = x.shape
        x2, xd2 = x.reshape(-1, sh[-1]), xd.reshape(-1, sh[-1])
        A_hi, A_lo = _partir(A.float())
        B_hi, B_lo = _partir(B.float())
        u32 = _mm32(xd2, A_hi.t()) + _mm32(xd2, A_lo.t())             # [N, r] ≈ xd·Aᵀ en fp32
        us = (u32 * escala).to(torch.bfloat16)
        if W.shape[0] >= W.shape[1]:                                  # salida ancha: una GEMM con K = in + r
            y = torch.cat([x2, us], 1) @ torch.cat([W, B_hi], 1).t()
        else:                                                         # entrada ancha: base + LoRA en el epílogo
            y = torch.addmm(us @ B_hi.t(), x2, W.t())
        ctx.save_for_backward(xd2, u32, W, A_hi, A_lo, B_hi, B_lo)
        ctx.escala, ctx.sh, ctx.dtA = escala, sh, A.dtype
        return y.reshape(*sh[:-1], W.shape[0])

    @staticmethod
    def backward(ctx, dy):
        xd2, u32, W, A_hi, A_lo, B_hi, B_lo = ctx.saved_tensors
        s = ctx.escala
        dy2 = dy.reshape(-1, W.shape[0]).to(torch.bfloat16)
        dx = dy2 @ W
        du = (_mm32(dy2, B_hi) + _mm32(dy2, B_lo)) * s                # [N, r] fp32
        du_hi, du_lo = _partir(du)
        dxd = _mm32(torch.cat([du_hi, du_lo, du_hi], 1), torch.cat([A_hi, A_hi, A_lo], 0)).to(torch.bfloat16)
        r = du.shape[1]
        dA2 = _mm32(torch.cat([du_hi, du_lo], 1).t(), xd2)
        dA = dA2[:r] + dA2[r:]
        u_hi, u_lo = _partir(u32)
        dB2 = _mm32(dy2.t(), torch.cat([u_hi, u_lo], 1))
        dB = (dB2[:, :r] + dB2[:, r:]) * s
        sh = ctx.sh
        return dx.reshape(sh), dxd.reshape(sh), None, dA.to(ctx.dtA), dB.to(ctx.dtA), None


MODO = {"variante": "exacta"}

_original = None


def instalar() -> str:
    global _original
    from peft.tuners.lora import layer as L
    if _original is not None:
        return "ya instalada"
    _original = L.Linear.forward

    def forward(self, x, *args, **kwargs):
        if (self.disable_adapters or self.merged or kwargs.get("adapter_names") is not None or len(self.active_adapters) != 1
                or self.base_layer.bias is not None or args):
            return _original(self, x, *args, **kwargs)
        ad = self.active_adapters[0]
        if ad not in self.lora_A or ad in getattr(self, "lora_variant", {}):
            return _original(self, x, *args, **kwargs)
        A, B = self.lora_A[ad].weight, self.lora_B[ad].weight
        W = self.base_layer.weight
        if W.dtype not in (torch.bfloat16, torch.float16) or x.dtype != W.dtype:
            return _original(self, x, *args, **kwargs)
        xd = self.lora_dropout[ad](x)
        f = {"exacta": _LoraLinealExacta, "exacta2": _LoraLinealExacta2}.get(MODO["variante"], _LoraLineal)
        return f.apply(x, xd, W, A, B, float(self.scaling[ad]))

    L.Linear.forward = forward
    return "LoRA fusionada instalada (peft.tuners.lora.layer.Linear.forward)"


def desinstalar() -> None:
    global _original
    if _original is not None:
        from peft.tuners.lora import layer as L
        L.Linear.forward = _original
        _original = None
