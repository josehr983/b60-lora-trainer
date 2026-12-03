# -*- coding: utf-8 -*-
"""probar_lora.py — LoRA fusionada vs PEFT original vs CPU fp64: salida y gradientes (x, A, B), sin dropout y CON dropout (misma
semilla → misma máscara), y tiempo adelante+atrás a N = 8.192 en las formas del Qwen3.5-4B."""
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lora_fusionada  # noqa: E402
lora_fusionada.MODO["variante"] = sys.argv[1] if len(sys.argv) > 1 else "exacta"
print("VARIANTE", lora_fusionada.MODO["variante"], flush=True)
from peft import LoraConfig, get_peft_model  # noqa: E402

FORMAS = {"gate/up (2560→9216)": (2560, 9216), "down (9216→2560)": (9216, 2560), "in_proj_qkv (2560→8192)": (2560, 8192)}


class Caja(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.lin = nn.Linear(i, o, bias=False)

    def forward(self, x):
        return self.lin(x)


def armar(i, o, p):
    torch.manual_seed(0)
    m = Caja(i, o).to("xpu", torch.bfloat16)
    m = get_peft_model(m, LoraConfig(r=32, lora_alpha=64, lora_dropout=p, target_modules=["lin"], init_lora_weights=False))
    with torch.no_grad():                                            # B ≠ 0 (si no, el gradiente de A es 0)
        for n, q in m.named_parameters():
            if "lora_" in n:
                q.copy_(torch.randn_like(q) * (0.02 if "lora_A" in n else 0.01))
    m.train()
    lin = m.base_model.model.lin
    print(f"  tipos: base {lin.base_layer.weight.dtype} · lora_A {lin.lora_A['default'].weight.dtype}", flush=True)
    return m


def correr(m, x, dy, semilla):
    for q in m.parameters():
        q.grad = None
    xx = x.clone().requires_grad_(True)
    torch.manual_seed(semilla)
    y = m(xx)
    y.backward(dy)
    lin = m.base_model.model.lin
    return [y.detach(), xx.grad, lin.lora_A["default"].weight.grad, lin.lora_B["default"].weight.grad]


def ref_fp64(m, x, dy):
    lin = m.base_model.model.lin
    W = lin.base_layer.weight.detach().double().cpu()
    A = lin.lora_A["default"].weight.detach().double().cpu().requires_grad_(True)
    B = lin.lora_B["default"].weight.detach().double().cpu().requires_grad_(True)
    xx = x.double().cpu().requires_grad_(True)
    y = xx @ W.t() + float(lin.scaling["default"]) * ((xx @ A.t()) @ B.t())
    y.backward(dy.double().cpu())
    return [y.detach(), xx.grad, A.grad, B.grad]


def rel(a, b):
    a, b = a.double().cpu(), b.double().cpu()
    return float((a - b).norm() / (b.norm() + 1e-300))


fallas = 0
for nombre, (i, o) in FORMAS.items():
    g = torch.Generator().manual_seed(1)
    x = torch.randn(2, 512, i, generator=g).to("xpu", torch.bfloat16)
    dy = torch.randn(2, 512, o, generator=g).to("xpu", torch.bfloat16)
    for p in (0.0, 0.05):
        m = armar(i, o, p)
        lora_fusionada.desinstalar()
        orig = correr(m, x, dy, 123)
        lora_fusionada.instalar()
        fus = correr(m, x, dy, 123)
        linea = f"{nombre} dropout {p}: "
        for nom, a, b in zip(("y", "dx", "dA", "dB"), fus, orig):
            e = rel(a, b)
            linea += f"{nom} fus-vs-peft {e:.1e} · "
            if e > 3e-2:
                fallas += 1
        if p == 0.0:
            ref = ref_fp64(m, x, dy)
            for nom, a, b, c in zip(("y", "dx", "dA", "dB"), fus, orig, ref):
                linea += f"{nom} vs fp64: fus {rel(a, c):.1e} / peft {rel(b, c):.1e} · "
                if rel(a, c) > 1.5 * rel(b, c) + 1e-3:
                    fallas += 1
        print(linea, flush=True)

# tiempo a N = 8.192 (adelante + atrás), con el dropout de la receta (0,05)
for nombre, (i, o) in FORMAS.items():
    g = torch.Generator().manual_seed(2)
    x = torch.randn(1, 8192, i, generator=g).to("xpu", torch.bfloat16)
    dy = torch.randn(1, 8192, o, generator=g).to("xpu", torch.bfloat16)
    m = armar(i, o, 0.05)
    res = []
    for etiqueta, poner in (("peft", lora_fusionada.desinstalar), ("fusionada", lora_fusionada.instalar)):
        poner()
        for _ in range(2):
            correr(m, x, dy, 5)
        torch.xpu.synchronize()
        t = time.time()
        for _ in range(10):
            correr(m, x, dy, 5)
        torch.xpu.synchronize()
        res.append(f"{etiqueta} {(time.time() - t) * 100:.2f} ms")
    print(f"TIEMPO {nombre}: " + " · ".join(res), flush=True)
print("LORA EQUIVALENTE" if not fallas else f"LORA CON {fallas} FALLAS", flush=True)
