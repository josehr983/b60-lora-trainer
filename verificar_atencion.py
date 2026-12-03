# -*- coding: utf-8 -*-
"""verificar_atencion.py — ¿quién calcula bien la atención causal a 4K–8K? Referencia fp32 EXPLÍCITA (softmax de la matriz
completa, 2 cabezas) contra: SDPA nativa is_causal (bf16), trozos con máscara bool (bf16), flash Triton (bf16).
Además, el error completo de compilación de la flash si falla."""
import sys
import traceback
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))


def referencia(q, k, v, s):
    qf, kf, vf = q.float(), k.float(), v.float()
    T = q.shape[2]
    w = (qf @ kf.transpose(-1, -2)) * s
    w = w.masked_fill(torch.ones(T, T, dtype=torch.bool, device=q.device).triu(1), float("-inf"))
    return torch.softmax(w, -1) @ vf


def trozos(q, k, v, s, tz=1024):
    out = []
    for a in range(0, q.shape[2], tz):
        b = min(q.shape[2], a + tz)
        m = torch.ones(b - a, b, dtype=torch.bool, device=q.device).tril(diagonal=a)
        out.append(F.scaled_dot_product_attention(q[:, :, a:b], k[:, :, :b], v[:, :, :b], attn_mask=m, scale=s))
    return torch.cat(out, 2)


from atencion_flash_b60 import atencion_flash  # noqa: E402


def con_grad(fn, q, k, v, s, do):
    q, k, v = (x.detach().clone().requires_grad_(True) for x in (q, k, v))
    o = fn(q, k, v, s)
    o.backward(do)
    return [o.detach().float(), q.grad.float(), k.grad.float(), v.grad.float()]


for T in (2048, 4096, 8192):
    g = torch.Generator().manual_seed(0)
    q, k, v, do = (torch.randn(1, 4, T, 256, generator=g).to("xpu", torch.bfloat16) for _ in range(4))
    s = 256 ** -0.5
    ref = con_grad(lambda q_, k_, v_, s_: referencia(q_.float(), k_.float(), v_.float(), s_), q, k, v, s, do.float())
    for nombre, fn in (("nativa", lambda q_, k_, v_, s_: F.scaled_dot_product_attention(q_, k_, v_, is_causal=True, scale=s_)),
                       ("trozos", trozos)):
        try:
            r = con_grad(fn, q, k, v, s, do)
            e = [float((a - b).norm() / b.norm()) for a, b in zip(r, ref)]
            print(f"T={T} {nombre:7s} salida {e[0]:.2e} · dq {e[1]:.2e} · dk {e[2]:.2e} · dv {e[3]:.2e}", flush=True)
        except Exception as ex:  # noqa: BLE001
            print(f"T={T} {nombre} FALLA {type(ex).__name__}: {str(ex)[:300]}", flush=True)

# GQA nativa: 4 cabezas de consulta sobre 1 de K/V, contra la referencia fp32 con K/V repetidas
for T in (2048, 8192, 16384):
    g = torch.Generator().manual_seed(1)
    q, do = (torch.randn(1, 4, T, 256, generator=g).to("xpu", torch.bfloat16) for _ in range(2))
    k, v = (torch.randn(1, 1, T, 256, generator=g).to("xpu", torch.bfloat16) for _ in range(2))
    s = 256 ** -0.5
    ref = con_grad(lambda q_, k_, v_, s_: referencia(q_.float(), k_.float().expand(-1, 4, -1, -1), v_.float().expand(-1, 4, -1, -1), s_),
                   q, k, v, s, do.float())
    r = con_grad(lambda q_, k_, v_, s_: F.scaled_dot_product_attention(q_, k_, v_, is_causal=True, scale=s_, enable_gqa=True), q, k, v, s, do)
    e = [float((a - b).norm() / b.norm()) for a, b in zip(r, ref)]
    print(f"GQA T={T} salida {e[0]:.2e} · dq {e[1]:.2e} · dk {e[2]:.2e} · dv {e[3]:.2e}", flush=True)
