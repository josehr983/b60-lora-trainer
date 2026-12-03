# -*- coding: utf-8 -*-
"""probar_normas.py — normas de Qwen3.5 (original de transformers) vs fusionadas (fla Triton) vs CPU fp64, adelante y atrás,
con formas reales (hidden 2560, q/k_norm 256, norma con compuerta 128) y tiempo a 8K tokens."""
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from entrenar_b60 import MODO, parchar_modelo  # noqa: E402

parchar_modelo("fla", "fla", "auto", 4096, 1024)
import transformers.models.qwen3_5.modeling_qwen3_5 as mq  # noqa: E402


def rel(a, b):
    a, b = a.detach().double().cpu(), b.detach().double().cpu()
    return float((a - b).norm() / (b.norm() + 1e-300))


g = torch.Generator().manual_seed(0)
fallas = 0
for D, N in ((2560, 4096), (256, 16 * 4096)):
    m = mq.Qwen3_5RMSNorm(D, eps=1e-6).to("xpu", torch.bfloat16)
    with torch.no_grad():
        m.weight.copy_(torch.randn(D, generator=g) * 0.1)
    m.weight.requires_grad_(False)
    x = torch.randn(N, D, generator=g).bfloat16()
    dy = torch.randn(N, D, generator=g).bfloat16()
    xc = x.double().requires_grad_(True)
    yc = xc * torch.rsqrt(xc.pow(2).mean(-1, keepdim=True) + 1e-6) * (1 + m.weight.double().cpu())
    yc.backward(dy.double())
    res = {}
    for modo in (0, 1):
        MODO["normas"] = modo
        xx = x.to("xpu").requires_grad_(True)
        y = m(xx)
        y.backward(dy.to("xpu"))
        res[modo] = (rel(y, yc), rel(xx.grad, xc.grad))
    print(f"RMSNorm D={D}: salida orig {res[0][0]:.1e} / fus {res[1][0]:.1e} · dx orig {res[0][1]:.1e} / fus {res[1][1]:.1e}", flush=True)
    fallas += res[1][0] > 1.5 * res[0][0] + 1e-4 or res[1][1] > 1.5 * res[0][1] + 1e-4

D, N = 128, 32 * 8192
m = mq.Qwen3_5RMSNormGated(D, eps=1e-6).to("xpu", torch.bfloat16)
with torch.no_grad():
    m.weight.copy_(1 + torch.randn(D, generator=g) * 0.1)
m.weight.requires_grad_(False)
x, z, dy = (torch.randn(N, D, generator=g).bfloat16() for _ in range(3))
xc, zc = x.double().requires_grad_(True), z.double().requires_grad_(True)
yc = xc * torch.rsqrt(xc.pow(2).mean(-1, keepdim=True) + 1e-6) * m.weight.double().cpu() * torch.nn.functional.silu(zc)
yc.backward(dy.double())
res = {}
for modo in (0, 1):
    MODO["normas"] = modo
    xx, zz = x.to("xpu").requires_grad_(True), z.to("xpu").requires_grad_(True)
    y = m(xx, zz)
    y.backward(dy.to("xpu"))
    res[modo] = (rel(y, yc), rel(xx.grad, xc.grad), rel(zz.grad, zc.grad))
print(f"Norma con compuerta: salida orig {res[0][0]:.1e} / fus {res[1][0]:.1e} · dx orig {res[0][1]:.1e} / fus {res[1][1]:.1e} · "
      f"dz orig {res[0][2]:.1e} / fus {res[1][2]:.1e}", flush=True)
fallas += any(res[1][i] > 1.5 * res[0][i] + 1e-4 for i in range(3))

# tiempo a 8K tokens (adelante + atrás)
for nombre, mod, entradas in (("RMSNorm 8K×2560", mq.Qwen3_5RMSNorm(2560).to("xpu", torch.bfloat16), lambda: (torch.randn(8192, 2560, device="xpu", dtype=torch.bfloat16, requires_grad=True),)),
                              ("compuerta 8K×32×128", m, lambda: tuple(torch.randn(8192 * 32, 128, device="xpu", dtype=torch.bfloat16, requires_grad=True) for _ in range(2)))):
    mod.weight.requires_grad_(False)
    ts = []
    for modo in (0, 1):
        MODO["normas"] = modo
        e = entradas()
        for _ in range(3):
            mod(*e).sum().backward()
        torch.xpu.synchronize(); t = time.time()
        for _ in range(10):
            mod(*e).sum().backward()
        torch.xpu.synchronize()
        ts.append((time.time() - t) * 100)
    print(f"TIEMPO {nombre}: original {ts[0]:.2f} ms · fusionada {ts[1]:.2f} ms", flush=True)
print("NORMAS EQUIVALENTES" if not fallas else f"NORMAS CON {fallas} FALLAS", flush=True)
