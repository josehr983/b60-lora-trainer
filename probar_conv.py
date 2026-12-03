# -*- coding: utf-8 -*-
"""probar_conv.py — contra CPU fp64: (1) conv causal corta de fla (k=4, silu, con cu_seqlens) vs la de transformers (F.conv1d)
en la forma real del Qwen3.5-4B (8.192 canales), adelante y atrás (dx); (2) atención por trozos con máscara bool (la del
entrenador original) con el driver nuevo."""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from entrenar_b60 import parchar_autotune  # noqa: E402

parchar_autotune()
from fla.modules.convolution import causal_conv1d  # noqa: E402


def rel(a, b):
    a, b = a.detach().double().cpu(), b.detach().double().cpu()
    return float((a - b).norm() / (b.norm() + 1e-300))


g = torch.Generator().manual_seed(0)
C, lim = 8192, [0, 700, 1900, 2048, 3500]
T = lim[-1]
x = torch.randn(1, T, C, generator=g).bfloat16()
w = (torch.randn(C, 4, generator=g) * 0.3).bfloat16()
dy = torch.randn(1, T, C, generator=g).bfloat16()

# referencia fp64, segmento por segmento (conv causal + silu)
xc = x.double().requires_grad_(True)
yc = torch.cat([F.silu(F.conv1d(xc[:, a:b].transpose(1, 2), w.double().unsqueeze(1), None, padding=3, groups=C)[:, :, :b - a]).transpose(1, 2)
                for a, b in zip(lim, lim[1:])], 1)
yc.backward(dy.double())

cu = torch.tensor(lim, device="xpu", dtype=torch.int32)
xf = x.to("xpu").requires_grad_(True)
yf, _ = causal_conv1d(xf, w.to("xpu"), None, activation="silu", cu_seqlens=cu)
yf.backward(dy.to("xpu"))
xt = x.to("xpu").requires_grad_(True)
yt = torch.cat([F.silu(F.conv1d(xt[:, a:b].transpose(1, 2), w.to("xpu").unsqueeze(1), None, padding=3, groups=C)[:, :, :b - a]).transpose(1, 2)
                for a, b in zip(lim, lim[1:])], 1)
yt.backward(dy.to("xpu"))
torch.xpu.synchronize()
print(f"CONV vs fp64: fla salida {rel(yf, yc):.1e} dx {rel(xf.grad, xc.grad):.1e} · torch salida {rel(yt, yc):.1e} dx {rel(xt.grad, xc.grad):.1e}",
      flush=True)

# atención por trozos con máscara bool (16 cabezas, D=256) contra fp64
for T in (2048, 4096, 8192):
    q, k, v, do = (torch.randn(1, 4, T, 256, generator=g).bfloat16() for _ in range(4))
    qc, kc, vc = (t.double().requires_grad_(True) for t in (q, k, v))
    wq = (qc @ kc.transpose(-1, -2)) / 16
    wq = wq.masked_fill(torch.ones(T, T, dtype=torch.bool).triu(1), float("-inf"))
    oc = torch.softmax(wq, -1) @ vc
    oc.backward(do.double())
    qx, kx, vx = (t.to("xpu").requires_grad_(True) for t in (q, k, v))
    out = []
    for a0 in range(0, T, 1024):
        b0 = min(T, a0 + 1024)
        m = torch.ones(b0 - a0, b0, dtype=torch.bool, device="xpu").tril(diagonal=a0)
        out.append(F.scaled_dot_product_attention(qx[:, :, a0:b0], kx[:, :, :b0], vx[:, :, :b0], attn_mask=m, scale=1 / 16))
    ox = torch.cat(out, 2)
    ox.backward(do.to("xpu"))
    torch.xpu.synchronize()
    print(f"TROZOS T={T} vs fp64: salida {rel(ox, oc):.1e} · dq {rel(qx.grad, qc.grad):.1e} · dk {rel(kx.grad, kc.grad):.1e} · "
          f"dv {rel(vx.grad, vc.grad):.1e}", flush=True)
