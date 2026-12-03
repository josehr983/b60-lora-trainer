# -*- coding: utf-8 -*-
"""probar_attn_varlen.py — atención causal de una CAJA entera en un kernel (fla parallel_attn con cu_seqlens) vs SDPA segmento por
segmento (validada contra CPU fp64 en banco_fp64.py). Formas Qwen3.5-4B: 16 cabezas de consulta, 4 de K/V, D=256, bf16.
Además, un segmento corto contra CPU fp64 directo."""
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from entrenar_b60 import parchar_autotune  # noqa: E402

parchar_autotune()
from fla.ops.attn.parallel import parallel_attn  # noqa: E402


def rel(a, b):
    a, b = a.detach().double().cpu(), b.detach().double().cpu()
    return float((a - b).norm() / (b.norm() + 1e-300))


def sdpa_segmentos(q, k, v, lim, s):
    # q [1,T,HQ,D] → [1,HQ,T,D]
    qt, kt, vt = (x.transpose(1, 2) for x in (q, k, v))
    o = torch.cat([F.scaled_dot_product_attention(qt[:, :, a:b], kt[:, :, a:b], vt[:, :, a:b], is_causal=True, scale=s, enable_gqa=True)
                   for a, b in zip(lim, lim[1:])], 2)
    return o.transpose(1, 2)


def correr(fn, q, k, v, do):
    q, k, v = (x.detach().clone().requires_grad_(True) for x in (q, k, v))
    o = fn(q, k, v)
    o.backward(do)
    return [o.detach(), q.grad, k.grad, v.grad]


rnd = random.Random(0)
casos = {"caja 16K, 16 ejemplos": [rnd.randint(400, 1600) for _ in range(16)], "caja 16K, 6 ejemplos": [rnd.randint(1500, 4000) for _ in range(6)],
         "22K, 1 ejemplo": [22270]}
s = 256 ** -0.5
g = torch.Generator().manual_seed(0)
for nombre, largos in casos.items():
    lim = [0]
    for n in largos:
        lim.append(lim[-1] + n)
    T = lim[-1]
    q = torch.randn(1, T, 16, 256, generator=g).to("xpu", torch.bfloat16)
    k = torch.randn(1, T, 4, 256, generator=g).to("xpu", torch.bfloat16)
    v = torch.randn(1, T, 4, 256, generator=g).to("xpu", torch.bfloat16)
    do = torch.randn(1, T, 16, 256, generator=g).to("xpu", torch.bfloat16)
    cu = torch.tensor(lim, device="xpu", dtype=torch.int32)
    fa = lambda q_, k_, v_: parallel_attn(q_, k_, v_, scale=s, cu_seqlens=cu)  # noqa: E731
    fs = lambda q_, k_, v_: sdpa_segmentos(q_, k_, v_, lim, s)  # noqa: E731
    rf, rs = correr(fa, q, k, v, do), correr(fs, q, k, v, do)
    err = " · ".join(f"{n_} {rel(a, b):.1e}" for n_, a, b in zip(("o", "dq", "dk", "dv"), rf, rs))
    ts = {}
    for et, fn in (("fla", fa), ("sdpa", fs)):
        correr(fn, q, k, v, do); torch.xpu.synchronize()
        t = time.time()
        for _ in range(3):
            correr(fn, q, k, v, do)
        torch.xpu.synchronize()
        ts[et] = (time.time() - t) / 3 * 1000
    print(f"{nombre} (T={T}): fla vs sdpa {err} · tiempo fla {ts['fla']:.1f} ms / sdpa {ts['sdpa']:.1f} ms", flush=True)

# un segmento contra CPU fp64
T = 700
q = torch.randn(1, T, 16, 256, generator=g).bfloat16()
k = torch.randn(1, T, 4, 256, generator=g).bfloat16()
v = torch.randn(1, T, 4, 256, generator=g).bfloat16()
do = torch.randn(1, T, 16, 256, generator=g).bfloat16()
qc, kc, vc = (x.double().requires_grad_(True) for x in (q, k, v))
w = (qc.transpose(1, 2) @ kc.transpose(1, 2).repeat_interleave(4, 1).transpose(-1, -2)) * s
w = w.masked_fill(torch.ones(T, T, dtype=torch.bool).triu(1), float("-inf"))
oc = (torch.softmax(w, -1) @ vc.transpose(1, 2).repeat_interleave(4, 1)).transpose(1, 2)
oc.backward(do.double())
cu = torch.tensor([0, T], device="xpu", dtype=torch.int32)
rf = correr(lambda q_, k_, v_: parallel_attn(q_, k_, v_, scale=s, cu_seqlens=cu), q.to("xpu"), k.to("xpu"), v.to("xpu"), do.to("xpu"))
print("fla vs CPU fp64 (T=700): " + " · ".join(f"{n_} {rel(a, b):.1e}" for n_, a, b in zip(("o", "dq", "dk", "dv"), rf, [oc, qc.grad, kc.grad, vc.grad])), flush=True)
