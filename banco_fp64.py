# -*- coding: utf-8 -*-
"""banco_fp64.py — vara de CORRECCIÓN de la pila (driver + torch XPU) contra la CPU en fp64 (referencia independiente).
Ninguna operación vale porque «termina sin error»: cada una se compara, adelante y atrás.
  1) softmax fp32 en la última dimensión S de 128 a 3000 (bandas del issue torch-xpu-ops #4772), adelante y atrás
  2) cross_entropy sobre 248.320 clases (la de la cabeza), adelante y atrás, filas 1–256
  3) SDPA causal bf16 (16/4 cabezas, D=256) con GQA nativa a largos raros, adelante y atrás
  4) index_select / gather grandes (los que dispararon aserciones)
Imprime una línea por prueba y al final «TODO BIEN» o la lista de fallas. Umbral: error relativo (norma) 1e-4 en fp32 y 2e-2 en bf16."""
import sys

import torch
import torch.nn.functional as F

dev = "xpu"
g = torch.Generator().manual_seed(0)
fallas = []


def rel(a, b):
    a, b = a.detach().double().cpu(), b.detach().double().cpu()
    return float((a - b).norm() / (b.norm() + 1e-300))


def anotar(nombre, err, umbral):
    ok = err <= umbral and err == err
    print(f"{'ok   ' if ok else 'FALLA'} {nombre}: {err:.2e} (umbral {umbral:.0e})", flush=True)
    if not ok:
        fallas.append(nombre)


# 1) softmax fp32
for S in (128, 256, 257, 300, 384, 385, 512, 513, 600, 700, 768, 769, 896, 897, 1000, 1024, 1025, 1100, 1280, 1281, 1392, 1500, 2048,
          3000):
    x = torch.randn(1, 8, min(S, 512), S, generator=g)
    dy = torch.randn(x.shape, generator=g)
    xc = x.double().requires_grad_(True)
    yc = torch.softmax(xc, -1)
    yc.backward(dy.double())
    xx = x.to(dev).requires_grad_(True)
    yx = torch.softmax(xx, -1)
    yx.backward(dy.to(dev))
    torch.xpu.synchronize()
    anotar(f"softmax fp32 S={S} adelante", rel(yx, yc), 1e-4)
    anotar(f"softmax fp32 S={S} atrás", rel(xx.grad, xc.grad), 1e-4)

# 2) cross_entropy 248.320 clases
V = 248320
for n in (1, 37, 256):
    logit = torch.randn(n, V, generator=g) * 3
    y = torch.randint(0, V, (n,), generator=g)
    lc = logit.double().requires_grad_(True)
    F.cross_entropy(lc, y, reduction="sum").backward()
    lx = logit.to(dev).requires_grad_(True)
    px = F.cross_entropy(lx, y.to(dev), reduction="sum")
    px.backward()
    torch.xpu.synchronize()
    anotar(f"cross_entropy n={n} adelante", rel(px, F.cross_entropy(logit.double(), y, reduction="sum")), 1e-5)
    anotar(f"cross_entropy n={n} atrás", rel(lx.grad, lc.grad), 1e-4)

# 3) SDPA causal bf16 con GQA nativa (referencia fp64 en CPU con K/V repetidas)
for T in (100, 513, 700, 1025, 1400, 3000):
    q = torch.randn(1, 16, T, 256, generator=g).bfloat16()
    k = torch.randn(1, 4, T, 256, generator=g).bfloat16()
    v = torch.randn(1, 4, T, 256, generator=g).bfloat16()
    do = torch.randn(1, 16, T, 256, generator=g).bfloat16()
    qc, kc, vc = (t.double().requires_grad_(True) for t in (q, k, v))
    w = (qc @ kc.repeat_interleave(4, 1).transpose(-1, -2)) / 16.0
    w = w.masked_fill(torch.ones(T, T, dtype=torch.bool).triu(1), float("-inf"))
    oc = torch.softmax(w, -1) @ vc.repeat_interleave(4, 1)
    oc.backward(do.double())
    qx, kx, vx = (t.to(dev).requires_grad_(True) for t in (q, k, v))
    ox = F.scaled_dot_product_attention(qx, kx, vx, is_causal=True, scale=1 / 16.0, enable_gqa=True)
    ox.backward(do.to(dev))
    torch.xpu.synchronize()
    anotar(f"SDPA gqa T={T} adelante", rel(ox, oc), 2e-2)
    for nom, a, b in (("dq", qx, qc), ("dk", kx, kc), ("dv", vx, vc)):
        anotar(f"SDPA gqa T={T} {nom}", rel(a.grad, b.grad), 2e-2)

# 4) index_select / gather grandes
for n in (1000, 7000, 20000):
    h = torch.randn(24576, 2560, generator=g)
    idx = torch.randint(0, 24576, (n,), generator=g)
    anotar(f"index_select n={n}", rel(h.to(dev).index_select(0, idx.to(dev)), h.double().index_select(0, idx)), 1e-6)
    t = torch.randn(256, 248320, generator=g)
    j = torch.randint(0, 248320, (256, 1), generator=g)
    anotar(f"gather 256×248320 (vuelta {n})", rel(t.to(dev).gather(1, j.to(dev)), t.double().gather(1, j)), 1e-6)

print("TODO BIEN" if not fallas else f"FALLAS ({len(fallas)}): " + "; ".join(fallas), flush=True)
sys.exit(1 if fallas else 0)
