# -*- coding: utf-8 -*-
"""perfil_gdn.py — qué kernel de fla se come el tiempo del núcleo Gated DeltaNet (adelante y atrás) en la B60.
Formas reales del Qwen3.5-4B: H=16 (q,k), HV=32 (v), K=V=128, bf16, caja de T tokens con cu_seqlens.
Perfila SOLO el núcleo (torch.profiler, CPU+XPU) tras calentar, y cronometra la referencia PyTorch (transformers) para comparar.
  python perfil_gdn.py [--T 8192] [--seg 1024] [--sin-ref]"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", type=int, default=8192)
    ap.add_argument("--seg", type=int, default=1024)
    ap.add_argument("--sin-ref", action="store_true")
    ap.add_argument("--sin-cu", action="store_true", help="una sola secuencia, sin cu_seqlens")
    ap.add_argument("--ampliar", default="", help="warps extra para los kernels calientes, p. ej. 8,16,32")
    a = ap.parse_args()
    import torch
    from entrenar_b60 import ampliar_configs, ganadores, parchar_autotune
    parchar_autotune()
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    if a.ampliar:
        for x in ampliar_configs(tuple(int(w) for w in a.ampliar.split(","))):
            print("ampliado", x, flush=True)
    T = a.T
    cu = None if a.sin_cu else torch.tensor(list(range(0, T + 1, a.seg)), device="xpu", dtype=torch.int32)
    g0 = torch.Generator(device="cpu").manual_seed(0)

    def entradas():
        q = torch.randn(1, T, 16, 128, generator=g0).to("xpu", torch.bfloat16).requires_grad_(True)
        k = torch.randn(1, T, 16, 128, generator=g0).to("xpu", torch.bfloat16).requires_grad_(True)
        v = torch.randn(1, T, 32, 128, generator=g0).to("xpu", torch.bfloat16).requires_grad_(True)
        g = (-torch.rand(1, T, 32, generator=g0) * 0.5).to("xpu").requires_grad_(True)
        b = torch.rand(1, T, 32, generator=g0).to("xpu", torch.bfloat16).requires_grad_(True)
        return q, k, v, g, b
    q, k, v, g, b = entradas()
    do = torch.randn(1, T, 32, 128, generator=g0).to("xpu", torch.bfloat16)

    def fla():
        o, _ = chunk_gated_delta_rule(q, k, v, g=g, beta=b, use_qk_l2norm_in_kernel=True, cu_seqlens=cu)
        o.backward(do)

    def cron(fn, n=3):
        fn(); torch.xpu.synchronize()
        ts = []
        for _ in range(n):
            t = time.time(); fn(); torch.xpu.synchronize(); ts.append(time.time() - t)
        return sorted(ts)[n // 2]
    print(f"fla adelante+atrás T={T}: {cron(fla) * 1000:.1f} ms", flush=True)
    with torch.no_grad():
        tf = cron(lambda: chunk_gated_delta_rule(q, k, v, g=g, beta=b, use_qk_l2norm_in_kernel=True, cu_seqlens=cu))
    print(f"fla adelante T={T}: {tf * 1000:.1f} ms", flush=True)

    import json
    print("GANADORES", json.dumps(ganadores()), flush=True)
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.XPU]) as p:
        fla(); torch.xpu.synchronize()
    print(p.key_averages().table(sort_by="self_xpu_time_total", row_limit=40, max_name_column_width=60), flush=True)

    if not a.sin_ref:
        import transformers.models.qwen3_5.modeling_qwen3_5 as mq
        from codificar import parchar_xpu
        parchar_xpu(1024)
        ref = getattr(mq.torch_chunk_gated_delta_rule, "__wrapped__", mq.torch_chunk_gated_delta_rule)
        # la referencia no separa segmentos: una secuencia de largo seg, repetida T/seg veces (mismo costo que la caja)
        def r():
            for i in range(0, T, a.seg):
                o, _ = ref(q[:, i:i + a.seg], k[:, i:i + a.seg], v[:, i:i + a.seg], g=g[:, i:i + a.seg], beta=b[:, i:i + a.seg],
                           use_qk_l2norm_in_kernel=True)
                o.backward(do[:, i:i + a.seg])
        print(f"referencia PyTorch adelante+atrás T={T} (en segmentos de {a.seg}): {cron(r, 1) * 1000:.1f} ms", flush=True)
        # EQUIVALENCIA fla vs referencia: salida y gradientes de q, k, v, g, beta (mismas entradas, mismo do)
        ent = (q, k, v, g, b)
        def capturar(fn_o):
            for x in ent:
                x.grad = None
            o = fn_o()
            o.backward(do)
            return o.detach().float(), [x.grad.detach().float().clone() for x in ent]
        lim = list(range(0, T + 1, a.seg)) if cu is not None else [0, T]
        o_ref, g_ref = capturar(lambda: torch.cat([ref(q[:, i:j], k[:, i:j], v[:, i:j], g=g[:, i:j], beta=b[:, i:j],
                                                       use_qk_l2norm_in_kernel=True)[0] for i, j in zip(lim, lim[1:])], 1))
        o_fla, g_fla = capturar(lambda: chunk_gated_delta_rule(q, k, v, g=g, beta=b, use_qk_l2norm_in_kernel=True, cu_seqlens=cu)[0])
        def cmp(x, y):
            cos = float(torch.nn.functional.cosine_similarity(x.flatten(), y.flatten(), dim=0))
            return f"coseno {cos:.6f} · error rel {float((x - y).norm() / y.norm()):.2e}"
        print("EQUIV salida:", cmp(o_fla, o_ref), flush=True)
        for nom, x, y in zip(("dq", "dk", "dv", "dg", "dbeta"), g_fla, g_ref):
            print(f"EQUIV {nom}:", cmp(x, y), flush=True)


if __name__ == "__main__":
    main()
