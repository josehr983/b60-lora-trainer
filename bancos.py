# -*- coding: utf-8 -*-
"""bancos.py — PERFIL por componente (cronómetro con sincronización), con el modelo real y su LoRA, en la B60.

torch.profiler con actividad XPU se quedó sin recursos (UR_RESULT_ERROR_OUT_OF_RESOURCES) en el entrenamiento entero; esto mide
cada pieza adelante y adelante+atrás, a un largo dado (por defecto una caja de 8.192 = 8 segmentos de 1.024):
  techo:  matmul bf16 suelto (TFLOPS alcanzables)
  capa GDN entera (capa 0), capa de atención entera (capa 3), y dentro de la GDN: proyecciones de entrada (con LoRA), conv,
  núcleo fla, norma+salida; MLP con LoRA y SIN LoRA (la base sola); cabeza+CE sobre 7 % de posiciones.
  python bancos.py --modelo M [--T 8192] [--seg 1024]"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from entrenar_b60 import parchar_modelo  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", required=True)
    ap.add_argument("--T", type=int, default=8192)
    ap.add_argument("--seg", type=int, default=1024)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--ampliar", default="8,16,32,64")
    a = ap.parse_args()
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM
    print("dispositivo:", torch.xpu.get_device_name(0), flush=True)
    impl = parchar_modelo("fla", "fla", "auto", 4096, 1024)
    from entrenar_b60 import ampliar_configs
    ampliar_configs(tuple(int(w) for w in a.ampliar.split(","))) if a.ampliar else None
    modelo = AutoModelForCausalLM.from_pretrained(a.modelo, dtype=torch.bfloat16, attn_implementation=impl, device_map="xpu")
    modelo = get_peft_model(modelo, LoraConfig(r=32, lora_alpha=64, lora_dropout=a.dropout, target_modules="all-linear",
                                               task_type="CAUSAL_LM"))
    modelo.train()
    base = modelo.get_base_model()
    capas = base.model.layers
    T = a.T
    cu = list(range(0, T + 1, a.seg))
    cu_t = torch.tensor(cu, device="xpu", dtype=torch.int32)
    pos = torch.cat([torch.arange(a.seg) for _ in range(T // a.seg)]).to("xpu")[None]
    rot = base.model.rotary_emb
    sinc = torch.xpu.synchronize
    res = []

    def medir(nombre, fn, flops=None):
        """fn() devuelve un tensor; se mide adelante y adelante+atrás (backward de la suma)."""
        for modo in ("adelante", "adel+atrás"):
            ts = []
            for i in range(a.reps + 1):
                sinc(); t = time.time()
                if modo == "adelante":
                    with torch.no_grad():
                        y = fn()
                else:
                    y = fn()
                    y.float().sum().backward()
                sinc()
                if i:
                    ts.append(time.time() - t)
            t = sorted(ts)[len(ts) // 2]
            extra = f" · {flops * (1 if modo == 'adelante' else 3) / t / 1e12:.1f} TFLOPS" if flops else ""
            print(f"{nombre:42s} {modo:10s} {t * 1000:9.1f} ms{extra}", flush=True)
            res.append((nombre, modo, t))

    # techo
    A = torch.randn(T, 2560, device="xpu", dtype=torch.bfloat16, requires_grad=True)
    W = torch.randn(9216, 2560, device="xpu", dtype=torch.bfloat16, requires_grad=True)
    medir("matmul 8K×2560×9216 (techo)", lambda: A @ W.t(), 2 * T * 2560 * 9216)
    W2 = torch.randn(9216, 2560, device="xpu", dtype=torch.bfloat16)          # sin grad del peso (como la base congelada)
    medir("matmul sin grad de peso", lambda: A @ W2.t(), 2 * T * 2560 * 9216)

    x = torch.randn(1, T, 2560, device="xpu", dtype=torch.bfloat16, requires_grad=True)
    pe = rot(x, pos[None].expand(3, 1, -1) if False else pos.expand(3, 1, -1))
    kw = {"cu_seq_lens_q": cu_t, "_cu_lista": cu}
    g = capas[0]
    medir("capa GDN entera (0)", lambda: g(x, position_embeddings=pe, attention_mask=None, position_ids=pos, **kw))
    at = capas[3]
    medir("capa atención entera (3)", lambda: at(x, position_embeddings=pe, attention_mask=None, position_ids=pos, **kw))
    la = g.linear_attn
    medir("GDN: token mixer (linear_attn)", lambda: la(x, **kw))
    medir("GDN: in_proj_qkv (LoRA)", lambda: la.in_proj_qkv(x), 2 * T * 2560 * la.in_proj_qkv.base_layer.out_features)
    medir("GDN: in_proj_z (LoRA)", lambda: la.in_proj_z(x), 2 * T * 2560 * la.in_proj_z.base_layer.out_features)
    medir("GDN: in_proj_a+b (LoRA)", lambda: la.in_proj_a(x) + la.in_proj_b(x))
    from fla.modules.convolution import causal_conv1d
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    mixed = torch.randn(1, T, la.conv_dim, device="xpu", dtype=torch.bfloat16, requires_grad=True)
    w = la.conv1d.weight.squeeze(1)
    medir("GDN: conv fla", lambda: causal_conv1d(mixed, w, None, activation="silu", cu_seqlens=cu_t)[0])
    q = torch.randn(1, T, 16, 128, device="xpu", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(1, T, 16, 128, device="xpu", dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(1, T, 32, 128, device="xpu", dtype=torch.bfloat16, requires_grad=True)
    gg = (-torch.rand(1, T, 32, device="xpu") * 0.5).requires_grad_(True)
    bb = torch.rand(1, T, 32, device="xpu", dtype=torch.bfloat16).requires_grad_(True)
    medir("GDN: núcleo chunk_gated_delta_rule fla",
          lambda: chunk_gated_delta_rule(q, k, v, g=gg, beta=bb, use_qk_l2norm_in_kernel=True, cu_seqlens=cu_t)[0])
    o = torch.randn(T, 128 * 32 // 128, 128, device="xpu", dtype=torch.bfloat16)
    oo = torch.randn(T * 32, 128, device="xpu", dtype=torch.bfloat16, requires_grad=True)
    zz = torch.randn(T * 32, 128, device="xpu", dtype=torch.bfloat16, requires_grad=True)
    medir("GDN: norma con compuerta", lambda: la.norm(oo, zz))
    xo = torch.randn(1, T, 4096, device="xpu", dtype=torch.bfloat16, requires_grad=True)
    medir("GDN: out_proj (LoRA)", lambda: la.out_proj(xo), 2 * T * 4096 * 2560)
    mlp = g.mlp
    medir("MLP con LoRA", lambda: mlp(x), 3 * 2 * T * 2560 * 9216)
    with modelo.disable_adapter():
        medir("MLP SIN LoRA (base)", lambda: mlp(x), 3 * 2 * T * 2560 * 9216)
    sa = at.self_attn
    medir("atención: self_attn", lambda: sa(x, position_embeddings=pe, attention_mask=None, **kw)[0])
    medir("norma RMS de capa", lambda: g.input_layernorm(x))
    # cabeza + CE sobre ~7 % de posiciones (como el dataset)
    n = int(T * 0.072)
    hs = torch.randn(n, 2560, device="xpu", dtype=torch.bfloat16, requires_grad=True)
    ys = torch.randint(0, 248000, (n,), device="xpu")
    medir("cabeza+CE (7 % de posiciones)", lambda: F.cross_entropy(base.lm_head(hs).float(), ys), 2 * n * 2560 * 248320)
    # repetidas al final (las primeras filas pueden llevar calentamiento)
    medir("REPETIDO matmul 8K×2560×9216", lambda: A @ W.t(), 2 * T * 2560 * 9216)
    medir("REPETIDO capa GDN entera (0)", lambda: g(x, position_embeddings=pe, attention_mask=None, position_ids=pos, **kw))
    # A/B: el mismo LoRA con dropout 0 (los módulos de dropout pasan a Identity)
    for m in modelo.modules():
        if hasattr(m, "lora_dropout"):
            for kk in m.lora_dropout:
                m.lora_dropout[kk] = torch.nn.Identity()
    medir("SIN DROPOUT: MLP con LoRA", lambda: mlp(x), 3 * 2 * T * 2560 * 9216)
    medir("SIN DROPOUT: in_proj_qkv (LoRA)", lambda: la.in_proj_qkv(x), 2 * T * 2560 * la.in_proj_qkv.base_layer.out_features)
    medir("SIN DROPOUT: capa GDN entera (0)", lambda: g(x, position_embeddings=pe, attention_mask=None, position_ids=pos, **kw))
    medir("SIN DROPOUT: capa atención entera (3)", lambda: at(x, position_embeddings=pe, attention_mask=None, position_ids=pos, **kw))
    print("memoria pico", torch.xpu.max_memory_allocated() / 2**30, "GB")


if __name__ == "__main__":
    main()
