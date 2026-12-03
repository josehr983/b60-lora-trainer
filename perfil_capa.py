# -*- coding: utf-8 -*-
"""perfil_capa.py — perfil POR OPERACIÓN (torch.profiler CPU+XPU) de una capa GDN y una de atención del Qwen3.5-4B, adelante+atrás,
con TODAS las mejoras del entrenador (fla autoajustado, LoRA fusionada exacta, normas fusionadas, SDPA GQA nativa), en una caja de
T tokens con S segmentos (cu_seqlens). Imprime la tabla por tiempo XPU propio."""
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from entrenar_b60 import MODO, ampliar_configs, parchar_modelo  # noqa: E402

T, S = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (16384, 16)
impl = parchar_modelo("fla", "fla", "auto", 4096, 1024)
ampliar_configs((8, 16, 32, 64))
MODO.update(gqa_nativa=1, normas=1, tramo_mlp=4096)
import lora_fusionada  # noqa: E402
lora_fusionada.MODO["variante"] = "exacta"
lora_fusionada.instalar()
from peft import LoraConfig, get_peft_model  # noqa: E402
from transformers import AutoModelForCausalLM  # noqa: E402

modelo = AutoModelForCausalLM.from_pretrained("modelos/Qwen3.5-4B", dtype=torch.bfloat16, attn_implementation=impl, device_map="xpu")
modelo = get_peft_model(modelo, LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM"))
modelo.train()
base = modelo.get_base_model()
capas = base.model.layers
rnd = random.Random(0)
lar = [T // S + rnd.randint(-T // (4 * S), T // (4 * S)) for _ in range(S - 1)]
lar.append(T - sum(lar))
cu = [0]
for n in lar:
    cu.append(cu[-1] + n)
pos = torch.cat([torch.arange(n) for n in lar]).to("xpu")[None]
kw = {"cu_seq_lens_q": torch.tensor(cu, device="xpu", dtype=torch.int32), "_cu_lista": cu}
x = torch.randn(1, T, 2560, device="xpu", dtype=torch.bfloat16, requires_grad=True)
pe = base.model.rotary_emb(x, pos.expand(3, 1, -1))
from torch.profiler import ProfilerActivity, profile  # noqa: E402

for nombre, capa in (("GDN (capa 0)", capas[0]), ("ATENCIÓN (capa 3)", capas[3])):
    f = lambda: capa(x, position_embeddings=pe, attention_mask=None, position_ids=pos, **kw).float().sum().backward()  # noqa: E731
    for _ in range(3):
        f()
    torch.xpu.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.XPU]) as p:
        f()
        torch.xpu.synchronize()
    print(f"\n===== {nombre} · T={T} · {S} segmentos · adelante+atrás =====", flush=True)
    print(p.key_averages().table(sort_by="self_xpu_time_total", row_limit=28, max_name_column_width=55), flush=True)
