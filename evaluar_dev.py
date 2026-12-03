# -*- coding: utf-8 -*-
"""evaluar_dev.py --modelo M --dev dev.jsonl --adaptadores A1,A2,... — pérdida en dev (solo adelante) POR GRUPO de tarea
(meta.tarea hasta el primer «_»), igual que medir_dev del entrenador original: suma de CE / tokens supervisados por grupo."""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from codificar import cargar, codificar  # noqa: E402
from entrenar_b60 import MODO, ampliar_configs, parchar_modelo  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", required=True)
    ap.add_argument("--dev", required=True)
    ap.add_argument("--adaptadores", required=True)
    ap.add_argument("--max-len", type=int, default=32768)
    a = ap.parse_args()
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.xpu.set_per_process_memory_fraction(0.94)
    print("dispositivo:", torch.xpu.get_device_name(0), flush=True)
    impl = parchar_modelo("fla", "fla", "auto", 4096, 1024)
    ampliar_configs((8, 16, 32, 64))
    MODO.update(gqa_nativa=1, normas=1, tramo_mlp=0)
    tok = AutoTokenizer.from_pretrained(a.modelo)
    dev = []
    for m in cargar(Path(a.dev)):
        ej, _t, _n = codificar(tok, m, a.max_len)
        if ej:
            me_ = m.get("meta") or {}
            ej["_g"] = str(me_.get("fuente") or me_.get("comp") or me_.get("competencia") or me_.get("tarea") or "?").split("_")[0]
            dev.append(ej)
    print(f"dev: {len(dev)} ejemplos · {sum(len(e['input_ids']) for e in dev)} tokens", flush=True)
    base = AutoModelForCausalLM.from_pretrained(a.modelo, dtype=torch.bfloat16, attn_implementation=impl, device_map="xpu")
    base.config.use_cache = False
    res = {}
    for ad in a.adaptadores.split(","):
        modelo = PeftModel.from_pretrained(base, ad)
        modelo.eval()
        b = modelo.get_base_model()
        tronco, cabeza = b.model, b.lm_head
        por_g, t0 = {}, time.time()
        with torch.no_grad():
            for e in dev:
                ids = torch.tensor([e["input_ids"]], device="xpu")
                h = tronco(input_ids=ids, attention_mask={"full_attention": None, "linear_attention": None}).last_hidden_state[0, :-1]
                y = torch.tensor(e["labels"][1:], device="xpu")
                idx = [i for i, t in enumerate(e["labels"][1:]) if t != -100]
                s = 0.0
                for i in range(0, len(idx), 512):
                    sel = torch.tensor(idx[i:i + 512], device="xpu")
                    s += float(torch.nn.functional.cross_entropy(cabeza(h.index_select(0, sel)).float(), y.index_select(0, sel),
                                                                 reduction="sum"))
                g = por_g.setdefault(e["_g"], [0.0, 0])
                g[0] += s
                g[1] += len(idx)
        tot = sum(v[0] for v in por_g.values()) / max(1, sum(v[1] for v in por_g.values()))
        res[ad] = {"total": round(tot, 5), **{k: round(v[0] / max(1, v[1]), 5) for k, v in sorted(por_g.items())}}
        print(f"{ad}: dev total {tot:.4f} · " + " · ".join(f"{k} {v[0] / max(1, v[1]):.4f}" for k, v in sorted(por_g.items()))
              + f" · {time.time() - t0:.0f} s", flush=True)
        base = modelo.unload()
    print("RESULTADO " + json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
