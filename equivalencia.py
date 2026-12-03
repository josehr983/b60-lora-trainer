# -*- coding: utf-8 -*-
"""equivalencia.py — ¿el entrenador rápido calcula LO MISMO que el original? Mismo modelo, mismo adaptador, dropout 0.

Para cada ejemplo de prueba (largos ~1K, 2K, 4K, 12K, 20K de la muestra fija):
  REF  = el original: delta rule y convolución de PyTorch puro (transformers) + solve_triangular por bloques + atención por trozos
  FLA  = fla (Triton XPU) en delta rule y convolución + SDPA/trozos
y compara pérdida, gradientes de TODO el LoRA (coseno, norma relativa, error relativo máx por tensor) y la actualización de AdamW
de un paso (coseno y acuerdo de signos). Después EMPAQUETADO: varios ejemplos en una caja con cu_seqlens contra la suma de los
ejemplos sueltos (REF), que es lo que hace el original con acumulación.

Además guarda pérdidas y gradientes de 4 capas a <salida>/ref_<entorno>.pt para comparar ENTRE entornos (torch 2.9.1 del venv
original vs torch 2.12 del nuevo): --solo-ref y luego --comparar a.pt b.pt.

  python equivalencia.py --modelo M --datos muestra_velocidad.jsonl --salida S [--desde ADAPTADOR] [--solo-ref] [--largos 1000,4000]"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from codificar import cargar, codificar, parchar_xpu  # noqa: E402
from entrenar_b60 import MODO, armar_caja, parchar_modelo  # noqa: E402

class _Logit32(__import__("torch").autograd.Function):
    """logits = h·Wᵀ con h fp32 y W bf16 (exacto): h = alto + bajo en bf16, GEMM con salida fp32; atrás igual (W congelado)."""

    @staticmethod
    def forward(ctx, h, W):
        import torch
        hi = h.to(torch.bfloat16)
        lo = (h - hi.float()).to(torch.bfloat16)
        ctx.save_for_backward(W)
        return torch.mm(hi, W.t(), out_dtype=torch.float32) + torch.mm(lo, W.t(), out_dtype=torch.float32)

    @staticmethod
    def backward(ctx, g):
        import torch
        (W,) = ctx.saved_tensors
        hi = g.to(torch.bfloat16)
        lo = (g - hi.float()).to(torch.bfloat16)
        return torch.mm(hi, W, out_dtype=torch.float32) + torch.mm(lo, W, out_dtype=torch.float32), None


CAPAS_GUARDAR = (".layers.0.", ".layers.3.", ".layers.17.", ".layers.31.")


def comparar_archivos(a: str, b: str) -> None:
    import torch
    A, B = torch.load(a, weights_only=False), torch.load(b, weights_only=False)
    for k in A:
        la, lb = A[k]["perdida"], B[k]["perdida"]
        ga = torch.cat([A[k]["grad"][n].flatten() for n in sorted(A[k]["grad"])])
        gb = torch.cat([B[k]["grad"][n].flatten() for n in sorted(B[k]["grad"])])
        cos = float(torch.nn.functional.cosine_similarity(ga, gb, dim=0))
        print(f"{k}: pérdida {la:.6f} vs {lb:.6f} (dif {abs(la - lb):.2e}) · grad coseno {cos:.6f} · norma {ga.norm():.4e} vs {gb.norm():.4e}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo")
    ap.add_argument("--datos")
    ap.add_argument("--salida", default="equivalencia")
    ap.add_argument("--desde", default="")
    ap.add_argument("--largos", default="1000,2000,4000,12000,20000")
    ap.add_argument("--solo-ref", action="store_true")
    ap.add_argument("--entorno", default="nuevo")
    ap.add_argument("--comparar", nargs=2)
    ap.add_argument("--fp32", action="store_true", help="modelo ENTERO en fp32 (árbitro): guarda pérdida y gradientes en <salida>/arbitro_fp32.pt")
    ap.add_argument("--contra", default="", help="archivo arbitro_fp32.pt: compara REF-bf16 y RÁPIDO contra el árbitro fp32")
    ap.add_argument("--ablacion", action="store_true", help="un componente rápido por vez contra la referencia (primer ejemplo)")
    a = ap.parse_args()
    if a.comparar:
        return comparar_archivos(*a.comparar)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, PeftModel, get_peft_model
    sal = Path(a.salida)
    sal.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.modelo)
    ejs = [e for e in (codificar(tok, m, 10 ** 9)[0] for m in cargar(Path(a.datos))) if e]
    elegidos = []
    for objetivo in [int(x) for x in a.largos.split(",")]:
        e = min((e for e in ejs if e not in elegidos), key=lambda e: abs(len(e["input_ids"]) - objetivo))
        elegidos.append(e)
    print("ejemplos:", [len(e["input_ids"]) for e in elegidos], flush=True)

    disp = "xpu"
    print("dispositivo:", torch.xpu.get_device_name(0), flush=True)
    parchar_xpu(1024)
    impl = parchar_modelo("torch", "torch", "trozos", 4096, 1024)
    from entrenar_b60 import ampliar_configs
    ampliar_configs((8, 16, 32, 64))
    MODO["tramo_mlp"] = 4096
    torch.manual_seed(0)
    modelo = AutoModelForCausalLM.from_pretrained(a.modelo, dtype=torch.bfloat16, attn_implementation=impl, device_map=disp)
    if a.fp32:                                          # árbitro: capas del decodificador y norma final en fp32 (una por vez)
        tr_ = modelo.model
        for capa in tr_.layers:
            capa.float()
            def _a32(mod, args, kwargs):
                f = lambda t: t.float() if torch.is_tensor(t) and t.is_floating_point() else t  # noqa: E731
                args = tuple(f(t) for t in args)
                kwargs = {k: (tuple(f(t) for t in v) if isinstance(v, tuple) else f(v)) for k, v in kwargs.items()}
                return args, kwargs
            capa.register_forward_pre_hook(_a32, with_kwargs=True)
        tr_.norm.float()
        torch.xpu.empty_cache()
    modelo.config.use_cache = False
    modelo.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    modelo.enable_input_require_grads()
    if a.desde:
        modelo = PeftModel.from_pretrained(modelo, a.desde, is_trainable=True)
        for m in modelo.modules():                       # dropout 0: la comparación tiene que ser determinista
            if hasattr(m, "lora_dropout"):
                for k in m.lora_dropout:
                    m.lora_dropout[k] = torch.nn.Identity()
    else:                                               # B ≠ 0 (si no, el gradiente de A es 0 y no se compara nada)
        modelo = get_peft_model(modelo, LoraConfig(r=32, lora_alpha=64, lora_dropout=0.0, target_modules="all-linear",
                                                   task_type="CAUSAL_LM", init_lora_weights=False))
        g = torch.Generator().manual_seed(1)
        with torch.no_grad():
            for n, p in modelo.named_parameters():
                if "lora_" in n:
                    p.copy_((torch.randn(p.shape, generator=g) * (0.01 if "lora_A" in n else 0.002)).to(p.dtype))
    modelo.to(disp)
    base = modelo.get_base_model()
    tronco, cabeza = base.model, base.lm_head
    print("tronco:", type(tronco).__name__, flush=True)
    params = {n: p for n, p in modelo.named_parameters() if p.requires_grad}

    def perdida(caja_ejs, acum):
        ids, obj, peso, pos, cu, _r = armar_caja(caja_ejs, acum, 1, tok.eos_token_id)
        x = torch.tensor([ids], device=disp)
        kw = {"attention_mask": {"full_attention": None, "linear_attention": None}}
        if len(caja_ejs) > 1:
            kw.update({"position_ids": torch.tensor([pos], device=disp),
                       "cu_seq_lens_q": torch.tensor(cu, device=disp, dtype=torch.int32), "_cu_lista": cu})
        h = tronco(input_ids=x, **kw).last_hidden_state[0]
        y = torch.tensor(obj, device=disp)
        w = torch.tensor(peso, device=disp, dtype=torch.float32)
        sel = (y != -100).nonzero().squeeze(1)
        tot = None
        for i in range(0, sel.shape[0], 256):
            s = sel[i:i + 256]
            hs_ = h.index_select(0, s)
            if hs_.dtype == torch.float32:                  # árbitro: logits exactos en fp32 (hs = alto + bajo en bf16)
                logit = _Logit32.apply(hs_, cabeza.weight)
            else:
                logit = cabeza(hs_).float()
            p = (torch.nn.functional.cross_entropy(logit, y.index_select(0, s), reduction="none") * w.index_select(0, s)).sum()
            tot = p if tot is None else tot + p
        return tot

    def correr(modo: dict, caja_ejs, acum=1):
        MODO.update({k: v for k, v in modo.items() if not k.startswith("_")})
        if modo["_lora"] == "peft":
            lora_fusionada.desinstalar()
        else:
            lora_fusionada.MODO["variante"] = modo["_lora"]
            lora_fusionada.instalar()
        for p in params.values():
            p.grad = None
        torch.xpu.synchronize(); t = time.time()
        l = perdida(caja_ejs, acum)
        l.backward()
        torch.xpu.synchronize()
        return float(l), {n: p.grad.detach().float().clone() for n, p in params.items()}, time.time() - t

    def comparar(ga, gb):
        num = den_a = den_b = 0.0
        peor = (0.0, "")
        for n in ga:
            x, y = ga[n], gb[n]
            num += float((x * y).sum()); den_a += float((x * x).sum()); den_b += float((y * y).sum())
            r = float((x - y).norm() / (x.norm() + 1e-30))
            if r > peor[0]:
                peor = (r, n)
        return num / (den_a ** .5 * den_b ** .5 + 1e-30), (den_b / den_a) ** .5, peor

    def paso_adam(g):
        """Actualización de un paso de AdamW (sin estado previo) — lo que cambia el adaptador."""
        return {n: -1e-4 * (x / (x.abs() + 1e-8)) for n, x in g.items()}   # paso 1 de Adam: m̂/√v̂ = g/|g|

    import lora_fusionada
    REF = {"gdn": "torch", "conv": "torch", "atn": "trozos", "gqa_nativa": 0, "normas": 0, "_lora": "peft"}
    FLA = {"gdn": "fla", "conv": "fla", "atn": "auto", "gqa_nativa": 1, "normas": 1, "_lora": "exacta2"}
    if a.fp32:                                          # árbitro: todo en fp32, camino de referencia (SDPA is_causal en fp32)
        arb = {}
        for e in elegidos:
            lf, gf, _ = correr({**REF, "atn": "auto"}, [e])
            arb[len(e["input_ids"])] = {"perdida": lf, "grad": {k: v.cpu() for k, v in gf.items()}}
            print(f"árbitro fp32 {len(e['input_ids'])} tokens: pérdida {lf:.6f}", flush=True)
            del gf
        torch.save(arb, sal / "arbitro_fp32.pt")
        return
    if a.contra:
        arb = torch.load(a.contra, weights_only=False)
        for e in elegidos:
            n = len(e["input_ids"])
            ga = {k: v.to(disp) for k, v in arb[n]["grad"].items()}
            for nom, modo in (("REF bf16 (original)", REF), ("RÁPIDO (b60)", FLA)):
                lv, gv, _ = correr(modo, [e])
                cos, rel, peor = comparar(ga, gv)
                print(f"CONTRA FP32 {n} tok · {nom:20s}: pérdida {lv:.6f} vs {arb[n]['perdida']:.6f} "
                      f"(dif rel {abs(lv - arb[n]['perdida']) / abs(arb[n]['perdida']):.1e}) · grad coseno {cos:.6f} · norma rel {rel:.4f}",
                      flush=True)
                del gv
            del ga
            torch.xpu.empty_cache()
        return
    if a.ablacion:
        e = elegidos[0]
        lr_, gr_, _ = correr(REF, [e])
        print(f"ablación con {len(e['input_ids'])} tokens · pérdida ref {lr_:.6f}", flush=True)
        variantes = {"gdn fla": {"gdn": "fla"}, "conv fla": {"conv": "fla"}, "gqa nativa": {"gqa_nativa": 1, "atn": "auto"},
                     "lora exacta2": {"_lora": "exacta2"}, "normas": {"normas": 1}, "TODO": dict(FLA)}
        for nom, cambio in variantes.items():
            lv, gv, _ = correr({**REF, **cambio}, [e])
            cos, rel, peor = comparar(gr_, gv)
            print(f"ABL {nom:13s}: pérdida {lv:.6f} (dif rel {abs(lv - lr_) / abs(lr_):.1e}) · grad coseno {cos:.6f} · norma rel {rel:.4f} · "
                  f"peor {peor[1].replace('base_model.model.model.', '')} {peor[0]:.2e}", flush=True)
            del gv
        return
    res, guardar = [], {}
    grads_ref = []
    for e in elegidos:
        n = len(e["input_ids"])
        lr, gr, tr = correr(REF, [e])
        guardar[f"ej_{n}"] = {"perdida": lr, "grad": {k: v.cpu() for k, v in gr.items() if any(c in k for c in CAPAS_GUARDAR)}}
        fila = {"tokens": n, "perdida_ref": lr, "s_ref": round(tr, 2)}
        if not a.solo_ref:
            lf, gf, tf = correr(FLA, [e])
            cos, rel, peor = comparar(gr, gf)
            ua, ub = paso_adam(gr), paso_adam(gf)
            signos = sum(float((ua[k].sign() == ub[k].sign()).float().sum()) for k in ua) / sum(ua[k].numel() for k in ua)
            fila.update({"perdida_fla": lf, "dif_perdida_rel": abs(lf - lr) / abs(lr), "grad_coseno": cos, "grad_norma_rel": rel,
                         "peor_tensor": peor[1], "peor_err_rel": peor[0], "adam_signos_iguales": signos, "s_fla": round(tf, 2)})
            del gf
        if n <= 4500:
            grads_ref.append((e, lr, gr))
        else:
            del gr
        res.append(fila)
        print(json.dumps(fila, ensure_ascii=False), flush=True)
        torch.xpu.empty_cache()
    torch.save(guardar, sal / f"ref_{a.entorno}.pt")
    if not a.solo_ref and len(grads_ref) >= 2:
        # EMPAQUETADO: una caja con los cortos (acum = cuántos) contra la suma de los sueltos de REF dividida por acum
        caja = [x[0] for x in grads_ref]
        k = len(caja)
        lp, gp, tp = correr(FLA, caja, acum=k)
        suma_l = sum(x[1] for x in grads_ref) / k
        suma_g = {n: sum(x[2][n] for x in grads_ref) / k for n in grads_ref[0][2]}
        cos, rel, peor = comparar(suma_g, gp)
        fila = {"empaquetado": [len(x["input_ids"]) for x in caja], "perdida_ref_suma": suma_l, "perdida_caja": lp,
                "dif_perdida_rel": abs(lp - suma_l) / abs(suma_l), "grad_coseno": cos, "grad_norma_rel": rel, "peor_tensor": peor[1],
                "peor_err_rel": peor[0], "s_caja": round(tp, 2)}
        res.append(fila)
        print(json.dumps(fila, ensure_ascii=False), flush=True)
    (sal / f"equivalencia_{a.entorno}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
