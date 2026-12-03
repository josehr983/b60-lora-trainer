# -*- coding: utf-8 -*-
"""codificar.py — preparación de ejemplos de chat para LoRA (pérdida SOLO sobre los turnos del asistente).

Formato de entrada: jsonl con {"messages": [...], "tools": [...], "meta": {...}} (system, user, assistant con tool_calls, tool).
Se dibuja con la PLANTILLA DEL MODELO (apply_chat_template con tools). Rótulos solo en los turnos del asistente, desde después de
«<|im_start|>assistant
[<think>…</think>

]» hasta «<|im_end|>» inclusive. Un turno del asistente marcado
"_no_aprender": true va como contexto (pérdida cero), p. ej. una acción errónea previa que el ejemplo corrige.
parchar_xpu(): reemplazos para la XPU de Intel (solve_triangular por bloques; atención por trozos) que usa el camino de
referencia de PyTorch."""
from __future__ import annotations

import json
from pathlib import Path

ABRE = "<|im_start|>assistant\n"
PIENSA_VACIO = "<think>\n\n</think>\n\n"
CIERRA = "<|im_end|>"


def preparar_mensajes(msjs: list[dict]) -> list[dict]:
    out = []
    for m in msjs:
        m = dict(m)
        m.pop("reasoning", None)
        m.pop("reasoning_content", None)
        if m.get("tool_calls"):
            tc = []
            for ll in m["tool_calls"]:
                f = dict(ll["function"])
                a = f.get("arguments")
                if isinstance(a, str):
                    try:
                        f["arguments"] = json.loads(a) if a.strip() else {}
                    except ValueError:
                        f["arguments"] = {}
                tc.append({"id": ll.get("id"), "type": "function", "function": f})
            m["tool_calls"] = tc
        if m.get("content") is None:
            m["content"] = ""
        out.append(m)
    return out


def tramos_asistente(texto: str) -> list[tuple[int, int]]:
    """(inicio, fin) en caracteres de lo que se APRENDE en cada turno del asistente."""
    out, i = [], 0
    while True:
        a = texto.find(ABRE, i)
        if a < 0:
            return out
        s = a + len(ABRE)
        if texto.startswith(PIENSA_VACIO, s):
            s += len(PIENSA_VACIO)
        b = texto.find(CIERRA, s)
        if b < 0:
            return out
        out.append((s, b + len(CIERRA)))
        i = b + len(CIERRA)


def codificar(tok, muestra: dict, max_len: int):
    """Un turno del asistente marcado `"_no_aprender": true` (p. ej. la llamada ROTA de una muestra de robustez) va como contexto:
    se aprende solo la corrección que viene después."""
    crudos = muestra["messages"]
    no_aprender = [bool(m.get("_no_aprender")) for m in crudos if m.get("role") == "assistant"]
    msjs = preparar_mensajes([{k: v for k, v in m.items() if not k.startswith("_")} for m in crudos])
    texto = tok.apply_chat_template(msjs, tools=muestra.get("tools") or None, tokenize=False)
    enc = tok(texto, return_offsets_mapping=True, add_special_tokens=False)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    if len(ids) > max_len:
        return None, texto, len(ids)
    tr = tramos_asistente(texto)
    if len(tr) == len(no_aprender):
        tr = [t for t, n in zip(tr, no_aprender) if not n]
    lab = [-100] * len(ids)
    for k, (a, b) in enumerate(offs):
        if any(s <= a and b <= e and b > a for s, e in tr):
            lab[k] = ids[k]
    if all(x == -100 for x in lab):
        return None, texto, len(ids)
    return {"input_ids": ids, "labels": lab}, texto, len(ids)


def parchar_xpu(trozo: int = 1024) -> str:
    """Dos arreglos para la Arc B60 (medidos en el piloto del 29-nov):
    1) torch.linalg.solve_triangular cae a la CPU en XPU (la atención lineal de Qwen3.5 lo llama 2 veces por capa y por trozo de 64):
       se reemplaza, para el caso triangular inferior unitario, por la inversa exacta (I+P)(I+P²)(I+P⁴)… (P = −parte estrictamente
       inferior, nilpotente: P^n = 0), toda en la GPU y diferenciable.
    2) la atención completa con SDPA arma la matriz entera (16 cabezas × 14K × 14K) y se quedaba sin recursos: atención POR TROZOS de
       consultas, cada trozo recalculado en el paso hacia atrás (checkpoint), con máscara causal exacta."""
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint
    from transformers import AttentionInterface

    # 1) solve_triangular (cae a la CPU en XPU) → INVERSIÓN POR BLOQUES de la triangular inferior unitaria: L = [[A,0],[C,B]] →
    #    L⁻¹ = [[A⁻¹,0],[−B⁻¹·C·A⁻¹, B⁻¹]], duplicando el bloque en log2(64)=6 niveles vectorizados. Es la sustitución hacia adelante
    #    agrupada (estable) y guarda poco para el paso hacia atrás. Medido 29-nov: la inversa por potencias (I+P)(I+P²)… daba NaN, y la
    #    rama de sustitución de transformers (63 pasos con copias) desbordaba la memoria con 13,6 mil tokens.
    original = torch.linalg.solve_triangular

    def inversa_unidad_inferior(A):
        *bd, n, _ = A.shape
        L = A.tril(-1)
        D = torch.ones(*bd, n, 1, 1, dtype=A.dtype, device=A.device)
        s = 1
        while s < n:
            N = n // s
            m = N // 2
            Lb = L.reshape(*bd, N, s, N, s).transpose(-3, -2)          # [..., I, J, s, s]
            idx = torch.arange(m, device=A.device)
            C = Lb[..., 2 * idx + 1, 2 * idx, :, :]                  # [..., m, s, s]
            De, Do = D[..., 0::2, :, :], D[..., 1::2, :, :]
            off = -(Do @ C @ De)
            D = torch.cat([torch.cat([De, torch.zeros_like(De)], -1), torch.cat([off, Do], -1)], -2)
            s *= 2
        return D[..., 0, :, :]

    def resolver(A, B, *, upper, left=True, unitriangular=False, out=None):
        n = A.shape[-1]
        if A.device.type == "xpu" and not upper and unitriangular and left and out is None and n & (n - 1) == 0:
            return inversa_unidad_inferior(A) @ B
        return original(A, B, upper=upper, left=left, unitriangular=unitriangular, out=out)

    torch.linalg.solve_triangular = resolver
    parchar_xpu.original = original

    def repetir(x, n):
        return x if n == 1 else x[:, :, None].expand(x.shape[0], x.shape[1], n, x.shape[2], x.shape[3]).reshape(x.shape[0], x.shape[1] * n, x.shape[2], x.shape[3])

    def atencion_trozos(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kw):
        # query [b, h, s, d]; key/value [b, kvh, s, d]
        # 29-nov: con caché (generate) la consulta es más corta que las claves: la consulta i está en la posición absoluta
        # pasado+i y ve las claves 0..pasado+i. Sin este corrimiento, al servir cada token nuevo veía SOLO la clave 0.
        g = query.shape[1] // key.shape[1]
        key, value = repetir(key, g), repetir(value, g)
        s = query.shape[2]
        pasado = key.shape[2] - s
        partes = []
        for a in range(0, s, trozo):
            b = min(s, a + trozo)
            m = torch.ones(b - a, pasado + b, dtype=torch.bool, device=query.device).tril(diagonal=pasado + a)
            fn = lambda q, k, v, m=m: F.scaled_dot_product_attention(q, k, v, attn_mask=m, scale=scaling)  # noqa: E731
            kb, vb = key[:, :, :pasado + b], value[:, :, :pasado + b]
            partes.append(checkpoint(fn, query[:, :, a:b], kb, vb, use_reentrant=False)
                          if torch.is_grad_enabled() else fn(query[:, :, a:b], kb, vb))
        out = torch.cat(partes, dim=2)
        return out.transpose(1, 2).contiguous(), None

    AttentionInterface.register("trozos", atencion_trozos)
    return "trozos"


def cargar(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.open(encoding="utf-8") if l.strip()]


