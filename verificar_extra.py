# -*- coding: utf-8 -*-
"""verificar_extra.py JSONL [MAX_LEN] — verificación previa de un lote extra (APROBADO_PARA_ENTRENAR) antes de entrenar:
md5, que codificar() pueda aplicar cada «_no_aprender», largo ≤ MAX_LEN, y tokens supervisados por competencia y por tipo."""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from codificar_chequeo import chequear_no_aprender  # noqa: E402
from codificar import codificar  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

p = sys.argv[1]
max_len = int(sys.argv[2]) if len(sys.argv) > 2 else 32768
print("md5", hashlib.md5(open(p, "rb").read()).hexdigest())
tok = AutoTokenizer.from_pretrained(sys.argv[3] if len(sys.argv) > 3 else "Qwen/Qwen3.5-4B")
filas = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
malos = chequear_no_aprender(tok, filas, max_len)
print(f"ejemplos {len(filas)} · _no_aprender inaplicable: {malos or 'ninguno'}")
por_c, fuera, sin_rot, ids = {}, [], [], []
for m in filas:
    me = m.get("meta") or {}
    ids.append(me.get("id"))
    ej, _t, n = codificar(tok, m, max_len)
    if ej is None:
        (fuera if n > max_len else sin_rot).append((me.get("id"), n))
        continue
    sup = sum(1 for t in ej["labels"] if t != -100)
    marc = sum(1 for x in m["messages"] if x.get("role") == "assistant" and x.get("_no_aprender"))
    c = f"{me.get('competencia')} / {me.get('tipo')}"
    d = por_c.setdefault(c, [0, 0, 0, 0, 0])
    d[0] += 1; d[1] += sup; d[2] += n; d[3] += marc; d[4] += bool(m.get("tools"))
for c, d in sorted(por_c.items()):
    print(f"  {c:45s} ej {d[0]:3d} · supervisados {d[1]:6d} · tokens {d[2]:7d} · turnos _no_aprender {d[3]:3d} · con tools {d[4]}")
print(f"fuera por largo: {fuera or 'ninguno'} · sin rótulos: {sin_rot or 'ninguno'} · ids repetidos: {len(ids) - len(set(ids))}")
print("VERIFICACIÓN OK" if not (malos or fuera or sin_rot or len(ids) != len(set(ids))) else "VERIFICACIÓN CON PROBLEMAS")
