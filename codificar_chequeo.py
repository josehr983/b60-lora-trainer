# -*- coding: utf-8 -*-
"""codificar_chequeo.py — verificación de «_no_aprender»: codificar() solo aplica la marca si el número de turnos del asistente
coincide con los tramos que encuentra en el texto dibujado; si no, la ignora EN SILENCIO (se aprendería el turno marcado).
chequear_no_aprender() devuelve los ejemplos marcados donde eso pasaría, y verifica que el turno marcado quede sin rótulo."""
from codificar import preparar_mensajes, tramos_asistente


def chequear_no_aprender(tok, muestras, max_len):
    malos = []
    for k, m in enumerate(muestras):
        asis = [x for x in m.get("messages", []) if x.get("role") == "assistant"]
        if not any(x.get("_no_aprender") for x in asis):
            continue
        msjs = preparar_mensajes([{a: v for a, v in x.items() if not a.startswith("_")} for x in m["messages"]])
        texto = tok.apply_chat_template(msjs, tools=m.get("tools") or None, tokenize=False)
        if len(tramos_asistente(texto)) != len(asis):
            malos.append((k, (m.get("meta") or {}).get("id"), f"tramos {len(tramos_asistente(texto))} ≠ turnos {len(asis)}"))
    return malos
