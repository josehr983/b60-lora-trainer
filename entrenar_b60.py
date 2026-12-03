# -*- coding: utf-8 -*-
"""entrenar_b60.py — entrenador LoRA de alto rendimiento del Qwen3.5-4B para la Intel Arc Pro B60 (XPU, 24 GB).

Es una COPIA NUEVA de entrenar_chico.py (que queda intacto): usa SU MISMA codificación (codificar: plantilla del modelo, rótulos
solo en los turnos del asistente, «_no_aprender») y SU MISMA pérdida por ejemplo (suma de CE / tokens con rótulo / acum), con
estas palancas, cada una conmutable para medir antes/después (INFORME.md):

  --gdn fla|torch   núcleo Gated DeltaNet: fla (Triton XPU) o la referencia PyTorch de transformers (+ solve_triangular por bloques)
  --conv fla|torch  convolución causal corta (k=4): fla (Triton, respeta cu_seqlens) o F.conv1d de transformers
  --atn auto|trozos atención completa (8 de 32 capas): auto = SDPA causal por segmento (trozos con checkpoint si es largo)
  --empaque C       EMPAQUETADO: los `acum` ejemplos de cada paso se acomodan en «cajas» de hasta C tokens; cada segmento lleva
                    sus posiciones desde 0 y su propio cu_seqlens (conv, delta rule y atención NO se mezclan entre ejemplos);
                    el rótulo del último token de cada segmento es -100 (no predice el ejemplo siguiente). 0 = un ejemplo por pasada.
  --relleno R       cada caja se rellena a múltiplo de R tokens (segmento aparte, sin rótulo) para acotar las formas → compilaciones
  --ckpt 1|0        checkpoint de activaciones por capa

Retomar SIN perder lo aprendido:
  --desde <adaptador>  carga el LoRA (p. ej. el de Modal, 4b_v1) como entrenable;
  --paso-inicial N     el coseno sigue desde el paso N del plan (estado.json de Modal: pasos_hechos) en vez de empezar de 0;
  --plan-pasos P       total de pasos del plan original (Modal: ceil(8579*1/16)=537); el coseno va hasta P;
  --recalentar K       los momentos de Adam no viajan con el adaptador de Modal: K pasos de rampa lineal hasta el lr del coseno.
  Este entrenador guarda en cada punto: adaptador + optimizador + programador + orden + posición (estado_entrenador.pt) y
  --reanudar <carpeta> sigue EXACTO desde ahí.

  python entrenar_b60.py --modelo M --datos train.jsonl --salida S [--desde A --paso-inicial N --plan-pasos P] [--solo-medir N]
  --perfil N   perfila (torch.profiler, CPU+XPU) N pasadas y escribe la tabla en <salida>/perfil_*.txt"""
from __future__ import annotations

import argparse
import json

import numpy as np
import math
import os
import random
import sys
import time

T_ARRANQUE = time.time()
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from codificar import cargar, codificar, parchar_xpu  # noqa: E402  (misma codificación que Modal y que el original)


# ----------------------------------------------------------------------------------------------------------------------------------
# empaquetado
def cajas_del_paso(largos: list[int], cap: int) -> list[list[int]]:
    """Primer ajuste decreciente: índices (dentro del paso) agrupados en cajas de hasta `cap` tokens. Un ejemplo más largo que cap
    va solo en su caja."""
    orden = sorted(range(len(largos)), key=lambda i: -largos[i])
    cajas, llenos = [], []
    for i in orden:
        for c, ll in enumerate(llenos):
            if ll + largos[i] <= cap:
                cajas[c].append(i)
                llenos[c] += largos[i]
                break
        else:
            cajas.append([i])
            llenos.append(largos[i])
    return cajas


def armar_caja(ejs: list[dict], acum: int, relleno: int, pad_id: int):
    """Concatena ejemplos: ids, objetivo desplazado (t predice t+1, -100 al final de cada segmento), peso por token
    1/(n_i·acum) (misma pérdida que el original), posiciones desde 0 por segmento y cu_seqlens."""
    ids, obj, peso, pos, cu = [], [], [], [], [0]
    for e in ejs:
        x, l = list(map(int, e["input_ids"])), list(map(int, e["labels"]))
        y = l[1:] + [-100]
        n = sum(1 for t in y if t != -100)
        ids += x
        obj += y
        peso += [1.0 / (n * acum) if t != -100 else 0.0 for t in y]
        pos += list(range(len(x)))
        cu.append(len(ids))
    real = len(ids)
    if relleno > 1 and len(ids) % relleno:
        r = relleno - len(ids) % relleno
        ids += [pad_id] * r
        obj += [-100] * r
        peso += [0.0] * r
        pos += list(range(r))
        cu.append(len(ids))
    return ids, obj, peso, pos, cu, real


# ----------------------------------------------------------------------------------------------------------------------------------
# parches del modelo
MODO: dict = {}           # gdn, conv, atn, umbral_sdpa, trozo — se lee en cada llamada (la prueba de equivalencia lo cambia en caliente)


def parchar_autotune() -> None:
    """2-dic: en la B60 algunas configuraciones del autoajuste de fla (p. ej. chunk_scaled_dot_kkt_fwd_kernel) no compilan:
    «total scratch space exceeds HW supported limit: 329408 bytes (max PTSS 262144)» → ZE_RESULT_ERROR_MODULE_BUILD_FAILURE.
    El autoajustador de Triton descarta las configuraciones inválidas de CUDA (OutOfResources, PTXASError) pero no ésta: se la
    trata igual (tiempo infinito = descartada). No cambia ninguna cuenta: solo qué configuración de bloques se elige."""
    from triton.runtime import autotuner as at
    if getattr(at.Autotuner._bench, "_b60", False):
        return
    original = at.Autotuner._bench

    def _bench(self, *args, config, **meta):
        try:
            return original(self, *args, config=config, **meta)
        except Exception as e:  # noqa: BLE001
            if type(e).__name__ == "IntelGPUError" or "MODULE_BUILD_FAILURE" in str(e):
                print(f"  autoajuste: descartada {config} de {getattr(self.fn, '__name__', '?')} (no compila en la B60)", flush=True)
                return [float("inf")] * 3
            raise
    _bench._b60 = True
    at.Autotuner._bench = _bench


KERNELS_CALIENTES = [   # perfil 2-dic (caja de 8K, adelante+atrás 1.117 ms): estos 7 son el 99 % del núcleo GDN de fla en la B60
    ("fla.ops.common.chunk_delta_h", "chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64"),    # 336 ms
    ("fla.ops.gated_delta_rule.wy_fast", "prepare_wy_repr_bwd_kernel"),                      # 301 ms
    ("fla.ops.common.chunk_o", "chunk_bwd_kernel_dqkwg"),                                    # 242 ms
    ("fla.ops.common.chunk_delta_h", "chunk_gated_delta_rule_fwd_kernel_h_blockdim64"),      # 2 × 55 ms
    ("fla.ops.common.chunk_o", "chunk_fwd_kernel_o"),                                        # 62 ms
    ("fla.ops.gated_delta_rule.wy_fast", "recompute_w_u_fwd_kernel"),                        # 2 × 16 ms
    ("fla.ops.common.chunk_o", "chunk_bwd_kernel_dv_local"),                                 # 22 ms
]


def _autoajustador(obj):
    """fla envuelve el autoajustador con @triton.heuristics: el Autotuner queda en .fn."""
    while obj is not None and not hasattr(obj, "configs") and hasattr(obj, "fn"):
        obj = obj.fn
    return obj if hasattr(obj, "configs") else None


def ampliar_configs(warps=(8, 16, 32), bv=(64,)) -> list[str]:
    """fla solo prueba 2–4 warps en los kernels del backward (pensado para NVIDIA). En Xe2 un «warp» es un subgrupo: con pocos
    subgrupos cada hilo carga más registros y desborda (issue intel-xpu-backend-for-triton #6910: el estado h rinde con 16).
    Se agregan copias de cada configuración existente con más warps (mismos bloques: la cuenta es la misma). El autoajuste
    elige midiendo; las que no compilan se descartan (parchar_autotune)."""
    import importlib
    import triton
    hechos = []
    for mod, nombre in KERNELS_CALIENTES:
        at = _autoajustador(getattr(importlib.import_module(mod), nombre, None))
        if at is None or getattr(at, "_b60_ampliado", False):
            continue
        vistos = {(tuple(sorted(c.kwargs.items())), c.num_warps, c.num_stages) for c in at.configs}
        nuevos = []
        for c in list(at.configs):
            variantes = [dict(c.kwargs)] + ([{**c.kwargs, "BV": x} for x in bv] if "BV" in c.kwargs else [])
            for kw in variantes:
                for w in (c.num_warps, *warps):
                    clave = (tuple(sorted(kw.items())), w, c.num_stages)
                    if clave not in vistos:
                        vistos.add(clave)
                        nuevos.append(triton.Config(kw, num_warps=w, num_stages=c.num_stages))
        at.configs = list(at.configs) + nuevos
        at._b60_ampliado = True
        hechos.append(f"{nombre}: {len(at.configs)} configs (+{len(nuevos)})")
    return hechos


def ganadores() -> dict:
    """Configuración elegida por el autoajuste para cada kernel caliente (por clave de autoajuste)."""
    import importlib
    out = {}
    for mod, nombre in KERNELS_CALIENTES:
        at = _autoajustador(getattr(importlib.import_module(mod), nombre, None))
        for k, c in (getattr(at, "cache", None) or {}).items():
            out.setdefault(nombre, []).append({"clave": [str(x) for x in k], "kwargs": c.kwargs, "num_warps": c.num_warps,
                                               "num_stages": c.num_stages})
    return out


def parchar_modelo(gdn: str, conv: str, atn: str, umbral_sdpa: int, trozo: int):
    MODO.update(gdn=gdn, conv=conv, atn=atn, umbral_sdpa=umbral_sdpa, trozo=trozo)
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint
    from transformers import AttentionInterface
    import transformers.models.qwen3_5.modeling_qwen3_5 as mq

    ref_gdn = getattr(mq.torch_chunk_gated_delta_rule, "__wrapped__", mq.torch_chunk_gated_delta_rule)  # la de PyTorch puro
    try:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule as fla_gdn
        from fla.modules.convolution import causal_conv1d as fla_conv
        parchar_autotune()
    except ImportError:
        fla_gdn = fla_conv = None
        assert gdn == "torch" and conv == "torch", "fla no está instalado"

    def por_segmento(fn, lim, *xs):
        """Aplica fn a cada segmento [a, b) de la caja (dim 1) y concatena: separa ejemplos sin cu_seqlens."""
        if lim is None:
            return fn(*xs)
        return torch.cat([fn(*(x[:, a_:b_] for x in xs)) for a_, b_ in zip(lim, lim[1:])], dim=1)

    def conv_torch(m, w, bias):
        T_ = m.shape[1]
        y = F.conv1d(m.transpose(1, 2), w.unsqueeze(1), bias, padding=w.shape[-1] - 1, groups=m.shape[-1])[:, :, :T_]
        return F.silu(y).transpose(1, 2)

    def gdn_forward(self, hidden_states, cache=None, attention_mask=None, **kw):
        assert cache is None, "entrenar_b60: el parche de GatedDeltaNet es solo para entrenar (sin caché)"
        cu = kw.get("cu_seq_lens_q")
        B, T, _ = hidden_states.shape
        mixed = self.in_proj_qkv(hidden_states)                        # [B, T, C]
        z = self.in_proj_z(hidden_states).reshape(B, T, -1, self.head_v_dim)
        b = self.in_proj_b(hidden_states)
        a = self.in_proj_a(hidden_states)
        w = self.conv1d.weight.squeeze(1)                              # [C, 4]
        if MODO["conv"] == "fla":
            mixed, _ = fla_conv(mixed, w, self.conv1d.bias, activation=self.activation, cu_seqlens=cu)
        else:                                                           # referencia, segmento por segmento si hay caja
            mixed = por_segmento(lambda m: conv_torch(m, w, self.conv1d.bias), kw.get("_cu_lista") if cu is not None else None,
                                 mixed)
        q, k, v = torch.split(mixed, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
        q = q.reshape(B, T, -1, self.head_k_dim)
        k = k.reshape(B, T, -1, self.head_k_dim)
        v = v.reshape(B, T, -1, self.head_v_dim)
        beta = b.sigmoid()
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
        if MODO["gdn"] == "fla":
            o, _ = fla_gdn(q, k, v, g=g, beta=beta, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=True,
                           cu_seqlens=cu)
        else:                                                           # referencia PyTorch, segmento por segmento si hay caja
            o = por_segmento(lambda q_, k_, v_, g_, b_: ref_gdn(q_, k_, v_, g=g_, beta=b_, initial_state=None, output_final_state=False,
                                                                use_qk_l2norm_in_kernel=True)[0],
                             kw.get("_cu_lista") if cu is not None else None, q, k, v, g, beta)
        o = self.norm(o.reshape(-1, self.head_v_dim), z.reshape(-1, self.head_v_dim)).reshape(B, T, -1)
        return self.out_proj(o)

    mq.Qwen3_5GatedDeltaNet.forward = gdn_forward

    # MLP por TRAMOS de tokens en secuencias largas (operación por token → resultado idéntico), cada tramo con su recálculo:
    # baja el pico de los intermedios (gate, up, act, producto y copias del dropout de LoRA: ~4 GB a 24K) a uno por tramo.
    mlp_original = mq.Qwen3_5MLP.forward

    def mlp_forward(self, x):
        T_ = x.shape[1]
        tramo = MODO.get("tramo_mlp", 0)
        if not tramo or T_ <= tramo or not torch.is_grad_enabled():
            return mlp_original(self, x)
        return torch.cat([checkpoint(mlp_original, self, x[:, i:i + tramo], use_reentrant=False) for i in range(0, T_, tramo)], 1)

    mq.Qwen3_5MLP.forward = mlp_forward

    # NORMAS FUSIONADAS (Triton de fla), activables con MODO["normas"]: la misma cuenta en un solo kernel, todo en fp32.
    norma_original = mq.Qwen3_5RMSNorm.forward
    norma_gate_original = mq.Qwen3_5RMSNormGated.forward

    def norma_forward(self, x):
        if not MODO.get("normas"):
            return norma_original(self, x)
        from fla.modules.norm.layernorm import rms_norm
        w1 = 1.0 + self.weight.float()                                  # Qwen3.5: «zero-centered» → (1 + w)
        return rms_norm(x, w1, None, eps=self.eps).to(x.dtype)

    def norma_gate_forward(self, hidden_states, gate):
        if not MODO.get("normas"):
            return norma_gate_original(self, hidden_states, gate)
        from fla.modules.norm.fused_norm_gate import rms_norm_gated
        return rms_norm_gated(hidden_states, gate, self.weight, None, activation="silu", eps=self.variance_epsilon).to(hidden_states.dtype)

    mq.Qwen3_5RMSNorm.forward = norma_forward
    mq.Qwen3_5RMSNormGated.forward = norma_gate_forward

    def repetir(x, n):
        return x if n == 1 else x[:, :, None].expand(x.shape[0], x.shape[1], n, x.shape[2], x.shape[3]).reshape(
            x.shape[0], x.shape[1] * n, x.shape[2], x.shape[3])

    def causal_trozos(q, k, v, scaling):
        s = q.shape[2]
        partes = []
        tz = MODO.get("trozo_largo") or MODO["trozo"]
        for a in range(0, s, tz):
            b = min(s, a + tz)
            m = torch.ones(b - a, b, dtype=torch.bool, device=q.device).tril(diagonal=a)
            fn = lambda q_, k_, v_, m=m: F.scaled_dot_product_attention(q_, k_, v_, attn_mask=m, scale=scaling)  # noqa: E731
            partes.append(checkpoint(fn, q[:, :, a:b], k[:, :, :b], v[:, :, :b], use_reentrant=False)
                          if torch.is_grad_enabled() else fn(q[:, :, a:b], k[:, :, :b], v[:, :, :b]))
        return torch.cat(partes, dim=2)

    def causal_seg(q, k, v, scaling):
        if MODO["atn"] == "trozos" or q.shape[2] > MODO["umbral_sdpa"]:
            return causal_trozos(q, k, v, scaling)
        return F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scaling)

    def atencion_b60(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kw):
        g = query.shape[1] // key.shape[1]
        if MODO.get("gqa_nativa"):
            # Linux / torch 2.15: SDPA de XPU con GQA nativa (sin repetir K/V) y eficiente en memoria; verificada con
            # gradientes contra fp32 (verificar_atencion.py). Los trozos con máscara dan gradientes MAL desde 4K en esa versión.
            sd = lambda q_, k_, v_: F.scaled_dot_product_attention(q_, k_, v_, is_causal=True, scale=scaling,  # noqa: E731
                                                                   enable_gqa=g > 1)
            cu = kw.get("cu_seq_lens_q")
            if cu is None:
                out = sd(query, key, value)
            else:
                lim = kw["_cu_lista"]
                out = torch.cat([sd(query[:, :, a:b], key[:, :, a:b], value[:, :, a:b]) for a, b in zip(lim, lim[1:])], dim=2)
            return out.transpose(1, 2).contiguous(), None
        key, value = repetir(key, g), repetir(value, g)
        cu = kw.get("cu_seq_lens_q")
        if cu is None:
            out = causal_seg(query, key, value, scaling)
        else:
            lim = kw["_cu_lista"]                                   # los mismos límites, ya en la CPU (sin sincronizar)
            out = torch.cat([causal_seg(query[:, :, a:b], key[:, :, a:b], value[:, :, a:b], scaling)
                             for a, b in zip(lim, lim[1:])], dim=2)
        return out.transpose(1, 2).contiguous(), None

    AttentionInterface.register("b60", atencion_b60)
    return "b60"


# ----------------------------------------------------------------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", required=True)
    ap.add_argument("--datos", required=True)
    ap.add_argument("--salida", default="adaptadores/b60")
    ap.add_argument("--max-len", type=int, default=24576)
    ap.add_argument("--epocas", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--warmup-ratio", type=float, default=0.05)
    ap.add_argument("--r", type=int, default=32)
    ap.add_argument("--alfa", type=int, default=64)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--acum", type=int, default=16)
    ap.add_argument("--semilla", type=int, default=7)
    ap.add_argument("--semilla-orden", type=int, default=0, help="semilla del barajado por época (0 = semilla+1000)")
    ap.add_argument("--pasos-max", type=int, default=0)
    ap.add_argument("--solo-medir", type=int, default=0)
    ap.add_argument("--perfil", type=int, default=0)
    ap.add_argument("--perfil-desde", type=int, default=0, help="pasadas sin perfilar antes (calentamiento: compilación, autoajuste)")
    ap.add_argument("--guardar-cada", type=int, default=0)
    ap.add_argument("--minutos-max", type=float, default=0)
    ap.add_argument("--desde", default="")
    ap.add_argument("--reanudar", default="", help="carpeta de un punto de ESTE entrenador (estado_entrenador.pt): sigue exacto")
    ap.add_argument("--paso-inicial", type=int, default=0)
    ap.add_argument("--plan-pasos", type=int, default=0)
    ap.add_argument("--recalentar", type=int, default=0)
    ap.add_argument("--ampliar", default="8,16,32,64", help="warps extra del autoajuste de los kernels GDN calientes ('' = los de fla)")
    ap.add_argument("--gdn", choices=["fla", "torch"], default="fla")
    ap.add_argument("--conv", choices=["fla", "torch"], default="fla")
    ap.add_argument("--atn", choices=["auto", "trozos"], default="auto")
    ap.add_argument("--umbral-sdpa", type=int, default=4096, help="Linux (torch 2.15): poner 1000000 = SDPA nativa siempre (los trozos dan gradientes MAL)")
    ap.add_argument("--trozo", type=int, default=1024)
    ap.add_argument("--sin-ckpt", type=int, default=0, help="N capas (las últimas) SIN checkpoint en cajas de hasta --sin-ckpt-T tokens")
    ap.add_argument("--sin-ckpt-T", type=int, default=16384)
    ap.add_argument("--adam-fusionado", type=int, default=0, help="1 = AdamW(fused=True) (misma cuenta, un solo kernel)")
    ap.add_argument("--normas-fusionadas", type=int, default=0, help="1 = RMSNorm y norma con compuerta de fla (Triton)")
    ap.add_argument("--lora-fusionada", default="0", help="0 | exacta | mixta: capa LoRA en una sola GEMM (lora_fusionada.py)")
    ap.add_argument("--gqa-nativa", type=int, default=0, help="1 = SDPA causal con GQA nativa en todo largo (Linux, torch ≥ 2.15)")
    ap.add_argument("--empaque", type=int, default=16384)
    ap.add_argument("--relleno", type=int, default=1024)
    ap.add_argument("--ckpt", type=int, default=1)
    ap.add_argument("--trozo-ce", type=int, default=256)
    ap.add_argument("--tramo-mlp", type=int, default=4096, help="MLP por tramos de N tokens cuando la caja es más larga (0 = nunca)")
    ap.add_argument("--sin-orden-mezcla", action="store_true", help="medición: procesar los ejemplos en el orden del archivo")
    ap.add_argument("--tope-memoria", type=float, default=0.94, help="fracción máxima de la VRAM (evita la paginación de Windows)")
    ap.add_argument("--trozo-largo", type=int, default=512, help="trozo de consultas de la atención en segmentos > umbral-sdpa")
    ap.add_argument("--sincronizar", action="store_true", help="diagnóstico: sincroniza y anota tras cada capa (adelante y atrás)")
    ap.add_argument("--pila", type=int, default=0, help="diagnóstico: vuelca la pila de Python cada N segundos")
    ap.add_argument("--versiones", default="", help="carpeta de versiones: cada corrida escribe en una NUEVA vNNN_<nombre> (nunca sobrescribe)")
    ap.add_argument("--nombre", default="b60")
    ap.add_argument("--extra", default="", help="jsonl de ejemplos extra (p. ej. APROBADO_PARA_ENTRENAR) que se agregan a la época")
    ap.add_argument("--extra-factor", type=int, default=1, help="cuántas copias de cada ejemplo extra (en posiciones distintas del barajado)")
    ap.add_argument("--repaso", default="", help="jsonl de repaso (lo ya aprendido) que se mezcla con el lote nuevo")
    ap.add_argument("--repaso-frac", type=float, default=0.0, help="fracción de los tokens SUPERVISADOS totales que viene del repaso")
    ap.add_argument("--no-verificar-hashes", action="store_true", help="retomar aunque cambien dataset/base (NO recomendado)")
    ap.add_argument("--detalle", action="store_true", help="una línea por caja: tokens, segmentos, segundos, tok/s, memoria pico")
    a = ap.parse_args()
    if a.pila:                                          # diagnóstico: pila de Python cada N s en el registro
        import faulthandler
        faulthandler.dump_traceback_later(a.pila, repeat=True)

    # carpeta de salida: NUNCA se sobrescribe un adaptador existente
    if a.versiones and not a.solo_medir:
        vd = Path(a.versiones)
        vd.mkdir(parents=True, exist_ok=True)
        nums = [int(d.name[1:4]) for d in vd.iterdir() if d.is_dir() and len(d.name) > 4 and d.name[0] == "v" and d.name[1:4].isdigit()]
        a.salida = str(vd / f"v{(max(nums) + 1 if nums else 1):03d}_{a.nombre}")
    if not a.solo_medir:
        if (Path(a.salida) / "adapter_model.safetensors").exists():
            sys.exit(f"{a.salida} ya tiene un adaptador: no se sobrescribe (usar --versiones o otra --salida)")
    print("salida:", a.salida, flush=True)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.modelo)

    def competencia(m):
        me = m.get("meta") or {}
        return str(me.get("competencia") or me.get("tarea") or "?").split("_")[0]

    def codificar_todo(lista, origen):
        out, fuera_ = [], 0
        for m in lista:
            ej, _t, n = codificar(tok, m, a.max_len)
            if ej is None:
                fuera_ += 1
                continue
            ej["_comp"], ej["_origen"] = competencia(m), origen
            ej["_id"] = (m.get("meta") or {}).get("id")
            ej["_sup"] = sum(1 for t in ej["labels"] if t != -100)
            # 3-dic: el host tiene 14 GB y la carga en listas de Python (≈ 70 B por token) dejó sin RAM al escritorio
            ej["input_ids"] = np.asarray(ej["input_ids"], dtype=np.int32)
            ej["labels"] = np.asarray(ej["labels"], dtype=np.int32)
            out.append(ej)
        return out, fuera_

    datos = cargar(Path(a.datos))
    random.Random(a.semilla).shuffle(datos)                           # igual que entrenar_chico
    ejemplos, fuera = codificar_todo(datos, "nuevo")
    del datos
    extra_info = None
    if a.extra:
        crudos = cargar(Path(a.extra))
        # _no_aprender: codificar() lo IGNORA en silencio si el número de turnos del asistente no coincide con los tramos que
        # encuentra en el texto → aquí se exige que coincida en cada ejemplo extra marcado (si no, no se entrena).
        from codificar_chequeo import chequear_no_aprender
        malos = chequear_no_aprender(tok, crudos, a.max_len)
        if malos:
            sys.exit(f"--extra: {len(malos)} ejemplos con _no_aprender que codificar() no puede aplicar: {malos[:10]}")
        ext, fuera_e = codificar_todo(crudos, "extra")
        if fuera_e:
            sys.exit(f"--extra: {fuera_e} ejemplos quedan fuera (largo > {a.max_len} o sin turnos): revisar el archivo")
        ids_e = [e.get("_id") for e in ext]
        ejemplos = ejemplos + [dict(e) for e in ext for _ in range(a.extra_factor)]
        random.Random(a.semilla + 41).shuffle(ejemplos)
        extra_info = {"archivo": a.extra, "ejemplos": len(ext), "factor": a.extra_factor, "ids": ids_e,
                      "tokens_supervisados": sum(e["_sup"] for e in ext)}
        print(f"extra: {len(ext)} ejemplos × {a.extra_factor} · {extra_info['tokens_supervisados']} tokens supervisados c/u", flush=True)
    mezcla = {}
    if a.repaso and a.repaso_frac > 0:
        # repaso estratificado por competencia según TOKENS SUPERVISADOS (no por filas): del repaso se toman, al azar con
        # semilla, ejemplos de cada competencia hasta cubrir su parte de R = frac/(1-frac)·(tokens supervisados del lote nuevo),
        # repartida como en el propio repaso.
        rep, _f = codificar_todo(cargar(Path(a.repaso)), "repaso")
        S_new = sum(e["_sup"] for e in ejemplos)
        R = a.repaso_frac / (1 - a.repaso_frac) * S_new
        por_c = {}
        for e in rep:
            por_c.setdefault(e["_comp"], []).append(e)
        S_rep = sum(e["_sup"] for e in rep)
        rr = random.Random(a.semilla + 17)
        elegidos = []
        for c in sorted(por_c):
            meta_c = R * sum(e["_sup"] for e in por_c[c]) / max(1, S_rep)
            lst = por_c[c][:]
            rr.shuffle(lst)
            acum_c = 0
            for e in lst:
                if acum_c >= meta_c:
                    break
                elegidos.append(e)
                acum_c += e["_sup"]
        ejemplos = ejemplos + elegidos
        random.Random(a.semilla + 29).shuffle(ejemplos)
    for e in ejemplos:
        d = mezcla.setdefault(e["_comp"], {"nuevo_ej": 0, "nuevo_sup": 0, "repaso_ej": 0, "repaso_sup": 0, "extra_ej": 0, "extra_sup": 0})
        d[f"{e['_origen']}_ej"] = d.get(f"{e['_origen']}_ej", 0) + 1
        d[f"{e['_origen']}_sup"] = d.get(f"{e['_origen']}_sup", 0) + e["_sup"]
    print("mezcla por competencia (ejemplos / tokens supervisados):", flush=True)
    for c, d in sorted(mezcla.items()):
        print(f"  {c:24s} nuevo {d['nuevo_ej']:5d} / {d['nuevo_sup']:8d} · repaso {d['repaso_ej']:5d} / {d['repaso_sup']:8d} · "
              f"extra {d['extra_ej']:4d} / {d['extra_sup']:7d}", flush=True)

    import hashlib

    def md5_archivo(pth):
        h = hashlib.md5()
        with open(pth, "rb") as fh:
            for bl in iter(lambda: fh.read(1 << 24), b""):
                h.update(bl)
        return h.hexdigest()

    def md5_modelo(carpeta):
        """md5 de cada .safetensors y del config (caché por ruta+tamaño+fecha en ~/.cache/b60_hashes.json)."""
        cache_p = Path.home() / ".cache" / "b60_hashes.json"
        cache = json.loads(cache_p.read_text()) if cache_p.exists() else {}
        out = {}
        for f in sorted(Path(carpeta).glob("*.safetensors")) + [Path(carpeta) / "config.json"]:
            if not f.exists():
                continue
            st = f.stat()
            k = f"{f.resolve()}|{st.st_size}|{int(st.st_mtime)}"
            if k not in cache:
                cache[k] = md5_archivo(f)
            out[f.name] = cache[k]
        cache_p.parent.mkdir(parents=True, exist_ok=True)
        cache_p.write_text(json.dumps(cache))
        return out

    hashes = {"datos": md5_archivo(a.datos), "repaso": md5_archivo(a.repaso) if a.repaso else None,
              "extra": md5_archivo(a.extra) if a.extra else None,
              "base": md5_modelo(a.modelo),
              "adaptador_partida": md5_archivo(Path(a.desde) / "adapter_model.safetensors") if a.desde else None}
    print(f"muestras: {len(ejemplos)} (fuera por largo o sin turnos: {fuera}) · tokens {sum(len(e['input_ids']) for e in ejemplos)}",
          flush=True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    import torch
    disp = "xpu" if hasattr(torch, "xpu") and torch.xpu.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    if disp == "xpu" and a.tope_memoria:
        # 2-dic: si la reserva pasa la VRAM, Windows pagina la memoria de la GPU por PCIe y todo se vuelve 20–50× más lento
        # (GPU y CPU «ociosas»). Mejor fallar con OutOfMemory que paginar en silencio.
        torch.xpu.set_per_process_memory_fraction(a.tope_memoria)
    if disp == "xpu":
        nombre = torch.xpu.get_device_name(0)
        print("dispositivo:", nombre, flush=True)
        if "B60" not in nombre and not os.environ.get("B60_PERMITIR_OTRA"):
            sys.exit(f"el dispositivo 0 es «{nombre}», no la B60: fijar ONEAPI_DEVICE_SELECTOR")
    if a.gdn == "torch" and disp == "xpu":
        parchar_xpu(a.trozo)                                          # solve_triangular por bloques (como el original)
    impl = parchar_modelo(a.gdn, a.conv, a.atn, a.umbral_sdpa, a.trozo)
    MODO["tramo_mlp"] = a.tramo_mlp
    MODO["trozo_largo"] = a.trozo_largo
    MODO["gqa_nativa"] = a.gqa_nativa
    MODO["normas"] = a.normas_fusionadas
    if a.lora_fusionada != "0":
        import lora_fusionada
        lora_fusionada.MODO["variante"] = a.lora_fusionada
        print(lora_fusionada.instalar(), "· variante", a.lora_fusionada, flush=True)
    if a.ampliar and a.gdn == "fla":
        for x in ampliar_configs(tuple(int(w) for w in a.ampliar.split(","))):
            print("autoajuste ampliado:", x, flush=True)

    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM
    modelo = AutoModelForCausalLM.from_pretrained(a.modelo, dtype=torch.bfloat16, attn_implementation=impl, device_map=disp)
    modelo.config.use_cache = False
    if a.ckpt:
        modelo.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        modelo.enable_input_require_grads()
    origen = a.reanudar or a.desde
    if origen:
        modelo = PeftModel.from_pretrained(modelo, origen, is_trainable=True)
        print("se sigue desde el adaptador", origen, flush=True)
    else:
        cfg = LoraConfig(r=a.r, lora_alpha=a.alfa, lora_dropout=a.dropout, target_modules="all-linear", task_type="CAUSAL_LM")
        modelo = get_peft_model(modelo, cfg)
    modelo.print_trainable_parameters()
    if a.sincronizar:                                   # diagnóstico: localizar una operación que falla en la GPU
        def _gancho(nombre):
            def adelante(m, i, o):
                torch.xpu.synchronize(); print("  ok adelante", nombre, flush=True)
            def atras(m, gi, go):
                torch.xpu.synchronize(); print("  ok atrás", nombre, flush=True)
            return adelante, atras
        for n_, m_ in modelo.named_modules():
            if n_.count(".") <= 5 and (n_.endswith(("linear_attn", "self_attn", "mlp", "embed_tokens", "norm")) or "layers." in n_ and n_.split(".")[-1].isdigit()):
                f_, b_ = _gancho(n_)
                m_.register_forward_hook(f_)
                m_.register_full_backward_hook(b_)
    modelo.to(disp)
    base = modelo.get_base_model()
    tronco, cabeza = base.model, base.lm_head
    from torch.utils.checkpoint import checkpoint as _ckpt

    def _ce(hs, ys, ws):
        return (torch.nn.functional.cross_entropy(cabeza(hs).float(), ys, reduction="none") * ws).sum()

    def pasada(ids, obj, peso, pos, cu, empaquetado: bool):
        """Pérdida ponderada (ya dividida por n_i·acum) de una caja."""
        x = torch.tensor([ids], device=disp)
        kw = {"attention_mask": {"full_attention": None, "linear_attention": None}}   # la atención la arma atencion_b60
        if empaquetado:
            kw.update({"position_ids": torch.tensor([pos], device=disp),
                       "cu_seq_lens_q": torch.tensor(cu, device=disp, dtype=torch.int32), "_cu_lista": cu})
        h = tronco(input_ids=x, **kw).last_hidden_state[0]
        # posiciones con rótulo calculadas en la CPU (sin nonzero ni sincronizar) y juntadas TRAMO POR TRAMO: 3-dic, en
        # torch 2.15/XPU un index_select de todas las posiciones a la vez disparó «vectorized gather kernel index out of
        # bounds» (DEVICE_LOST) en una caja de 18K. La cuenta es la misma.
        idx = [i for i, t in enumerate(obj) if t != -100]
        total = None
        for i in range(0, len(idx), a.trozo_ce):
            tr = idx[i:i + a.trozo_ce]
            s_ = torch.tensor(tr, device=disp)
            args_ = (h.index_select(0, s_), torch.tensor([obj[j] for j in tr], device=disp),
                     torch.tensor([peso[j] for j in tr], device=disp, dtype=torch.float32))
            p = _ckpt(_ce, *args_, use_reentrant=False) if torch.is_grad_enabled() else _ce(*args_)
            total = p if total is None else total + p
        return total

    params = [p for p in modelo.parameters() if p.requires_grad]
    try:
        opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.weight_decay, betas=(0.9, 0.99), fused=bool(a.adam_fusionado) or None)
    except (RuntimeError, TypeError) as e:
        print("AdamW fusionado no disponible:", e, flush=True)
        opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.weight_decay, betas=(0.9, 0.99))
    capas_dec = [m for m in tronco.modules() if hasattr(m, "gradient_checkpointing") and type(m).__name__.endswith("DecoderLayer")]
    plan = a.plan_pasos or math.ceil(len(ejemplos) * a.epocas / a.acum)
    calent = max(1, int(a.warmup_ratio * plan))
    p0 = a.paso_inicial

    def factor(s_local: int) -> float:                 # s_local cuenta desde 0 en ESTA corrida; el plan sigue en p0 + s_local
        s = p0 + s_local
        if s < calent:
            f = (s + 1) / calent
        else:
            f = 0.5 * (1 + math.cos(math.pi * min(1.0, (s - calent) / max(1, plan - calent))))
        if a.recalentar and s_local < a.recalentar:
            f *= (s_local + 1) / a.recalentar
        return f
    sched = torch.optim.lr_scheduler.LambdaLR(opt, factor)

    # orden: permutación por época con semilla propia (se guarda; Modal usaba random.shuffle global SIN semilla)
    so = a.semilla_orden or a.semilla + 1000
    def permutacion(ep: int) -> list[int]:
        o = list(range(len(ejemplos)))
        if not a.sin_orden_mezcla:
            random.Random(so * 1000 + ep).shuffle(o)
        return o
    epoca, cursor, paso_local = 0, 0, 0
    orden_guardado = None
    if a.reanudar:
        est = torch.load(Path(a.reanudar) / "estado_entrenador.pt", map_location="cpu", weights_only=False)
        viejos = est.get("hashes") or {}
        for k_ in ("datos", "repaso", "extra", "base"):
            if viejos.get(k_) != hashes.get(k_):
                msg = f"retomar: el hash de «{k_}» cambió ({viejos.get(k_)} → {hashes.get(k_)})"
                if not a.no_verificar_hashes:
                    sys.exit(msg + ": no se retoma (usar --no-verificar-hashes solo a sabiendas)")
                print("AVISO", msg, flush=True)
        opt.load_state_dict(est["opt"])
        sched.load_state_dict(est["sched"])
        epoca, cursor, paso_local = est["epoca"], est["cursor"], est["paso_local"]
        orden_guardado = est.get("orden")
        if est.get("rng"):
            random.setstate(est["rng"]["python"])
            torch.set_rng_state(est["rng"]["torch"])
            if disp == "xpu" and est["rng"].get("xpu") is not None:
                torch.xpu.set_rng_state(est["rng"]["xpu"])
        hashes["adaptador_partida"] = md5_archivo(Path(a.reanudar) / "adapter_model.safetensors")
        print(f"reanudado exacto: época {epoca} · cursor {cursor} · paso local {paso_local}", flush=True)
    total = a.solo_medir or a.pasos_max or (plan - p0)

    def guardar(carpeta: Path):
        carpeta.mkdir(parents=True, exist_ok=True)
        modelo.save_pretrained(carpeta)
        rng = {"python": random.getstate(), "torch": torch.get_rng_state(),
               "xpu": torch.xpu.get_rng_state() if disp == "xpu" else None}
        torch.save({"opt": opt.state_dict(), "sched": sched.state_dict(), "epoca": epoca, "cursor": cursor,
                    "paso_local": paso_local, "args": vars(a), "rng": rng, "orden": orden, "hashes": hashes,
                    "ids": [e.get("_id") for e in ejemplos]}, carpeta / "estado_entrenador.pt")
        (carpeta / "estado.json").write_text(json.dumps({"pasos_hechos": p0 + paso_local, "paso_inicial": p0, "plan_pasos": plan,
                                                         "acum": a.acum, "semilla": a.semilla, "semilla_orden": so,
                                                         "ejemplos": len(ejemplos), "lr": a.lr, "epoca": epoca, "cursor": cursor,
                                                         "minutos": round((time.time() - T_ARRANQUE) / 60, 1)}), encoding="utf-8")

    prof = None

    def empezar_perfil():
        from torch.profiler import ProfilerActivity, profile
        act = [ProfilerActivity.CPU] + ([ProfilerActivity.XPU] if disp == "xpu" else [ProfilerActivity.CUDA] if disp == "cuda" else [])
        p = profile(activities=act, record_shapes=True, with_stack=False)
        p.__enter__()
        return p
    if a.perfil and not a.perfil_desde:
        prof = empezar_perfil()
    if not a.solo_medir:
        import platform
        Path(a.salida).mkdir(parents=True, exist_ok=True)
        try:
            import fla
            vfla = fla.__version__
        except ImportError:
            vfla = None
        import peft
        import transformers
        manif = {"inicio": time.strftime("%Y-%m-%d %H:%M:%S"), "host": platform.node(), "args": vars(a), "hashes": hashes,
                 "ejemplos": len(ejemplos), "tokens": sum(len(e["input_ids"]) for e in ejemplos),
                 "tokens_supervisados": sum(e["_sup"] for e in ejemplos), "mezcla": mezcla, "plan_pasos": plan,
                 "extra": extra_info,
                 "versiones": {"torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__,
                               "fla": vfla}}
        (Path(a.salida) / "MANIFIESTO.json").write_text(json.dumps(manif, ensure_ascii=False, indent=1), encoding="utf-8")
    pasadas = 0
    modelo.train()
    t0, toks, relleno_tot = time.time(), 0, 0
    orden = orden_guardado if orden_guardado is not None else permutacion(epoca)
    sincr = torch.xpu.synchronize if disp == "xpu" else (torch.cuda.synchronize if disp == "cuda" else (lambda: None))
    while paso_local < total:
        if cursor + a.acum > len(orden):               # nueva época (el resto que no llena un paso se descarta, como el original)
            epoca, cursor = epoca + 1, 0
            orden = permutacion(epoca)
        idx = orden[cursor:cursor + a.acum]
        lote = [ejemplos[i] for i in idx]
        perdida_paso, toks_paso, ta = 0.0, 0, time.time()
        if a.empaque:
            grupos = cajas_del_paso([len(e["input_ids"]) for e in lote], a.empaque)
        else:
            grupos = [[i] for i in range(len(lote))]
        for gr in grupos:
            ids, obj, peso, pos, cu, real = armar_caja([lote[i] for i in gr], a.acum, a.relleno if a.empaque else 1, pad_id)
            if a.detalle:
                sincr(); tc = time.time()
                if disp == "xpu":
                    torch.xpu.reset_peak_memory_stats()
            if a.ckpt and a.sin_ckpt:                   # recálculo selectivo: las últimas N capas sin checkpoint en cajas chicas
                n_sin = a.sin_ckpt if len(ids) <= a.sin_ckpt_T else 0
                for j, capa in enumerate(capas_dec):
                    capa.gradient_checkpointing = j < len(capas_dec) - n_sin
            l = pasada(ids, obj, peso, pos, cu, bool(a.empaque))
            l.backward()
            if a.detalle:
                sincr(); dtc = time.time() - tc
                mp = torch.xpu.max_memory_allocated() / 2**30 if disp == "xpu" else 0
                print(f"  caja {len(ids)} tok ({real} reales, {len(gr)} ej.) · {dtc:.1f} s · {real / dtc:.0f} tok/s · pico {mp:.1f} GB",
                      flush=True)
            perdida_paso += float(l.detach())
            toks_paso += real
            relleno_tot += len(ids) - real
            pasadas += 1
            if a.perfil and a.perfil_desde and pasadas == a.perfil_desde:
                sincr()
                prof = empezar_perfil()
                t_perfil = time.time()
            if prof is not None and pasadas >= a.perfil + a.perfil_desde:
                sincr()
                prof.__exit__(None, None, None)
                print(f"PERFIL: {a.perfil} pasadas perfiladas", flush=True)
                Path(a.salida).mkdir(parents=True, exist_ok=True)
                prof.export_chrome_trace(str(Path(a.salida) / "traza.json"))
                tabla = prof.key_averages(group_by_input_shape=True).table(
                    sort_by="self_xpu_time_total" if disp == "xpu" else "self_cuda_time_total", row_limit=80, max_name_column_width=60)
                (Path(a.salida) / "perfil_por_forma.txt").write_text(tabla, encoding="utf-8")
                for orden_por in ("self_xpu_time_total" if disp == "xpu" else "self_cuda_time_total", "self_cpu_time_total"):
                    tabla = prof.key_averages().table(sort_by=orden_por, row_limit=60, max_name_column_width=70)
                    (Path(a.salida) / f"perfil_{orden_por}.txt").write_text(tabla, encoding="utf-8")
                    print(tabla[:6000], flush=True)
                prof = None
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        cursor += a.acum
        paso_local += 1
        toks += toks_paso
        mem = (torch.xpu.max_memory_allocated() if disp == "xpu" else torch.cuda.max_memory_allocated() if disp == "cuda" else 0) / 2**30
        dt = time.time() - t0
        print(f"paso {p0 + paso_local}/{plan} · pérdida {perdida_paso:.4f} · {toks_paso / (time.time() - ta):.0f} tok/s (paso) · "
              f"{toks / dt:.0f} tok/s (acum.) · {len(grupos)} cajas · relleno {100 * relleno_tot / max(1, toks + relleno_tot):.1f} % · "
              f"memoria pico {mem:.1f} GB · lr {sched.get_last_lr()[0]:.2e}", flush=True)
        if a.guardar_cada and not a.solo_medir and paso_local % a.guardar_cada == 0:
            guardar(Path(a.salida) / f"paso_{p0 + paso_local:05d}")
            print("  punto de guardado", p0 + paso_local, flush=True)
        if a.minutos_max and time.time() - T_ARRANQUE > a.minutos_max * 60:
            print(f"CORTE POR TIEMPO en el paso {p0 + paso_local}", flush=True)
            break
    if a.solo_medir:
        print(f"MEDIDO: {paso_local} pasos · {toks} tokens reales · {time.time() - t0:.0f} s · {toks / (time.time() - t0):.0f} tok/s")
        return
    guardar(Path(a.salida))
    tok.save_pretrained(a.salida)
    print("adaptador guardado en", a.salida)


if __name__ == "__main__":
    main()
