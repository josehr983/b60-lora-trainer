# b60-lora-trainer — entrenamiento LoRA rápido en Intel Arc Pro B60 (Battlemage, XPU)

**English summary.** LoRA (bf16, r=32, all-linear, PEFT) training of **Qwen3.5-4B** (hybrid Gated DeltaNet + full attention) on a
single **Intel Arc Pro B60 (24 GB)**, from ~270 tok/s to **1,102 tok/s** on a fixed, token-stratified sample of a real dataset
(sequences up to 24K tokens). Every speed-up is A/B-measured and checked against a CPU **fp64** reference (outputs and
gradients). Key findings: Linux + a fixed compute-runtime (≥ 26.27; 26.05 computes fp32 `softmax` wrong), FLA kernels re-tuned
for Xe2 (more warps), PEFT's fp32 LoRA branch replaced by a fused bf16/XMX path with fp32-grade gradients, fused norms.

---

## Resultado

Muestra fija de 72 ejemplos / 135.966 tokens, estratificada por tokens como el dataset (63 % en ejemplos ≤ 4K, 36 % en 8K–24K),
empaquetada en cajas de 16K, caché de Triton caliente. tok/s = tokens reales (sin relleno) / segundo de pared, paso completo
(adelante + atrás + optimizador).

| etapa | tok/s (muestra) | cajas de ejemplos cortos | cajas largas (16K–22K) |
|---|---|---|---|
| Windows, entrenador original (PyTorch puro para GDN) | ~270 (piloto) | — | — |
| Windows + fla 0.6.0 tal cual | ~200 | 204 | 100–265 |
| Linux (torch 2.15) + driver 26.40 + GQA nativa | 741 | 925–954 | 468–758 |
| + LoRA fusionada | 850 | 1.056–1.101 | 567–841 |
| + normas fusionadas (fla) | 970 | 1.229–1.318 | 616–952 |
| + 4 capas sin checkpoint en cajas ≤ 16K | 984 | 1.253–1.346 | 613–979 |
| **+ LoRA fusionada «exacta2» (bf16 alto+bajo, `mm(out_dtype=fp32)`)** | **1.102** | **1.479–1.577** | **665–1.080** |

**Entrenamiento real (3-dic-2026):** época completa de un dataset de 8.621 ejemplos (15,97 M tokens, hasta 28K tokens por
ejemplo), retomando un adaptador ya entrenado: **539 pasos en 4 h 02 min a 1.103 tok/s de promedio**, memoria pico 18,6 GB, sin
errores. Pérdida en un dev apartado (296 ejemplos): 0,3883 → **0,3694 (−4,9 %)**. El adaptador fusionado y convertido a GGUF Q8_0
(llama.cpp `convert_hf_to_gguf.py`) sirve correctamente; el proceso de fusión reproduce bit a bit los tensores de un GGUF de
referencia.

Memoria pico 18,1 GB. Núcleo Gated DeltaNet (fla, caja de 8K, adelante+atrás): Windows 1.117 ms → con autoajuste ampliado
401 ms → **Linux 33,6 ms**.

## Verificación (contra CPU fp64; ninguna operación «vale» por terminar sin error)

| componente | salida | gradientes | nota |
|---|---|---|---|
| núcleo GDN fla (configs ampliadas) vs referencia fp32 | coseno 0,99999 | dq/dk/dv/dg/dβ coseno ≥ 0,99998, error 3,8–5,4e-3 | |
| conv causal fla (cu_seqlens) | 1,7e-3 | dx 1,8e-3 | la de PyTorch: 2,6e-3 / 2,4e-3 |
| SDPA causal con GQA nativa (2K–16K, largos raros) | 2,1e-3 | dq/dk/dv ≤ 3,3e-3 | |
| LoRA «exacta2» vs PEFT | 1,7e-3 (PEFT 2,3e-3) | dx 2,4e-3 (=), dA/dB 3,5e-6 (PEFT 7e-7) | la variante «mixta» daba dA/dB 2,4e-3: descartada |
| RMSNorm fusionada (1+w) | 1,7e-3 (=) | dx 1,7e-3 (=) | |
| norma con compuerta fusionada | 1,7e-3 (orig. 2,9e-3) | dx/dz 1,7e-3 | |
| softmax fp32, CE 248.320 clases, gathers | `banco_fp64.py` → TODO BIEN con el driver 26.40 | | 24 fallas con el driver 26.05 |

**De punta a punta:** desde el mismo adaptador y con el mismo orden de datos, la pérdida por paso del camino original y del rápido
coincide (paso 1: 0,1008 / 0,1007; paso 2, tras una actualización: 0,0865 / 0,0869; el camino original en fp32 sin empaquetar se
queda sin memoria en los ejemplos largos). Retomar un punto de guardado reproduce la curva (primer paso idéntico; deriva ≤ 0,0006
por el no determinismo de la GPU). El empaquetado conserva exactamente los tokens supervisados de `codificar()` en todo el dataset.
Nota: en un solo ejemplo corto, cualquier cambio de redondeo bf16 (incluso uno de 1e-6 en un módulo) mueve el gradiente total a
coseno 0,977–0,994; por eso la equivalencia se juzga por componentes contra fp64 y por la curva, no por un gradiente suelto.

## Hallazgos (lo que costó encontrar)

1. **Driver.** En Ubuntu 26.04 el compute-runtime de los repos (26.05.37020, IGC 2.28.4) calcula mal `softmax` fp32 en bandas de la
   última dimensión (atrás desde 257; adelante 513–768 y 1025–1280; errores hasta 1e21, `inf`, `nan`) —
   intel/torch-xpu-ops#4772. Con 26.40.40196.15 (PPA `kobuk-team/intel-graphics`) pasa todo.
2. **Windows vs Linux.** El mismo código y los mismos kernels Triton: núcleo GDN 401 ms en Windows, 33,6 ms en Linux. En Windows,
   si la reserva pasa la VRAM, WDDM pagina la memoria de la GPU por PCIe y todo queda 20–50× más lento con GPU y CPU «ociosas».
3. **fla 0.6.0 en Xe2.** Sus configuraciones de autoajuste son de NVIDIA (2–4 warps en los kernels del backward); en la B60 ganan
   32 warps (`ampliar_configs()`). Algunas configuraciones no compilan (scratch > 262.144 B) y Triton no las descarta en XPU
   (`parchar_autotune()`). La atención varlen de fla (`parallel_attn`) da MAL en XPU: no usar.
4. **PEFT en XPU.** Los pesos del adaptador quedan en fp32 y la rama LoRA se calcula en fp32 (sin XMX), escribiendo la salida
   [N, O] en fp32 para sumarla. `lora_fusionada.py` («exacta2»): `[x | escala·u]·[W | B]ᵀ` en una GEMM bf16; A, B, u, du partidos
   en alto+bajo bf16 con `torch.mm(..., out_dtype=torch.float32)` (5,4× más rápido que convertir a fp32): −35 % por capa.
5. **SDPA de XPU.** En torch 2.12/Windows arma la matriz T×T (16K y 24K no entran); en torch 2.15/Linux es eficiente y correcta,
   con GQA nativa (`enable_gqa=True`). Triton 3.9 quitó `tl.make_block_ptr`: usar descriptores de tensor.
7. **Estabilidad del hardware.** La B60 se «durmió» (runtime PM, D3cold) y no despertó: desapareció del sistema y el índice
   `level_zero:0` pasó a ser otra GPU. Solución: `power/control=on` permanente con una regla udev
   (`ATTR{vendor}=="0x8086", ATTR{device}=="0xe211", ATTR{power/control}="on"`) y elegir la GPU por nombre. Un reinicio PCI
   (`remove` + `rescan`) de la GPU caída COLGÓ la máquina: no hacerlo. Dos procesos en la misma GPU → `DEVICE_LOST` de ambos.
6. **Host de 14 GB.** Cargar el dataset como listas de Python dejó sin RAM al escritorio (el OOM mató gnome-shell y el montaje
   NTFS): los tokens van en `int32` de numpy. Un `index_select` de miles de posiciones a la vez disparó una aserción de índice y
   `DEVICE_LOST`: se junta por tramos.

## Uso

```bash
python entrenar_b60.py --modelo Qwen3.5-4B --datos train.jsonl --versiones versiones --nombre corrida \
  --max-len 24576 --acum 16 --gqa-nativa 1 --lora-fusionada exacta2 --normas-fusionadas 1 --sin-ckpt 4 --guardar-cada 40
# retomar un adaptador ya entrenado (p. ej. el paso 295 de un plan de 537):
python entrenar_b60.py ... --desde adaptador/ --paso-inicial 295 --plan-pasos 537 --recalentar 5
# retomar EXACTO un punto de este entrenador (optimizador, programador, RNG, orden, hashes verificados):
python entrenar_b60.py ... --reanudar versiones/v001_corrida/paso_00040
```

- **Nunca sobrescribe**: con `--versiones` cada corrida crea `vNNN_<nombre>` con `MANIFIESTO.json` (argumentos, md5 del dataset,
  del base y del adaptador de partida, versiones, mezcla).
- **Repaso**: `--repaso repaso.jsonl --repaso-frac 0.3` mezcla, por tokens SUPERVISADOS y estratificado por competencia
  (`meta.competencia` o `meta.tarea`), lo ya aprendido con el lote nuevo.
- Pérdida solo en los turnos del asistente; `"_no_aprender": true` en un turno lo deja como contexto. `codificar()` ignora la
  marca **en silencio** si el número de turnos del asistente no coincide con los tramos del texto: el entrenador se niega a
  arrancar si pasa en un ejemplo extra (`codificar_chequeo.py`).
- **Lote extra**: `--extra aprobados.jsonl --extra-factor 2` agrega ejemplos validados (duplicados en posiciones distintas del
  barajado); el MANIFIESTO guarda ids, factor y md5. `verificar_extra.py` lo revisa antes (md5, `_no_aprender`, largo, tokens
  supervisados por competencia).
- **Retomar sin conocer el orden previo**: si el entrenador anterior barajó sin semilla, el orden no se puede reconstruir; se hace
  una época nueva completa con el coseno continuando desde el lr del plan (`--lr`, `--warmup-ratio 0`, `--recalentar`).
- `evaluar_dev.py`: pérdida en dev por grupo (`meta.fuente`/`comp`/`tarea`) de varios adaptadores.

## Pruebas

| archivo | qué verifica |
|---|---|
| `banco_fp64.py` | prueba de aceptación de la pila (driver + torch XPU) contra CPU fp64 |
| `probar_lora.py exacta2` | LoRA fusionada vs PEFT vs fp64, y tiempo |
| `probar_normas.py` | normas fusionadas vs originales vs fp64, y tiempo |
| `perfil_gdn.py` | núcleo GDN de fla: perfil por kernel y equivalencia con la referencia PyTorch |
| `probar_conv.py`, `verificar_atencion.py` | conv causal y atención contra fp64 |
| `bancos.py`, `perfil_capa.py` | perfil por componente y por operación |
| `equivalencia.py` | entrenador rápido vs camino original (`--ablacion` por componente) |

## Aplicabilidad

- **Cualquier modelo con LoRA de PEFT en Arc Battlemage (Xe2) en Linux:** driver, `banco_fp64.py`, LoRA fusionada, persistencia
  del autoajuste de Triton, empaquetado, tope de memoria.
- **Modelos híbridos con Gated DeltaNet vía fla (familia Qwen3.5 / Qwen3-Next):** autoajuste ampliado, normas, GQA nativa.
- **No probado:** Arc Alchemist (Xe-HPG), otros modelos. Los números son de una B60 con Qwen3.5-4B.

## Entorno medido

Ubuntu 26.04, kernel 7.0, Intel compute-runtime 26.40.40196.15, IGC 2.42.14, Level Zero 1.34.0; Python 3.12 (uv),
torch 2.15.0+xpu, triton (XPU) 3.9.0, flash-linear-attention 0.6.0, transformers 5.24.1, peft 0.22.0. Ver `INSTALAR_LINUX.md`.

Licencia MIT.
