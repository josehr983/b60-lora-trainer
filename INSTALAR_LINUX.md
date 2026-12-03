# Instalación en Linux (Ubuntu 26.04, Arc Pro B60)

```bash
# 1) driver de cómputo de Intel NUEVO (el de los repos, 26.05 + IGC 2.28, calcula mal softmax fp32)
sudo add-apt-repository -y ppa:kobuk-team/intel-graphics && sudo apt update
sudo apt install -y libze-intel-gpu1 intel-opencl-icd libigc2 intel-ocloc libze1 libze-dev build-essential clinfo
sudo usermod -aG render,video $USER          # y volver a entrar
clinfo | grep "Driver Version"               # ≥ 26.27 (medido con 26.40.40196.15)

# 2) entorno Python
curl -LsSf https://astral.sh/uv/install.sh | sh
uv venv --python 3.12 venv
uv pip install --python venv/bin/python torch --index-url https://download.pytorch.org/whl/xpu
uv pip install --python venv/bin/python "transformers==5.24.1" "peft==0.22.0" accelerate safetensors "flash-linear-attention==0.6.0" numpy

# 3) prueba de aceptación ANTES de entrenar (tiene que decir «TODO BIEN»)
ONEAPI_DEVICE_SELECTOR=level_zero:0 venv/bin/python banco_fp64.py
```

Variables útiles: `ONEAPI_DEVICE_SELECTOR=level_zero:0` (solo la B60 si hay otra GPU), `TRITON_CACHE_DIR=…` y
`TRITON_CACHE_AUTOTUNING=1` (el autoajuste de los kernels de fla se guarda en disco: la primera corrida compila ~30 min).

Si el monitor está conectado a la B60, un reset de un motor de la GPU puede tirar la sesión gráfica; en una máquina dedicada
conviene `sudo systemctl set-default multi-user.target`.
