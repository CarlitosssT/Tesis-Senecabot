#!/bin/bash
# Entorno de Colab con las mismas versiones que el portátil (Python 3.12 aparte; Colab trae 3.13). Lo usan los cuadernos.
set -e
cd "$(dirname "$0")/.."
apt-get -qq install -y libegl1 libgles2 libgl1 > /dev/null
mkdir -p /usr/share/glvnd/egl_vendor.d
[ -f /usr/share/glvnd/egl_vendor.d/10_nvidia.json ] || echo '{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}' > /usr/share/glvnd/egl_vendor.d/10_nvidia.json
pip install -q uv
[ -x /content/venv/bin/python ] || uv venv -q --python 3.12 /content/venv
uv pip install -q --python /content/venv/bin/python -r requirements.txt
uv pip install -q --python /content/venv/bin/python --no-deps -e loco-mujoco-seneca -e seneca_loco
/content/venv/bin/python -c "import jax, warp, mujoco; print('JAX', jax.__version__, jax.devices(), '| Warp', warp.__version__, '| MuJoCo', mujoco.__version__)"
