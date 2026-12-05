#!/usr/bin/env bash
set -euo pipefail

ROOT="${1:-/content}"
REPO="${HUNYUAN_REPO:-$ROOT/Hunyuan3D-2GP}"
SKIP_TEXTURE="${HUNYUAN_SKIP_TEXTURE:-0}"

echo "== Hunyuan3D-2GP setup =="
echo "repo: $REPO"

if [ ! -d "$REPO/.git" ]; then
  git clone --depth 1 https://github.com/deepbeepmeep/Hunyuan3D-2GP.git "$REPO"
fi

cd "$REPO"
python -m pip install -q -U pip
python -m pip install -q -r requirements.txt
python -m pip install -q gradio_client

ARCH="$(python - <<'PY'
import torch
if torch.cuda.is_available():
    major, minor = torch.cuda.get_device_capability()
    print(f"{major}.{minor}")
else:
    print("7.5")
PY
)"
export TORCH_CUDA_ARCH_LIST="$ARCH"
echo "TORCH_CUDA_ARCH_LIST=$TORCH_CUDA_ARCH_LIST"

if [ "$SKIP_TEXTURE" != "1" ]; then
  echo "== compiling custom rasterizer =="
  (
    cd hy3dgen/texgen/custom_rasterizer
    python setup.py install
  )
  echo "== compiling differentiable renderer =="
  (
    cd hy3dgen/texgen/differentiable_renderer
    python setup.py install
  )
else
  echo "texture extensions skipped"
fi

echo "== setup done =="
