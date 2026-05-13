#!/usr/bin/env bash
# Reinstall PyTorch Geometric to match pocketgen.yaml (pip section):
#   torch-geometric==2.3.1
#   pyg-lib==0.2.0+pt113cu117  (+ torch-scatter / sparse / cluster / spline-conv same suffix)
# plus pytorch=1.13.x from the same file.
#
# Wheel index is chosen from *your current* torch build:
#   torch.version.cuda is None  -> +pt113cpu  (torch-1.13.0+cpu.html)
#   else                          -> +pt113cu117 (torch-1.13.0+cu117.html), as in pocketgen.yaml
#
# STRICT_POCKETGEN_CUDA=1  -> require CUDA PyTorch (fail if CPU); use when you only want the yaml cu117 stack.
#
# Note: conda-installed PyTorch can be ABI-incompatible with PyG manylinux wheels. If the final import
# check fails with undefined symbols, align PyTorch with the official wheels, e.g.:
#   pip install --force-reinstall 'torch==1.13.1+cu117' -f https://download.pytorch.org/whl/torch_stable.html
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-python}"
if ! command -v "$PYTHON" &>/dev/null; then
  echo "Python not found: $PYTHON" >&2
  exit 1
fi

if [[ "${STRICT_POCKETGEN_CUDA:-0}" == "1" ]]; then
  "$PYTHON" - <<'PY' || exit 1
import torch
if torch.version.cuda is None:
    raise SystemExit(
        "STRICT_POCKETGEN_CUDA=1 but this PyTorch is CPU-only. "
        "Install conda pytorch-cuda=11.7 (see pocketgen.yaml) or pip torch==1.13.1+cu117, then re-run."
    )
print("STRICT_POCKETGEN_CUDA: torch.version.cuda =", torch.version.cuda)
PY
fi

readarray -t _cfg < <("$PYTHON" <<'PY'
import torch

ver = torch.__version__.split("+")[0]
parts = ver.split(".")[:2]
if len(parts) < 2:
    raise SystemExit(f"Unexpected torch.__version__: {torch.__version__}")
major, minor = int(parts[0]), int(parts[1])
if major != 1 or minor != 13:
    raise SystemExit(
        f"This script targets PyTorch 1.13.x (pocketgen.yaml). Got {torch.__version__}."
    )
cuda = torch.version.cuda
if cuda is None:
    print("+pt113cpu")
    print("https://data.pyg.org/whl/torch-1.13.0+cpu.html")
else:
    print("+pt113cu117")
    print("https://data.pyg.org/whl/torch-1.13.0+cu117.html")
PY
)
SUF="${_cfg[0]}"
FIND_URL="${_cfg[1]}"

echo "Using PyG wheel suffix ${SUF}"
echo "PyG wheel index: ${FIND_URL}"
echo ""

"$PYTHON" -m pip uninstall -y \
  torch-geometric torch-scatter torch-sparse torch-cluster torch-spline-conv pyg-lib \
  2>/dev/null || true

"$PYTHON" -m pip install --no-cache-dir \
  "pyg-lib==0.2.0${SUF}" \
  "torch-scatter==2.1.1${SUF}" \
  "torch-sparse==0.6.17${SUF}" \
  "torch-cluster==1.6.1${SUF}" \
  "torch-spline-conv==1.2.2${SUF}" \
  -f "$FIND_URL"

"$PYTHON" -m pip install --no-cache-dir "torch-geometric==2.3.1"

if ! "$PYTHON" - <<'PY'
import torch
from torch_geometric.transforms import Compose
print("torch", torch.__version__, "cuda", torch.version.cuda)
print("torch_geometric + Compose import OK")
PY
then
  cat <<'EOF' >&2

Import check failed. Common causes:
  1) Conda PyTorch vs PyG pip wheels C++ ABI mismatch — reinstall PyTorch from the official wheel index
     to match your CUDA/CPU choice, then run this script again, e.g.:
       pip install --force-reinstall 'torch==1.13.1+cu117' -f https://download.pytorch.org/whl/torch_stable.html
       pip install --force-reinstall 'torch==1.13.1+cpu'  -f https://download.pytorch.org/whl/torch_stable.html
  2) Missing libcudart — conda install pytorch-cuda=11.7 (see pocketgen.yaml) or ensure conda_ld_path / LD_LIBRARY_PATH.

EOF
  exit 1
fi
