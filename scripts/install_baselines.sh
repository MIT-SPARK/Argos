#!/usr/bin/env bash
# Install the trainable baselines (VSCDNet, C-3PO family incl. CSCDNet, RobustSCD)
# into the current Python environment, on top of `pip install -e ".[baselines]"`.
#
# Usage: scripts/install_baselines.sh [--no-cuda-ext] [--with-backbones] [--with-salad]
#   --no-cuda-ext     skip building correlation_cuda (only CSCDNet needs it; requires nvcc)
#   --with-backbones  also install Pi3 and DINOv2 for the backbone-swap ablation
#   --with-salad      also install SALAD for recomputing view-match tables
set -euo pipefail

CUDA_EXT=1 BACKBONES=0 SALAD=0
for arg in "$@"; do
  case "$arg" in
    --no-cuda-ext) CUDA_EXT=0 ;;
    --with-backbones) BACKBONES=1 ;;
    --with-salad) SALAD=1 ;;
    -h|--help) sed -n '2,8p' "$0"; exit 0 ;;
    *) echo "unknown option: $arg" >&2; exit 2 ;;
  esac
done

cd "$(dirname "$0")/.."
# Pin the environment's torch/torchvision for every pip call below, so no dependency
# resolution can replace them (e.g. with a build for a newer CUDA than the driver supports).
CONSTRAINTS="$(mktemp)"
trap 'rm -f "$CONSTRAINTS"' EXIT
python - > "$CONSTRAINTS" <<'PY'
import torch, torchvision
print(f"torch=={torch.__version__}\ntorchvision=={torchvision.__version__}")
PY
PIP="python -m pip"
PIPI="$PIP install -c $CONSTRAINTS"

submodules=(cd_baselines/VSCD cd_baselines/C-3PO cd_baselines/RSCD third_party/segment-anything)
(( BACKBONES )) && submodules+=(third_party/Pi3 third_party/dinov2)
(( SALAD )) && submodules+=(third_party/salad)
git submodule update --init "${submodules[@]}"
git -C cd_baselines/RSCD submodule update --init thirdparties/py_utils  # RSCD's own submodule

$PIPI -e ".[baselines]"
# --no-deps: keep the environment's torch; their pip dependencies come from [baselines].
$PIPI --no-deps \
  -e third_party/segment-anything \
  -e cd_baselines/VSCD \
  -e cd_baselines/C-3PO \
  -e cd_baselines/RSCD \
  -e cd_baselines/RSCD/thirdparties/py_utils

if (( CUDA_EXT )); then
  $PIPI --no-deps --no-build-isolation -e cd_baselines/C-3PO/c3po/model/correlation_package \
    || echo "WARNING: correlation_cuda failed to build; CSCDNet will be unavailable (others are fine)." >&2
fi

if (( BACKBONES )); then
  $PIPI --no-deps -e third_party/Pi3 -e third_party/dinov2
fi

if (( SALAD )); then
  $PIPI pytorch-lightning pytorch-metric-learning prettytable faiss-cpu
  $PIPI --no-deps -e third_party/salad
fi

# SAM ViT-B weights: VSCDNet and the SAM ablation build their encoder from them.
SAM_CKPT=third_party/segment-anything/checkpoints/sam_vit_b_01ec64.pth
if [[ ! -f "$SAM_CKPT" ]]; then
  mkdir -p "$(dirname "$SAM_CKPT")"
  curl -L --fail -o "$SAM_CKPT" https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth
fi

echo "Baselines installed."
