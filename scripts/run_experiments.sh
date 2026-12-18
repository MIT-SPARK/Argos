#!/usr/bin/env bash
# Run YAML configs one at a time: every *.yaml in a folder (sorted), or a single
# config file, each through `python -m vggt_omega_training.train_cd` or
# `python -m vggt_omega_training.eval_cd` (see --mode below).
#
# Usage
# -----
#   # Run every *.yaml in a folder via train_cd (here: Tab. paired_cd training runs):
#   bash scripts/run_experiments.sh config/paired_cd/train
#
#   # Run eval_cd instead of train_cd (e.g. over configs that set model.pretrained_checkpoint):
#   bash scripts/run_experiments.sh --mode eval config/paired_cd/eval
#
#   # Run a single config:
#   bash scripts/run_experiments.sh --mode eval config/argos_foundation_eval.yaml
#
#   # Forward extra scalar CLI overrides to every run (after `--overrides`):
#   bash scripts/run_experiments.sh config/video_cd/train --overrides --epochs 1 --no-wandb
#
#   # Print the commands without running them:
#   DRY_RUN=1 bash scripts/run_experiments.sh config/video_cd/train
#
#   # Multi-GPU (single node): each config is launched via `torchrun
#   # --nproc_per_node=<N>`, same YAML, no code changes. By default N is
#   # auto-detected (CUDA_VISIBLE_DEVICES, else nvidia-smi -L, else 1):
#   bash scripts/run_experiments.sh config/ablation_architecture/train
#
#   # Force single-GPU (today's plain `python -m ...` launch path):
#   bash scripts/run_experiments.sh config/ablation_architecture/train --gpus 1
#
#   # NUM_GPUS env var works too:
#   NUM_GPUS=2 bash scripts/run_experiments.sh --mode eval config/real_world/eval
#
# CONFIG_DIR, MODE, and NUM_GPUS can also be set via env var instead of
# --mode/--gpus/positional arg.
#
# To exclude a config from folder runs without deleting/moving it, make its
# first line `# SKIP_RUN` (whitespace is flexible):
#
#   # SKIP_RUN
#   # Tab. scd: cscdnet_pscd.
#   batch_size: 16
#   ...
#
# Skipped configs are reported separately in the summary. A config passed
# directly as a file is always run.

set -uo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

CONFIG_DIR="${CONFIG_DIR:-}"
DRY_RUN="${DRY_RUN:-0}"
MODE="${MODE:-train}"
NUM_GPUS="${NUM_GPUS:-}"

# Parse --mode {train,eval} / --gpus N anywhere before the positional/`--overrides` args.
ARGS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --mode)
            MODE="$2"
            shift 2
            ;;
        --mode=*)
            MODE="${1#--mode=}"
            shift
            ;;
        --gpus)
            NUM_GPUS="$2"
            shift 2
            ;;
        --gpus=*)
            NUM_GPUS="${1#--gpus=}"
            shift
            ;;
        *)
            ARGS+=("$1")
            shift
            ;;
    esac
done
set -- "${ARGS[@]}"

if [[ "$MODE" != "train" && "$MODE" != "eval" ]]; then
    echo "[run_experiments] ERROR: --mode must be 'train' or 'eval' (got: $MODE)" >&2
    exit 1
fi

# Resolve GPU count when not explicitly given: prefer CUDA_VISIBLE_DEVICES
# (respects whatever subset the caller already restricted us to), else count
# every GPU nvidia-smi reports, else fall back to single-GPU.
if [[ -z "$NUM_GPUS" ]]; then
    if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
        NUM_GPUS=$(awk -F',' '{print NF}' <<< "$CUDA_VISIBLE_DEVICES")
    elif command -v nvidia-smi &>/dev/null; then
        NUM_GPUS=$(nvidia-smi -L | wc -l)
    else
        NUM_GPUS=1
    fi
fi

if ! [[ "$NUM_GPUS" =~ ^[0-9]+$ ]] || [[ "$NUM_GPUS" -lt 1 ]]; then
    echo "[run_experiments] ERROR: --gpus/NUM_GPUS must be a positive integer (got: $NUM_GPUS)" >&2
    exit 1
fi

case "$MODE" in
    train) MODULE="vggt_omega_training.train_cd" ;;
    eval)  MODULE="vggt_omega_training.eval_cd" ;;
esac

# First positional arg (if not "--overrides") is the config folder or file.
if [[ $# -gt 0 && "$1" != "--overrides" ]]; then
    CONFIG_DIR="$1"
    shift
fi

# Everything after a literal "--overrides" is forwarded to every invocation,
# overriding the corresponding scalar fields in the YAML config.
EXTRA=()
if [[ $# -gt 0 && "$1" == "--overrides" ]]; then
    shift
    EXTRA=("$@")
fi

SINGLE_FILE=0
if [[ -f "$CONFIG_DIR" ]]; then
    CONFIGS=("$CONFIG_DIR")
    SINGLE_FILE=1
elif [[ -d "$CONFIG_DIR" ]]; then
    mapfile -t CONFIGS < <(find "$CONFIG_DIR" -maxdepth 1 -name '*.yaml' | sort)
else
    echo "[run_experiments] ERROR: config folder or file not found: $CONFIG_DIR" >&2
    exit 1
fi
if [[ ${#CONFIGS[@]} -eq 0 ]]; then
    echo "[run_experiments] ERROR: no *.yaml configs found in $CONFIG_DIR" >&2
    exit 1
fi

echo "[run_experiments] mode: $MODE ($MODULE)"
if [[ "$NUM_GPUS" -gt 1 ]]; then
    echo "[run_experiments] gpus: $NUM_GPUS (torchrun)"
else
    echo "[run_experiments] gpus: 1 (python)"
fi
echo "[run_experiments] found ${#CONFIGS[@]} config(s) in $CONFIG_DIR"

declare -a RESULTS=()
FAILED=0
for cfg in "${CONFIGS[@]}"; do
    if [[ "$SINGLE_FILE" == 0 ]] && head -n 1 "$cfg" | grep -qiE '^[[:space:]]*#[[:space:]]*SKIP_RUN\b'; then
        echo ""
        echo "[run_experiments] ---- $cfg ----"
        echo "[run_experiments] SKIP (SKIP_RUN flag): $cfg"
        RESULTS+=("$cfg SKIPPED")
        continue
    fi

    if [[ "$NUM_GPUS" -gt 1 ]]; then
        cmd=(torchrun --standalone --nproc_per_node="$NUM_GPUS" -m "$MODULE" --config "$cfg" "${EXTRA[@]}")
    else
        cmd=(python -m "$MODULE" --config "$cfg" "${EXTRA[@]}")
    fi
    echo ""
    echo "[run_experiments] ---- $cfg ----"
    echo "[run_experiments] command: ${cmd[*]}"

    if [[ "$DRY_RUN" == "1" ]]; then
        RESULTS+=("$cfg DRY_RUN")
        continue
    fi

    if "${cmd[@]}"; then
        RESULTS+=("$cfg OK")
    else
        RESULTS+=("$cfg FAILED")
        FAILED=1
        echo "[run_experiments] FAILED: $cfg (continuing with remaining configs)" >&2
    fi
done

echo ""
echo "[run_experiments] Summary:"
for r in "${RESULTS[@]}"; do
    echo "  $r"
done

exit $FAILED
