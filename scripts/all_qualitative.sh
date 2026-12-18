#!/usr/bin/env bash
# Regenerate the paper's qualitative figures (two stages: eval_cd.py --dump-only writes each
# model's predictions, scripts/make_qualitative_figure.py renders them).
#
#   scripts/all_qualitative.sh dump      # stage 1: every model's predictions -> qualitative_results/
#   scripts/all_qualitative.sh figures   # stage 2: per-scene figures -> figures/
#   scripts/all_qualitative.sh           # both
#
# Stage 1 runs every config in config/qualitative/<dataset>/ through eval_cd.py --dump-only.
# Each dataset's scenediff_env/ subfolder holds the SceneDiff zero-shot dump. Run it yourself
# in the `scenediff` conda env:
#   scripts/run_experiments.sh config/qualitative/<dataset>/scenediff_env --mode eval \
#       --overrides --dump-only --no-wandb
# O-SCD runs in its own repo; port its predictions with scripts/port_oscd_predictions.py.
# Samples are picked deterministically (viz_seed: 42), so separate runs line up per scene.
set -uo pipefail
cd "$(dirname "$0")/.."

STAGE="${1:-all}"
DATASETS=(scenediff argos_cd_real vscd argos_cd_scenesmith argos_cd_hssd pscd changesim vlcmucd vscd_oscd)

dump() {
    for ds in "${DATASETS[@]}"; do
        scripts/run_experiments.sh "config/qualitative/$ds" --mode eval --overrides --dump-only --no-wandb
    done
}

fig() {  # fig <dataset dump folder> <out subdir> <extra args...>
    local ds="$1" out="$2"; shift 2
    python scripts/make_qualitative_figure.py \
        --dump-root qualitative_results --dataset "$ds" \
        --out-dir "figures/$out" --all-scenes "$@"
}

figures() {
    # ---- Main paper (Fig. main) ----
    fig scenediff main/scenediff --frames uniform:3 \
        --models terdnet:TERDNet vscdnet:VSCDNet scenediff:SceneDiff 'ours_foundation:Ours (Foundation)'

    # ---- Appendix: per-dataset comparisons ----
    fig scenediff scenediff --frames uniform:4 \
        --models c3po:C-3PO rscd:RobustSCD terdnet:TERDNet vscdnet:VSCDNet \
                 scenediff:SceneDiff 'ours_foundation:Ours (Foundation)'
    fig argos_cd_real argos_cd_real --frames uniform:4 --width 512 --height 512 \
        --models terdnet:TERDNet vscdnet:VSCDNet scenediff:SceneDiff 'ours_foundation:Ours (Foundation)'
    fig vscd vscd --frames uniform:4 --width 512 --height 512 \
        --models c3po:C-3PO terdnet:TERDNet vscdnet:VSCDNet \
                 scenediff:SceneDiff 'ours_foundation:Ours (Foundation)'
    fig argos_cd_scenesmith_house argos_cd_scenesmith_house --frames uniform:4 \
        --models c3po:C-3PO terdnet:TERDNet vscdnet:VSCDNet \
                 scenediff:SceneDiff 'ours_foundation:Ours (Foundation)'
    fig argos_cd_hssd argos_cd_hssd --frames uniform:4 \
        --models c3po:C-3PO terdnet:TERDNet vscdnet:VSCDNet \
                 scenediff:SceneDiff 'ours_foundation:Ours (Foundation)'
    fig pscd pscd --frames uniform:4 \
        --models cscdnet:CSCDNet c3po:C-3PO rscd:RobustSCD terdnet:TERDNet \
                 ours:Ours 'ours_foundation:Ours (Foundation)'
    fig changesim changesim --frames uniform:4 --width 512 --height 512 \
        --models cscdnet:CSCDNet c3po:C-3PO rscd:RobustSCD terdnet:TERDNet \
                 ours:Ours 'ours_foundation:Ours (Foundation)'
    fig vlcmucd_binary vlcmucd --frames uniform:4 \
        --models cscdnet:CSCDNet c3po:C-3PO rscd:RobustSCD terdnet:TERDNet \
                 ours:Ours 'ours_foundation:Ours (Foundation)'

    # ---- Appendix: O-SCD comparison on its 12-scene classic-VSCD subset ----
    fig vscd_oscd vscd_oscd --frames uniform:8 --stack-sessions --width 512 --height 512 \
        --models vscdnet:VSCDNet oscd:O-SCD ours_vscd:Ours
}

case "$STAGE" in
    dump) dump ;;
    figures) figures ;;
    all) dump; figures ;;
    *) echo "usage: $0 [dump|figures|all]" >&2; exit 2 ;;
esac
