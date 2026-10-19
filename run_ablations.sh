#!/usr/bin/env bash
# =============================================================================
#  run_ablations.sh — confidence-threshold sweep and detector comparison
#
#  Usage:
#      ./run_ablations.sh                       # 500 images, both VLMs
#      SAMPLES=100 ./run_ablations.sh           # quicker run
#      COCO_DIR=/data/coco2017 OUTPUT_DIR=outputs ./run_ablations.sh
#
#  Each configuration runs in its own Python process, so GPU memory is released
#  between runs (fits on a single 12 GB GPU with 4-bit VLMs). ablation.py writes
#  fixed file names, so each result is renamed with the model suffix afterwards.
# =============================================================================

set -euo pipefail

COCO_DIR="${COCO_DIR:-coco2017}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs}"
SAMPLES="${SAMPLES:-500}"
PYTHON="${PYTHON:-python}"

mkdir -p "${OUTPUT_DIR}/logs"
TS=$(date '+%Y%m%d_%H%M%S')

run_ablation() {
    local mode="$1"       # threshold | detector_compare
    local model="$2"      # llava | instructblip
    local extra="$3"      # extra arguments, e.g. "--detector yolo" or "--conf 0.20"
    local log="${OUTPUT_DIR}/logs/ablation_${mode}_${model}_${TS}.log"

    local src_json="${OUTPUT_DIR}/ablation_${mode}.json"
    local src_png="${OUTPUT_DIR}/ablation_${mode}.png"
    local dst_json="${OUTPUT_DIR}/ablation_${mode}_${model}.json"
    local dst_png="${OUTPUT_DIR}/ablation_${mode}_${model}.png"

    echo ""
    echo ">> ablation: mode=${mode} model=${model} samples=${SAMPLES} (log: ${log})"
    rm -f "${src_json}" "${src_png}"

    # shellcheck disable=SC2086
    ${PYTHON} ablation.py --mode "${mode}" --model "${model}" --samples "${SAMPLES}" \
        --coco-dir "${COCO_DIR}" --output-dir "${OUTPUT_DIR}" ${extra} 2>&1 | tee "${log}"

    [[ -f "${src_json}" ]] && mv "${src_json}" "${dst_json}" && echo "   -> ${dst_json}"
    [[ -f "${src_png}"  ]] && mv "${src_png}"  "${dst_png}"  && echo "   -> ${dst_png}"
}

START=$(date +%s)
run_ablation threshold        llava        "--detector yolo"
run_ablation detector_compare llava        "--conf 0.20"
run_ablation threshold        instructblip "--detector yolo"
run_ablation detector_compare instructblip "--conf 0.20"
ELAPSED=$(( $(date +%s) - START ))
printf "\nAll ablations finished in %dh %dm %ds\n" $((ELAPSED/3600)) $(((ELAPSED%3600)/60)) $((ELAPSED%60))
