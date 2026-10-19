#!/usr/bin/env bash
# =============================================================================
#  run_all.sh — reproduce every number in the README
#
#  Usage:
#      ./run_all.sh                     # captioning + correction (GPU) and all evaluation
#      SKIP_PIPELINE=1 ./run_all.sh     # re-evaluate the included outputs/results_*.json (CPU only)
#      RUN_ABLATIONS=1 ./run_all.sh     # also run the threshold / detector ablations (slow, GPU)
#
#  Optional overrides:
#      COCO_DIR=coco2017  OUTPUT_DIR=outputs  SAMPLES=500  SEED=42  PYTHON=python  STRICT=1
#
#  README numbers: SAMPLES=500, SEED=42 (same 500 val2017 images for both VLMs).
# =============================================================================

set -euo pipefail

COCO_DIR="${COCO_DIR:-coco2017}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs}"
SAMPLES="${SAMPLES:-500}"
SEED="${SEED:-42}"
PYTHON="${PYTHON:-python}"
SKIP_PIPELINE="${SKIP_PIPELINE:-0}"
RUN_ABLATIONS="${RUN_ABLATIONS:-0}"
STRICT="${STRICT:-0}"           # 1 = stop at the first failing step

LOG_DIR="${OUTPUT_DIR}/logs"
mkdir -p "${LOG_DIR}"
TS=$(date '+%Y%m%d_%H%M%S')
MASTER_LOG="${LOG_DIR}/run_all_${TS}.log"

log()  { echo "[$(date '+%H:%M:%S')] $*" | tee -a "${MASTER_LOG}"; }
warn() { echo "[WARN] $*" | tee -a "${MASTER_LOG}"; }

run_step() {
    local name="$1"; shift
    local step_log="${LOG_DIR}/${name}_${TS}.log"
    log ">> ${name}: $*"
    if "$@" 2>&1 | tee -a "${step_log}" >> "${MASTER_LOG}"; then
        log "   done: ${name}"
    else
        warn "   FAILED: ${name} (see ${step_log})"
        if [[ "${STRICT}" == "1" ]]; then exit 1; fi
    fi
}

section() { echo ""; log "==== $* ===="; }

log "COCO_DIR=${COCO_DIR} OUTPUT_DIR=${OUTPUT_DIR} SAMPLES=${SAMPLES} SEED=${SEED}"
log "SKIP_PIPELINE=${SKIP_PIPELINE} RUN_ABLATIONS=${RUN_ABLATIONS}"

if [[ ! -f "${COCO_DIR}/annotations/instances_val2017.json" ]]; then
    warn "${COCO_DIR}/annotations/instances_val2017.json not found — CHAIR needs it."
fi
if [[ "${SKIP_PIPELINE}" != "1" && ! -d "${COCO_DIR}/val2017" ]]; then
    warn "${COCO_DIR}/val2017 not found — the captioning step needs the images."
fi

MODELS=(llava instructblip)

# -- 1. Caption + verify + correct (GPU) ------------------------------------------
if [[ "${SKIP_PIPELINE}" != "1" ]]; then
    section "1. DGCV pipeline (${SAMPLES} images)"
    for m in "${MODELS[@]}"; do
        run_step "1_pipeline_${m}" \
            ${PYTHON} pipeline.py --model "${m}" --detector yolo \
                --samples "${SAMPLES}" --seed "${SEED}" \
                --coco-dir "${COCO_DIR}" --output-dir "${OUTPUT_DIR}" \
                --results-name "results_${m}_yolo.json" --no-figures
    done
else
    section "1. DGCV pipeline skipped — using existing ${OUTPUT_DIR}/results_*_yolo.json"
fi

# -- 2. Main results vs COCO ground truth ---------------------------------------------
section "2. Ground-truth evaluation (CHAIR, BLEU-4, METEOR, flag precision/recall)"
for m in "${MODELS[@]}"; do
    run_step "2_evaluate_${m}" \
        ${PYTHON} evaluate_with_gt.py --results "${OUTPUT_DIR}/results_${m}_yolo.json" \
            --coco-dir "${COCO_DIR}" --output-dir "${OUTPUT_DIR}" \
            --report-name "gt_report_${m}.json" --figure-name "gt_validation_${m}.png"
done

section "3. Model comparison"
run_step "3_compare_models" \
    ${PYTHON} compare_models.py \
        --results-a "${OUTPUT_DIR}/results_llava_yolo.json" \
        --results-b "${OUTPUT_DIR}/results_instructblip_yolo.json" \
        --label-a "LLaVA-1.5-7B" --label-b "InstructBLIP-7B" \
        --coco-dir "${COCO_DIR}" --output-dir "${OUTPUT_DIR}"

# -- 4. Supporting analyses ----------------------------------------------------------
section "4. Diagnostics, stability, failure and latency analyses"
for m in "${MODELS[@]}"; do
    R="${OUTPUT_DIR}/results_${m}_yolo.json"
    run_step "4_diagnostics_${m}"      ${PYTHON} pipeline_diagnostics.py      --results "${R}" --output-dir "${OUTPUT_DIR}"
    run_step "4_subsample_${m}"        ${PYTHON} analyze_seed_robustness.py   --results "${R}" --coco-dir "${COCO_DIR}" \
                                                                               --seeds 42 123 7 999 2024 314 --subsample 100 \
                                                                               --output-dir "${OUTPUT_DIR}"
    run_step "4_caption_quality_${m}"  ${PYTHON} analyze_caption_quality.py   --results "${R}" --output-dir "${OUTPUT_DIR}"
    run_step "4_failures_${m}"         ${PYTHON} failure_analysis.py          --results "${R}" --coco-dir "${COCO_DIR}" --output-dir "${OUTPUT_DIR}"
    run_step "4_latency_${m}"          ${PYTHON} latency_distribution.py      --results "${R}" --output-dir "${OUTPUT_DIR}"
    run_step "4_sample_dist_${m}"      ${PYTHON} analyze_sample_distribution.py --results "${R}" --coco-dir "${COCO_DIR}" --output-dir "${OUTPUT_DIR}"
done

# -- 5. Ablations (optional, GPU) -------------------------------------------------------
if [[ "${RUN_ABLATIONS}" == "1" ]]; then
    section "5. Ablations (threshold sweep, detector comparison)"
    run_step "5_ablations" env COCO_DIR="${COCO_DIR}" OUTPUT_DIR="${OUTPUT_DIR}" \
        SAMPLES="${SAMPLES}" PYTHON="${PYTHON}" bash run_ablations.sh
fi

section "Finished — outputs in ${OUTPUT_DIR}/, master log ${MASTER_LOG}"
