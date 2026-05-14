#!/usr/bin/env bash
# =============================================================================
#  run_all.sh  —  DGCV Pipeline: Tüm Hesaplamaları Sıfırdan Çalıştır
#
#  Çalıştırma:
#      chmod +x run_all.sh
#      ./run_all.sh
#
#  Seçimlik ortam değişkenleri (varsayılanları geçersiz kılmak için):
#      COCO_DIR=/başka/yol  ./run_all.sh
#      SAMPLES=50           ./run_all.sh   # hızlı test için
# =============================================================================

set -euo pipefail   # hata olunca dur, tanımsız değişkeni yakala

# ── Yapılandırma ──────────────────────────────────────────────────────────────
COCO_DIR="${COCO_DIR:-coco2017}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs}"
SAMPLES="${SAMPLES:-200}"          # ana deney: 200; hızlı test için 50
ABLATION_SAMPLES="${ABLATION_SAMPLES:-200}"   # ablation da 200 → Tablo 1/2 karşılaştırılabilir
SEED="${SEED:-42}"
PYTHON="${PYTHON:-python}"

# Renk kodları
RED='\033[0;31m'
GRN='\033[0;32m'
YLW='\033[1;33m'
BLU='\033[0;34m'
NC='\033[0m'   # renk sıfırla

LOG_DIR="${OUTPUT_DIR}/logs"
mkdir -p "${LOG_DIR}"

# Zaman damgası
TS=$(date '+%Y%m%d_%H%M%S')
MASTER_LOG="${LOG_DIR}/run_all_${TS}.log"

log()  { echo -e "${GRN}[$(date '+%H:%M:%S')]${NC} $*" | tee -a "${MASTER_LOG}"; }
warn() { echo -e "${YLW}[WARN]${NC} $*" | tee -a "${MASTER_LOG}"; }
err()  { echo -e "${RED}[ERROR]${NC} $*" | tee -a "${MASTER_LOG}"; }

# Her adımı çalıştır; başarısız olursa uyar ama devam et
run_step() {
    local step_name="$1"
    shift
    local step_log="${LOG_DIR}/${step_name}_${TS}.log"

    log "▶  ${step_name}"
    log "   Komut: $*"

    if "$@" 2>&1 | tee -a "${step_log}" | tee -a "${MASTER_LOG}"; then
        log "✓  ${step_name} tamamlandı"
        echo ""
    else
        err "✗  ${step_name} BAŞARISIZ (log: ${step_log})"
        echo ""
        # --strict modunda hata ile dur; yoksa devam et
        if [[ "${STRICT:-0}" == "1" ]]; then
            exit 1
        fi
    fi
}

# ── Başlık ────────────────────────────────────────────────────────────────────
echo ""
echo -e "${BLU}╔══════════════════════════════════════════════════════════════╗${NC}"
echo -e "${BLU}║            DGCV  —  Tam Pipeline Çalıştırması               ║${NC}"
echo -e "${BLU}╚══════════════════════════════════════════════════════════════╝${NC}"
echo ""
log "COCO_DIR        = ${COCO_DIR}"
log "OUTPUT_DIR      = ${OUTPUT_DIR}"
log "SAMPLES         = ${SAMPLES}"
log "ABLATION_SAMPLES= ${ABLATION_SAMPLES}"
log "SEED            = ${SEED}"
log "PYTHON          = ${PYTHON}"
log "Master log      = ${MASTER_LOG}"
echo ""

# ── Ön Kontrol: Klasörler ve Ek Bağımlılıklar ───────────────────────────────
log "Ön kontroller yapılıyor..."

if [[ ! -d "${COCO_DIR}/val2017" ]]; then
    warn "COCO görsel dizini bulunamadı: ${COCO_DIR}/val2017"
    warn "Lütfen COCO_DIR değişkenini doğru konuma ayarlayın."
fi
if [[ ! -f "${COCO_DIR}/annotations/instances_val2017.json" ]]; then
    warn "instances_val2017.json bulunamadı — GT metrikleri çalışmayabilir."
fi
if [[ ! -f "${COCO_DIR}/annotations/captions_val2017.json" ]]; then
    warn "captions_val2017.json bulunamadı — CIDEr/METEOR çalışmayabilir."
fi

mkdir -p "${OUTPUT_DIR}"

echo ""
echo -e "${YLW}══════════════════════════════════════════════════════════════${NC}"
echo -e "${YLW}  BÖLÜM 1  —  Ana Pipeline (LLaVA + YOLO, 200 görsel)        ${NC}"
echo -e "${YLW}══════════════════════════════════════════════════════════════${NC}"
echo ""

# ── Adım 1a: LLaVA + YOLO (ana sonuç) ────────────────────────────────────────
run_step "1a_pipeline_llava_yolo" \
    ${PYTHON} pipeline.py \
        --model llava \
        --detector yolo \
        --samples "${SAMPLES}" \
        --seed "${SEED}" \
        --coco-dir "${COCO_DIR}" \
        --output-dir "${OUTPUT_DIR}" \
        --results-name "results_llava_yolo.json" \
        --no-figures

# ── Adım 1b: InstructBLIP + YOLO (ana sonuç) ─────────────────────────────────
run_step "1b_pipeline_instructblip_yolo" \
    ${PYTHON} pipeline.py \
        --model instructblip \
        --detector yolo \
        --samples "${SAMPLES}" \
        --seed "${SEED}" \
        --coco-dir "${COCO_DIR}" \
        --output-dir "${OUTPUT_DIR}" \
        --results-name "results_instructblip_yolo.json" \
        --no-figures

echo ""
echo -e "${YLW}══════════════════════════════════════════════════════════════${NC}"
echo -e "${YLW}  BÖLÜM 2  —  GT Değerlendirmesi (Tablo 1 sayıları)           ${NC}"
echo -e "${YLW}══════════════════════════════════════════════════════════════${NC}"
echo ""

# ── Adım 2a: LLaVA GT değerlendirmesi ────────────────────────────────────────
#   --cider-length-penalty geçilmiyor → penalty kapalı (ablation ile tutarlı)
run_step "2a_evaluate_llava" \
    ${PYTHON} evaluate_with_gt.py \
        --results "${OUTPUT_DIR}/results_llava_yolo.json" \
        --coco-dir "${COCO_DIR}" \
        --output-dir "${OUTPUT_DIR}" \
        --report-name "gt_report_llava.json" \
        --figure-name "gt_validation_llava.png"

# ── Adım 2b: InstructBLIP GT değerlendirmesi ─────────────────────────────────
run_step "2b_evaluate_instructblip" \
    ${PYTHON} evaluate_with_gt.py \
        --results "${OUTPUT_DIR}/results_instructblip_yolo.json" \
        --coco-dir "${COCO_DIR}" \
        --output-dir "${OUTPUT_DIR}" \
        --report-name "gt_report_instructblip.json" \
        --figure-name "gt_validation_instructblip.png"

echo ""
echo -e "${YLW}══════════════════════════════════════════════════════════════${NC}"
echo -e "${YLW}  BÖLÜM 3  —  Ablation Çalışmaları (Tablo 2 ve Tablo 3)      ${NC}"
echo -e "${YLW}══════════════════════════════════════════════════════════════${NC}"
echo ""

# ── Adım 3a: Threshold ablation — LLaVA + YOLO ───────────────────────────────
#   conf 0.10 → 0.50 arasında sweep, aynı 200 görsel (tutarlılık için)
run_step "3a_ablation_threshold_llava" \
    ${PYTHON} ablation.py \
        --mode threshold \
        --model llava \
        --detector yolo \
        --samples "${ABLATION_SAMPLES}" \
        --coco-dir "${COCO_DIR}" \
        --output-dir "${OUTPUT_DIR}"

# ── Adım 3b: Detector karşılaştırması — LLaVA, conf=0.20 ─────────────────────
run_step "3b_ablation_detector_compare_llava" \
    ${PYTHON} ablation.py \
        --mode detector_compare \
        --model llava \
        --conf 0.20 \
        --samples "${ABLATION_SAMPLES}" \
        --coco-dir "${COCO_DIR}" \
        --output-dir "${OUTPUT_DIR}"

echo ""
echo -e "${YLW}══════════════════════════════════════════════════════════════${NC}"
echo -e "${YLW}  BÖLÜM 4  —  Pipeline Diagnostics (Tablo 4)                  ${NC}"
echo -e "${YLW}══════════════════════════════════════════════════════════════${NC}"
echo ""

# ── Adım 4a: LLaVA diagnostics ───────────────────────────────────────────────
run_step "4a_diagnostics_llava" \
    ${PYTHON} pipeline_diagnostics.py \
        --results "${OUTPUT_DIR}/results_llava_yolo.json" \
        --output-dir "${OUTPUT_DIR}"

# ── Adım 4b: InstructBLIP diagnostics ────────────────────────────────────────
run_step "4b_diagnostics_instructblip" \
    ${PYTHON} pipeline_diagnostics.py \
        --results "${OUTPUT_DIR}/results_instructblip_yolo.json" \
        --output-dir "${OUTPUT_DIR}"

echo ""
echo -e "${YLW}══════════════════════════════════════════════════════════════${NC}"
echo -e "${YLW}  BÖLÜM 5  —  Model Karşılaştırması (LLaVA vs InstructBLIP)  ${NC}"
echo -e "${YLW}══════════════════════════════════════════════════════════════${NC}"
echo ""

run_step "5_compare_models" \
    ${PYTHON} compare_models.py \
        --results-a "${OUTPUT_DIR}/results_llava_yolo.json" \
        --results-b "${OUTPUT_DIR}/results_instructblip_yolo.json" \
        --label-a "LLaVA-1.5-7B" \
        --label-b "InstructBLIP-7B" \
        --coco-dir "${COCO_DIR}" \
        --output-dir "${OUTPUT_DIR}"

echo ""
echo -e "${YLW}══════════════════════════════════════════════════════════════${NC}"
echo -e "${YLW}  BÖLÜM 6  —  Seed Güvenilirliği (Tablo 7.4)                 ${NC}"
echo -e "${YLW}══════════════════════════════════════════════════════════════${NC}"
echo ""

# ── Adım 6a: LLaVA seed robustness ───────────────────────────────────────────
#   6 seed × 100 görsel alt-örneklem
run_step "6a_seed_robustness_llava" \
    ${PYTHON} analyze_seed_robustness.py \
        --results "${OUTPUT_DIR}/results_llava_yolo.json" \
        --coco-dir "${COCO_DIR}" \
        --seeds 42 123 7 999 2024 314 \
        --subsample 100 \
        --output-dir "${OUTPUT_DIR}"

# ── Adım 6b: InstructBLIP seed robustness ────────────────────────────────────
run_step "6b_seed_robustness_instructblip" \
    ${PYTHON} analyze_seed_robustness.py \
        --results "${OUTPUT_DIR}/results_instructblip_yolo.json" \
        --coco-dir "${COCO_DIR}" \
        --seeds 42 123 7 999 2024 314 \
        --subsample 100 \
        --output-dir "${OUTPUT_DIR}"

echo ""
echo -e "${YLW}══════════════════════════════════════════════════════════════${NC}"
echo -e "${YLW}  BÖLÜM 7  —  Caption Kalite ve Hata Analizi                  ${NC}"
echo -e "${YLW}══════════════════════════════════════════════════════════════${NC}"
echo ""

# ── Adım 7a: Caption linguistic quality — LLaVA ──────────────────────────────
run_step "7a_caption_quality_llava" \
    ${PYTHON} analyze_caption_quality.py \
        --results "${OUTPUT_DIR}/results_llava_yolo.json" \
        --output-dir "${OUTPUT_DIR}"

# ── Adım 7b: Caption linguistic quality — InstructBLIP ───────────────────────
run_step "7b_caption_quality_instructblip" \
    ${PYTHON} analyze_caption_quality.py \
        --results "${OUTPUT_DIR}/results_instructblip_yolo.json" \
        --output-dir "${OUTPUT_DIR}"

# ── Adım 7c: Failure analysis — LLaVA ───────────────────────────────────────
run_step "7c_failure_analysis_llava" \
    ${PYTHON} failure_analysis.py \
        --results "${OUTPUT_DIR}/results_llava_yolo.json" \
        --coco-dir "${COCO_DIR}" \
        --output-dir "${OUTPUT_DIR}"

# ── Adım 7d: Failure analysis — InstructBLIP ─────────────────────────────────
run_step "7d_failure_analysis_instructblip" \
    ${PYTHON} failure_analysis.py \
        --results "${OUTPUT_DIR}/results_instructblip_yolo.json" \
        --coco-dir "${COCO_DIR}" \
        --output-dir "${OUTPUT_DIR}"

echo ""
echo -e "${YLW}══════════════════════════════════════════════════════════════${NC}"
echo -e "${YLW}  BÖLÜM 8  —  Latency Analizi                                 ${NC}"
echo -e "${YLW}══════════════════════════════════════════════════════════════${NC}"
echo ""

# ── Adım 8a: Latency — LLaVA ────────────────────────────────────────────────
run_step "8a_latency_llava" \
    ${PYTHON} latency_distribution.py \
        --results "${OUTPUT_DIR}/results_llava_yolo.json" \
        --output-dir "${OUTPUT_DIR}"

# ── Adım 8b: Latency — InstructBLIP ─────────────────────────────────────────
run_step "8b_latency_instructblip" \
    ${PYTHON} latency_distribution.py \
        --results "${OUTPUT_DIR}/results_instructblip_yolo.json" \
        --output-dir "${OUTPUT_DIR}"

echo ""
echo -e "${YLW}══════════════════════════════════════════════════════════════${NC}"
echo -e "${YLW}  BÖLÜM 9  —  Sample Dağılım Analizi                          ${NC}"
echo -e "${YLW}══════════════════════════════════════════════════════════════${NC}"
echo ""

# ── Adım 9a: Sample distribution — LLaVA ────────────────────────────────────
run_step "9a_sample_distribution_llava" \
    ${PYTHON} analyze_sample_distribution.py \
        --results "${OUTPUT_DIR}/results_llava_yolo.json" \
        --coco-dir "${COCO_DIR}" \
        --output-dir "${OUTPUT_DIR}"

# ── Adım 9b: Sample distribution — InstructBLIP ─────────────────────────────
run_step "9b_sample_distribution_instructblip" \
    ${PYTHON} analyze_sample_distribution.py \
        --results "${OUTPUT_DIR}/results_instructblip_yolo.json" \
        --coco-dir "${COCO_DIR}" \
        --output-dir "${OUTPUT_DIR}"

# ── Final Özet ────────────────────────────────────────────────────────────────
echo ""
echo -e "${BLU}╔══════════════════════════════════════════════════════════════╗${NC}"
echo -e "${BLU}║                    TÜM ADIMLAR TAMAMLANDI                   ║${NC}"
echo -e "${BLU}╚══════════════════════════════════════════════════════════════╝${NC}"
echo ""
log "Çıktılar: ${OUTPUT_DIR}/"
log "Loglar  : ${LOG_DIR}/"
echo ""

# Üretilen JSON dosyalarını listele
echo -e "${GRN}── Üretilen JSON Raporlar:${NC}"
find "${OUTPUT_DIR}" -maxdepth 1 -name "*.json" -newer "${LOG_DIR}" \
     2>/dev/null | sort | while read -r f; do
    size=$(du -h "$f" 2>/dev/null | cut -f1)
    echo "   ${size}  $f"
done
echo ""

# Üretilen PNG dosyalarını listele
echo -e "${GRN}── Üretilen Grafikler:${NC}"
find "${OUTPUT_DIR}" -maxdepth 1 -name "*.png" \
     2>/dev/null | sort | while read -r f; do
    echo "   $f"
done
echo ""

log "Master log: ${MASTER_LOG}"
echo ""
