#!/usr/bin/env bash
# ==============================================================================
# TinyACL v3.0 — Phase P1 Cloud GPU One-Shot Rectification Batch (AutoDL T4)
# Runs ALL 4 Phase P1 tasks (R-P1-1 ~ R-P1-4) using existing trained checkpoints:
#   1. R-P1-1: Decisive OAS-only (c_q=0) vs QA-OAS (c_q sweep) + 3-Seed Audio E4
#   2. R-P1-2 & R-P1-4: Deep SLDA + FeCAM + True Multi-Order Vision + Std B50-Inc50 + KWS
#   3. R-P1-3: Audio KWS Raw Ridge Collapse Root-Cause Diagnosis
#
# Expected runtime on Tesla T4: ~8-15 minutes total (zero retraining needed!)
# Usage:
#   nohup bash scripts/run_p1_cloud.sh > p1_cloud.log 2>&1 &
# ==============================================================================
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

TS="$(date +%Y%m%d_%H%M%S)"
OUT_DIR="results/p1_rectification_${TS}"
mkdir -p "$OUT_DIR"
SUMMARY="${OUT_DIR}/SUMMARY_P1.txt"

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$SUMMARY"
}

log "======================================================================"
log "TinyACL v3.0 Phase P1 Cloud Rectification Batch Started | Out=${OUT_DIR}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee -a "$SUMMARY" || true
log "======================================================================"

# Auto-locate the 5 verified trained E1 checkpoints on AutoDL
find_ckpt() {
    local pattern="$1"
    local found
    found=$(ls -td $pattern 2>/dev/null | head -n 1 || true)
    echo "$found"
}

CKPT_MV2_C100="$(find_ckpt 'results/e1_pretrain_cifar100/*_mobilenetv2_tiny_cifar100*/backbone_fp32.pt')"
CKPT_DSCNN_C100="$(find_ckpt 'results/e1_pretrain_cifar100/*_tiny_dscnn_cifar100_b50/backbone_fp32.pt')"
CKPT_MV2_C10="$(find_ckpt 'results/e1_pretrain_cifar10/*_mobilenetv2_tiny_cifar10_b0/backbone_fp32.pt')"
CKPT_DSCNN_C10="$(find_ckpt 'results/e1_pretrain_cifar10/*_tiny_dscnn_cifar10_b0/backbone_fp32.pt')"
CKPT_KWS="$(find_ckpt 'results/e2_v3_kws/*/kws_tiny_dscnn_b15.pt')"

log "CKPT_MV2_C100   = ${CKPT_MV2_C100:-MISSING}"
log "CKPT_DSCNN_C100 = ${CKPT_DSCNN_C100:-MISSING}"
log "CKPT_MV2_C10    = ${CKPT_MV2_C10:-MISSING}"
log "CKPT_DSCNN_C10  = ${CKPT_DSCNN_C10:-MISSING}"
log "CKPT_KWS        = ${CKPT_KWS:-MISSING}"

# Verify at least the key vision checkpoints exist
for v in "$CKPT_MV2_C100" "$CKPT_DSCNN_C100" "$CKPT_MV2_C10" "$CKPT_DSCNN_C10" "$CKPT_KWS"; do
    if [ -z "$v" ] || [ ! -f "$v" ]; then
        log "WARNING: One or more checkpoints missing; continuing with available checkpoints."
    fi
done

run_stage() {
    local stage="$1"
    local logfile="${OUT_DIR}/${stage}.log"
    local t0
    t0=$(date +%s)
    log ">>> START [${stage}]"
    python -u scripts/run_p1_rectification.py \
        --stage "$stage" \
        --out-dir "$OUT_DIR" \
        --ckpt-mv2-c100 "$CKPT_MV2_C100" \
        --ckpt-dscnn-c100 "$CKPT_DSCNN_C100" \
        --ckpt-mv2-c10 "$CKPT_MV2_C10" \
        --ckpt-dscnn-c10 "$CKPT_DSCNN_C10" \
        --ckpt-kws "$CKPT_KWS" \
        --seeds 42 43 44 \
        > "$logfile" 2>&1
    local t1
    t1=$(date +%s)
    log "<<< DONE  [${stage}] (OK, $((t1 - t0))s) | log=${logfile}"
    grep -E "^--- |^  " "$logfile" | tee -a "$SUMMARY" || true
}

run_stage "p1_1_oas"
run_stage "p1_2_baselines"
run_stage "p1_3_kws_ridge"

log "======================================================================"
log "PHASE P1 COMPLETE! All CSVs saved in: ${OUT_DIR}"
ls -lh "$OUT_DIR"/*.csv | tee -a "$SUMMARY" || true
log "View full summary: cat ${SUMMARY}"
log "======================================================================"
