#!/usr/bin/env bash
# ==============================================================================
# TinyACL v3.0 Unattended Long-Running Batch Pipeline (AutoDL Tesla T4 / 5070 Ti)
# Estimated total runtime on Tesla T4: ~45-60 minutes
#
# Usage (recommended so SSH disconnect never kills the job):
#   cd ~/mbse/tiny-acl
#   git pull
#   nohup bash scripts/run_overnight_v3.sh > overnight_v3.log 2>&1 &
#   tail -f overnight_v3.log
# ==============================================================================

set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

STAMP="$(date +%Y%m%d_%H%M%S)"
OUT_DIR="results/overnight_v3_${STAMP}"
mkdir -p "$OUT_DIR"
SUMMARY_FILE="${OUT_DIR}/SUMMARY.txt"

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$SUMMARY_FILE"
}

run_step() {
    local name="$1"
    shift
    local step_log="${OUT_DIR}/${name}.log"
    local t0
    t0=$(date +%s)
    log ">>> START [${name}]: $*"
    if "$@" > "$step_log" 2>&1; then
        local dt=$(( $(date +%s) - t0 ))
        log "<<< DONE  [${name}] (OK, ${dt}s) | log=${step_log}"
        tail -n 18 "$step_log" >> "$SUMMARY_FILE"
        echo "" >> "$SUMMARY_FILE"
        return 0
    else
        local rc=$?
        local dt=$(( $(date +%s) - t0 ))
        log "!!! FAIL  [${name}] (rc=${rc}, ${dt}s) | log=${step_log}"
        tail -n 25 "$step_log" >> "$SUMMARY_FILE"
        echo "" >> "$SUMMARY_FILE"
        return $rc
    fi
}

find_latest_ckpt() {
    local pattern="$1"
    # shellcheck disable=SC2086
    ls -t $pattern 2>/dev/null | head -n 1 || true
}

log "======================================================================"
log "TinyACL v3.0 Overnight Batch Started | Dir=${OUT_DIR}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | tee -a "$SUMMARY_FILE" || true
log "======================================================================"

# Locate already-trained Stage 0 checkpoints
CKPT_MV2_C100="$(find_latest_ckpt 'results/e1_pretrain_cifar100/*mobilenetv2_tiny_cifar100/backbone_fp32.pt')"
CKPT_DSCNN_C10="$(find_latest_ckpt 'results/e1_pretrain_cifar10/*tiny_dscnn_cifar10/backbone_fp32.pt')"

log "Existing CKPT_MV2_C100  = ${CKPT_MV2_C100:-MISSING}"
log "Existing CKPT_DSCNN_C10 = ${CKPT_DSCNN_C10:-MISSING}"

# ------------------------------------------------------------------------------
# STAGE 1 (~3 min): Step 1 (E0c) Small-Alpha, Chan/Welford PSD, QA-OAS & Cliff
# ------------------------------------------------------------------------------
if [[ -n "$CKPT_MV2_C100" ]]; then
    run_step "01a_e0c_b50_mv2" \
        python scripts/run_e0c_adaptive_shrinkage.py \
        --dataset cifar100 --backbone mobilenetv2_tiny --checkpoint "$CKPT_MV2_C100"
fi

if [[ -n "$CKPT_DSCNN_C10" ]]; then
    run_step "01b_e0c_zero_overlap_dscnn" \
        python scripts/run_e0c_adaptive_shrinkage.py \
        --dataset cifar100 --backbone tiny_dscnn --checkpoint "$CKPT_DSCNN_C10"
fi

# ------------------------------------------------------------------------------
# STAGE 2 (~14 min): Complete 2x2 Full-Factorial Pretraining (Backbone x Overlap)
#   2a: mobilenetv2_tiny on CIFAR-10 (for strong-backbone zero-overlap C10->C100)
#   2b: tiny_dscnn on CIFAR-100 Base-50 (for ultra-tiny <128KB MCU B50-Inc50)
# ------------------------------------------------------------------------------
CKPT_MV2_C10="$(find_latest_ckpt 'results/e1_pretrain_cifar10/*mobilenetv2_tiny_cifar10/backbone_fp32.pt')"
if [[ -z "$CKPT_MV2_C10" ]]; then
    run_step "02a_e1_pretrain_mv2_cifar10" \
        python scripts/run_e1_pretrain.py \
        --config configs/e1_pretrain_cifar10.yaml --backbone mobilenetv2_tiny --epochs 120
    CKPT_MV2_C10="$(find_latest_ckpt 'results/e1_pretrain_cifar10/*mobilenetv2_tiny_cifar10/backbone_fp32.pt')"
else
    log "Skip 02a: reusing existing CKPT_MV2_C10=${CKPT_MV2_C10}"
fi

CKPT_DSCNN_C100="$(find_latest_ckpt 'results/e1_pretrain_cifar100/*tiny_dscnn_cifar100/backbone_fp32.pt')"
if [[ -z "$CKPT_DSCNN_C100" ]]; then
    run_step "02b_e1_pretrain_dscnn_cifar100_b50" \
        python scripts/run_e1_pretrain.py \
        --config configs/e1_pretrain_cifar100.yaml --backbone tiny_dscnn --epochs 120
    CKPT_DSCNN_C100="$(find_latest_ckpt 'results/e1_pretrain_cifar100/*tiny_dscnn_cifar100/backbone_fp32.pt')"
else
    log "Skip 02b: reusing existing CKPT_DSCNN_C100=${CKPT_DSCNN_C100}"
fi

# Complete E0c on the two newly pretrained backbones (2x2 matrix complete!)
if [[ -n "$CKPT_MV2_C10" ]]; then
    run_step "02c_e0c_zero_overlap_mv2" \
        python scripts/run_e0c_adaptive_shrinkage.py \
        --dataset cifar100 --backbone mobilenetv2_tiny --checkpoint "$CKPT_MV2_C10"
fi

if [[ -n "$CKPT_DSCNN_C100" ]]; then
    run_step "02d_e0c_b50_dscnn" \
        python scripts/run_e0c_adaptive_shrinkage.py \
        --dataset cifar100 --backbone tiny_dscnn --checkpoint "$CKPT_DSCNN_C100"
fi

# ------------------------------------------------------------------------------
# STAGE 3 (~22 min): E2 v3.0 Main Paper Table (12 methods x 3 seeds x 2 protocols)
#   Full 2x2 Matrix: {mobilenetv2_tiny, tiny_dscnn} x {B50-Inc50, Zero-Overlap}
# ------------------------------------------------------------------------------
if [[ -n "$CKPT_MV2_C100" ]]; then
    run_step "03a_e2_v3_b50_mv2" \
        python scripts/run_e2_v3_main_table.py \
        --mode main_table --tag b50_mv2 --dataset cifar100 --backbone mobilenetv2_tiny \
        --checkpoint "$CKPT_MV2_C100" --num-tasks 10 --seeds 42 43 44 --protocols cil si_blurry
fi

if [[ -n "$CKPT_DSCNN_C100" ]]; then
    run_step "03b_e2_v3_b50_dscnn" \
        python scripts/run_e2_v3_main_table.py \
        --mode main_table --tag b50_dscnn --dataset cifar100 --backbone tiny_dscnn \
        --checkpoint "$CKPT_DSCNN_C100" --num-tasks 10 --seeds 42 43 44 --protocols cil si_blurry
fi

if [[ -n "$CKPT_DSCNN_C10" ]]; then
    run_step "03c_e2_v3_zero_overlap_dscnn" \
        python scripts/run_e2_v3_main_table.py \
        --mode main_table --tag zero_overlap_dscnn --dataset cifar100 --backbone tiny_dscnn \
        --checkpoint "$CKPT_DSCNN_C10" --num-tasks 10 --seeds 42 43 44 --protocols cil si_blurry
fi

if [[ -n "$CKPT_MV2_C10" ]]; then
    run_step "03d_e2_v3_zero_overlap_mv2" \
        python scripts/run_e2_v3_main_table.py \
        --mode main_table --tag zero_overlap_mv2 --dataset cifar100 --backbone mobilenetv2_tiny \
        --checkpoint "$CKPT_MV2_C10" --num-tasks 10 --seeds 42 43 44 --protocols cil si_blurry
fi

# ------------------------------------------------------------------------------
# STAGE 4 (~8 min): E4 v3.0 Multi-Seed Bit-Width & Quantization Stability Matrix
#   Backbone {FP32, INT8, INT4} x State {FP32, Q15, Q12, Q10, Q7} x 3 rules
# ------------------------------------------------------------------------------
if [[ -n "$CKPT_MV2_C100" ]]; then
    run_step "04a_e4_v3_bitwidth_b50_mv2" \
        python scripts/run_e2_v3_main_table.py \
        --mode e4_ablation --tag b50_mv2 --dataset cifar100 --backbone mobilenetv2_tiny \
        --checkpoint "$CKPT_MV2_C100" --num-tasks 10 --seeds 42 43 44 --protocols cil si_blurry
fi

if [[ -n "$CKPT_DSCNN_C10" ]]; then
    run_step "04b_e4_v3_bitwidth_zero_overlap_dscnn" \
        python scripts/run_e2_v3_main_table.py \
        --mode e4_ablation --tag zero_overlap_dscnn --dataset cifar100 --backbone tiny_dscnn \
        --checkpoint "$CKPT_DSCNN_C10" --num-tasks 10 --seeds 42 43 44 --protocols cil si_blurry
fi

log "======================================================================"
log "ALL STAGES FINISHED! Inspect full summary at: ${SUMMARY_FILE}"
log "======================================================================"
