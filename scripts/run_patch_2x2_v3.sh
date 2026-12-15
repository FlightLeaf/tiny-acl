#!/usr/bin/env bash
# ==============================================================================
# TinyACL v3.0 Targeted 2x2 Full-Factorial Patch & Complete Table Exporter
#
# Fixes the 2 Stage-2 config mismatches found in overnight_v3:
#   1. tiny_dscnn on CIFAR-100 B50 -> width_mult=1.0 (81.6K params, 79.7 KB Flash)
#   2. mobilenetv2_tiny & tiny_dscnn on CIFAR-10 -> base_classes=0 (ALL 10 classes!)
#
# Runs E2 v3.0 (3 seeds x CIL + Si-Blurry) on the 3 fixed scenarios, then prints
# the COMPLETE non-truncated summary_mean_std.csv for ALL 4 cells of the 2x2 matrix.
#
# Usage:
#   cd ~/mbse/tiny-acl && git pull
#   nohup bash scripts/run_patch_2x2_v3.sh > patch_2x2_v3.log 2>&1 &
# ==============================================================================

set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

STAMP="$(date +%Y%m%d_%H%M%S)"
OUT_DIR="results/patch_2x2_v3_${STAMP}"
mkdir -p "$OUT_DIR"
SUMMARY_FILE="${OUT_DIR}/SUMMARY_PATCH.txt"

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
        return 0
    else
        local rc=$?
        local dt=$(( $(date +%s) - t0 ))
        log "!!! FAIL  [${name}] (rc=${rc}, ${dt}s) | log=${step_log}"
        tail -n 25 "$step_log" >> "$SUMMARY_FILE"
        return $rc
    fi
}

find_latest() {
    local pattern="$1"
    # shellcheck disable=SC2086
    ls -t $pattern 2>/dev/null | head -n 1 || true
}

log "======================================================================"
log "TinyACL v3.0 2x2 Patch Started | Dir=${OUT_DIR}"
log "======================================================================"

# 1. Pretrain tiny_dscnn (width_mult=1.0, 81.6K params) on CIFAR-100 Base-50
run_step "01_e1_dscnn_w1_c100_b50" \
    python scripts/run_e1_pretrain.py \
    --config configs/e1_pretrain_cifar100.yaml \
    --backbone tiny_dscnn --width-mult 1.0 --base-classes 50 --epochs 120

CKPT_DSCNN_C100_B50="$(find_latest 'results/e1_pretrain_cifar100/*tiny_dscnn_cifar100_b50/backbone_fp32.pt')"
log "CKPT_DSCNN_C100_B50 = ${CKPT_DSCNN_C100_B50:-MISSING}"

# 2. Pretrain mobilenetv2_tiny (width_mult=0.35, 264.5K params) on CIFAR-10 ALL 10 classes (base_classes=0)
run_step "02_e1_mv2_c10_all10" \
    python scripts/run_e1_pretrain.py \
    --config configs/e1_pretrain_cifar10.yaml \
    --backbone mobilenetv2_tiny --width-mult 0.35 --base-classes 0 --epochs 120

CKPT_MV2_C10_ALL="$(find_latest 'results/e1_pretrain_cifar10/*mobilenetv2_tiny_cifar10_b0/backbone_fp32.pt')"
log "CKPT_MV2_C10_ALL    = ${CKPT_MV2_C10_ALL:-MISSING}"

# 3. Pretrain tiny_dscnn (width_mult=1.0, 81.6K params) on CIFAR-10 ALL 10 classes (base_classes=0)
run_step "03_e1_dscnn_w1_c10_all10" \
    python scripts/run_e1_pretrain.py \
    --config configs/e1_pretrain_cifar10.yaml \
    --backbone tiny_dscnn --width-mult 1.0 --base-classes 0 --epochs 100

CKPT_DSCNN_C10_ALL="$(find_latest 'results/e1_pretrain_cifar10/*tiny_dscnn_cifar10_b0/backbone_fp32.pt')"
log "CKPT_DSCNN_C10_ALL  = ${CKPT_DSCNN_C10_ALL:-MISSING}"

# 4. E2 v3.0 Main Table (3 seeds x CIL + Si-Blurry) on all 3 patched cells
if [[ -n "$CKPT_DSCNN_C100_B50" ]]; then
    run_step "04_e2_v3_b50_dscnn_w1" \
        python scripts/run_e2_v3_main_table.py \
        --mode main_table --tag b50_dscnn_w1 --dataset cifar100 --backbone tiny_dscnn \
        --checkpoint "$CKPT_DSCNN_C100_B50" --num-tasks 10 --seeds 42 43 44 --protocols cil si_blurry
fi

if [[ -n "$CKPT_MV2_C10_ALL" ]]; then
    run_step "05_e2_v3_zero_overlap_mv2_c10all" \
        python scripts/run_e2_v3_main_table.py \
        --mode main_table --tag zero_overlap_mv2_c10all --dataset cifar100 --backbone mobilenetv2_tiny \
        --checkpoint "$CKPT_MV2_C10_ALL" --num-tasks 10 --seeds 42 43 44 --protocols cil si_blurry
fi

if [[ -n "$CKPT_DSCNN_C10_ALL" ]]; then
    run_step "06_e2_v3_zero_overlap_dscnn_c10all" \
        python scripts/run_e2_v3_main_table.py \
        --mode main_table --tag zero_overlap_dscnn_c10all --dataset cifar100 --backbone tiny_dscnn \
        --checkpoint "$CKPT_DSCNN_C10_ALL" --num-tasks 10 --seeds 42 43 44 --protocols cil si_blurry
fi

# 5. Dump COMPLETE (non-truncated) summary_mean_std.csv for ALL 4 2x2 cells!
log "======================================================================"
log "COMPLETE 2x2 PAPER TABLES (ALL ROWS, NON-TRUNCATED)"
log "======================================================================"

for pattern in \
    "results/e2_v3_main_table/*_b50_mv2_mobilenetv2_tiny/summary_mean_std.csv" \
    "results/e2_v3_main_table/*_b50_dscnn_w1_tiny_dscnn/summary_mean_std.csv" \
    "results/e2_v3_main_table/*_zero_overlap_mv2_c10all_mobilenetv2_tiny/summary_mean_std.csv" \
    "results/e2_v3_main_table/*_zero_overlap_dscnn_c10all_tiny_dscnn/summary_mean_std.csv"
do
    f="$(find_latest "$pattern")"
    if [[ -n "$f" ]]; then
        log "--- TABLE: ${f} ---"
        cat "$f" >> "$SUMMARY_FILE"
        echo "" >> "$SUMMARY_FILE"
    fi
done

log "======================================================================"
log "PATCH COMPLETE! View full tables: cat ${SUMMARY_FILE}"
log "======================================================================"
