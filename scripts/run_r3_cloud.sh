#!/usr/bin/env bash
# ==============================================================================
# TinyACL v3.0 — Round 3 Cloud GPU One-Shot Batch (AutoDL T4 / RTX)
# Runs ALL Round 3 GPU experiments cleanly (~8-15 min on Tesla T4):
#   1. R3-B1: 10-Fold LOTO + 2-Fold Cross-Modality c_q CV (offline CSV audit)
#   2. R3-A4 / R3-B2 / R3-B3 / R3-C1 accuracy rows (Paired McNemar + 10k Bootstrap,
#      Fixed-Shrinkage 7-pt sweep, Dense Q15/Q15 baselines, TinyACL Q7/Q7 rows)
#   3. R3-D1: 3-Backbone-Seed retraining & evaluation for Tiny-DSCNN (seeds 42/101/202)
#      covering Vision Zero-Overlap, Vision Std B50-Inc50, and Audio KWS!
#   4. Regenerates all publication figures & LaTeX tables via generate_paper_assets.py.
# ==============================================================================
set -euo pipefail

cd "$(dirname "$0")/.."
TS=$(date +"%Y%m%d_%H%M%S")
OUT="results/r3_cloud_${TS}"
mkdir -p "${OUT}"
SUMMARY="${OUT}/SUMMARY_R3_CLOUD.txt"

CKPT_MV2_C100=$(ls -td results/e1_pretrain_cifar100/*_mobilenetv2_tiny_cifar100/backbone_fp32.pt | head -n 1)
CKPT_DSCNN_C100=$(ls -td results/e1_pretrain_cifar100/*_tiny_dscnn_cifar100_b50/backbone_fp32.pt | head -n 1)
CKPT_MV2_C10=$(ls -td results/e1_pretrain_cifar10/*_mobilenetv2_tiny_cifar10_b0/backbone_fp32.pt | head -n 1)
CKPT_DSCNN_C10=$(ls -td results/e1_pretrain_cifar10/*_tiny_dscnn_cifar10_b0/backbone_fp32.pt | head -n 1)
CKPT_KWS=$(ls -td results/e2_v3_kws/*_speech_commands_v2_tiny_dscnn/kws_tiny_dscnn_b15.pt | head -n 1)

{
  echo "[$(date '+%F %T')] ======================================================================"
  echo "[$(date '+%F %T')] TinyACL v3.0 Round 3 Cloud GPU Full Batch | Out=${OUT}"
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
  echo "[$(date '+%F %T')] ======================================================================"
} | tee -a "${SUMMARY}"

echo "[$(date '+%F %T')] >>> Step 1: R3-B1 LOTO + Cross-Modality c_q CV" | tee -a "${SUMMARY}"
python -u scripts/run_r3_cq_loto_cv.py 2>&1 | tee -a "${SUMMARY}"

echo "[$(date '+%F %T')] >>> Step 2: R3-A4 / R3-B2 / R3-B3 / R3-C1 Unified Suite" | tee -a "${SUMMARY}"
python -u scripts/run_r3_rectification.py \
  --out-dir "${OUT}/r3_core" \
  --seeds 42 43 44 \
  --ckpt-mv2-c100 "${CKPT_MV2_C100}" \
  --ckpt-dscnn-c100 "${CKPT_DSCNN_C100}" \
  --ckpt-mv2-c10 "${CKPT_MV2_C10}" \
  --ckpt-dscnn-c10 "${CKPT_DSCNN_C10}" \
  --ckpt-kws "${CKPT_KWS}" \
  --sync-summary \
  2>&1 | tee "${OUT}/r3_core.log"

echo "[$(date '+%F %T')] >>> Step 3: R3-D1 Multi-Backbone-Seed Training (Tiny-DSCNN seeds 42/101/202)" | tee -a "${SUMMARY}"
python -u scripts/run_r3_multiseed_backbone.py \
  --out-dir "${OUT}/r3_multiseed" \
  --ckpt-dscnn-c10-s42 "${CKPT_DSCNN_C10}" \
  --ckpt-dscnn-c100-s42 "${CKPT_DSCNN_C100}" \
  --ckpt-kws-s42 "${CKPT_KWS}" \
  --extra-seeds 101 202 \
  --vision-epochs 120 \
  --kws-epochs 45 \
  --sync-summary \
  2>&1 | tee "${OUT}/r3_multiseed.log"

grep -A 200 "3-Backbone-Seed Robustness Summary" "${OUT}/r3_multiseed.log" >> "${SUMMARY}" || true
cp "${SUMMARY}" results_summary/SUMMARY_R3_CLOUD.txt

echo "[$(date '+%F %T')] >>> Step 4: Regenerate paper_assets (Fig 1-5 & Tables 1-6)" | tee -a "${SUMMARY}"
python -u scripts/generate_paper_assets.py 2>&1 | tee -a "${SUMMARY}"

echo "[$(date '+%F %T')] ALL DONE! Sync results_summary/r3_* and paper_assets/ back to local repo." | tee -a "${SUMMARY}"
