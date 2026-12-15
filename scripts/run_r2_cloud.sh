#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
TS=$(date +"%Y%m%d_%H%M%S")
OUT="results/r2_gate_b_${TS}"
mkdir -p "${OUT}"

CKPT_MV2_C100=$(ls -td results/e1_pretrain_cifar100/*_mobilenetv2_tiny_cifar100/backbone_fp32.pt | head -n 1)
CKPT_DSCNN_C100=$(ls -td results/e1_pretrain_cifar100/*_tiny_dscnn_cifar100_b50/backbone_fp32.pt | head -n 1)
CKPT_MV2_C10=$(ls -td results/e1_pretrain_cifar10/*_mobilenetv2_tiny_cifar10_b0/backbone_fp32.pt | head -n 1)
CKPT_DSCNN_C10=$(ls -td results/e1_pretrain_cifar10/*_tiny_dscnn_cifar10_b0/backbone_fp32.pt | head -n 1)
CKPT_KWS=$(ls -td results/e2_v3_kws/*_speech_commands_v2_tiny_dscnn/kws_tiny_dscnn_b15.pt | head -n 1)

SUMMARY="${OUT}/SUMMARY_R2_GATE_B.txt"

{
  echo "[$(date '+%F %T')] ======================================================================"
  echo "[$(date '+%F %T')] TinyACL v3.0 Round 2 Gate B Cloud GPU Batch | Out=${OUT}"
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
  echo "[$(date '+%F %T')] ======================================================================"
  echo "CKPT_MV2_C100   = ${CKPT_MV2_C100}"
  echo "CKPT_DSCNN_C100 = ${CKPT_DSCNN_C100}"
  echo "CKPT_MV2_C10    = ${CKPT_MV2_C10}"
  echo "CKPT_DSCNN_C10  = ${CKPT_DSCNN_C10}"
  echo "CKPT_KWS        = ${CKPT_KWS}"
} | tee -a "${SUMMARY}"

T0=$(date +%s)
python scripts/run_r2_gate_b_patch.py \
  --out-dir "${OUT}" \
  --seeds 42 43 44 \
  --ckpt-mv2-c100 "${CKPT_MV2_C100}" \
  --ckpt-dscnn-c100 "${CKPT_DSCNN_C100}" \
  --ckpt-mv2-c10 "${CKPT_MV2_C10}" \
  --ckpt-dscnn-c10 "${CKPT_DSCNN_C10}" \
  --ckpt-kws "${CKPT_KWS}" \
  2>&1 | tee "${OUT}/gate_b_full.log"
T1=$(date +%s)

{
  echo ""
  echo "[$(date '+%F %T')] <<< DONE Gate B Patch in $((T1 - T0))s"
  grep -A 200 "Gate B Patch Summary" "${OUT}/gate_b_full.log" || true
} | tee -a "${SUMMARY}"

# Sync summary CSVs directly into results_summary/ for immediate asset regeneration!
cp "${OUT}/r2_vision_multiorder_patch_summary.csv" results_summary/
cp "${OUT}/r2_vision_std_b50inc50_patch_summary.csv" results_summary/
cp "${OUT}/r2_kws_patch_summary.csv" results_summary/
cp "${SUMMARY}" results_summary/SUMMARY_R2_GATE_B.txt

echo "[$(date '+%F %T')] Regenerating paper_assets (Fig 1-4 & Tables 1-5)..." | tee -a "${SUMMARY}"
python scripts/generate_paper_assets.py 2>&1 | tee -a "${SUMMARY}"

echo "[$(date '+%F %T')] ALL DONE! Download results_summary/r2_* and paper_assets/ or sync ${OUT}." | tee -a "${SUMMARY}"
