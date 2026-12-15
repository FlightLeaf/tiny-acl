#!/usr/bin/env bash
# ==============================================================================
# TinyACL v3.0 Second-Modality Embedded Audio KWS Runner (Google Speech Commands v2)
# Automatically activates AutoDL academic proxy (/etc/network_turbo) if present for
# fast download of speech_commands_v0.02.tar.gz (~2.3 GB), streams WAVs directly from
# tar.gz (zero overlayfs extraction bottleneck), and runs 3-seed E1 + E2 + E4 KWS.
#
# Usage:
#   cd ~/mbse/tiny-acl && git pull
#   nohup bash scripts/run_kws_v3.sh > kws_v3.log 2>&1 &
#   tail -f kws_v3.log
# ==============================================================================

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

# Activate AutoDL academic acceleration if available (for fast tensorflow.org download)
if [[ -f /etc/network_turbo ]]; then
    # shellcheck disable=SC1091
    source /etc/network_turbo || true
fi

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Starting TinyACL v3.0 KWS (Speech Commands v2, 35 classes)..."
python -u scripts/run_kws_v3.py \
    --backbone tiny_dscnn \
    --epochs 60 \
    --seeds 42 43 44

echo "[$(date '+%Y-%m-%d %H:%M:%S')] KWS benchmark finished!"
