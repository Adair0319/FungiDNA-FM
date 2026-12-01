#!/bin/bash
set -euo pipefail
VARIANT=${VARIANT:-unigram}
NPROC=${NPROC:-8}
PORT=${PORT:-29507}
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
export PYTHONPATH="$PROJECT_ROOT:${PYTHONPATH:-}"
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export PYTHONUNBUFFERED=1

case "$VARIANT" in
    unigram-stage1) CONFIG=configs/pretrain_phase2_unigram_stage1.yaml ;;
    unigram)   CONFIG=configs/pretrain_phase2_unigram.yaml ;;
    snt)       CONFIG=configs/pretrain_phase2_snt.yaml ;;
    snt-stage1) CONFIG=configs/pretrain_phase2_snt_stage1.yaml ;;
    *) echo "Error: unknown VARIANT '$VARIANT' (expected unigram-stage1|unigram|snt-stage1|snt)" >&2; exit 1 ;;
esac

OUT=$(python - "$CONFIG" <<'PY'
import sys, yaml
cfg = yaml.safe_load(open(sys.argv[1]))
print(cfg.get("output_dir", "checkpoints/phase2_joint/"))
PY
)
mkdir -p "$OUT"

echo "=== FungiDNA Phase 2: joint MLM + contrastive (variant=$VARIANT, config=$CONFIG) ==="
torchrun --nproc_per_node="$NPROC" --master_port="$PORT" \
    fungidna/training/phase2_joint.py "$CONFIG"

echo "Phase 2 complete. Backbone: ${OUT}backbone_final.pt"
