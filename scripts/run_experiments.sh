#!/usr/bin/env bash
# Run all three conditioning experiments sequentially on one GPU.
# Usage: bash scripts/run_experiments.sh
set -euo pipefail

source scripts/setup_env.sh

CONFIGS=(
    "config/default.yaml"      # prefix conditioning (baseline)
    "config/cross_attn.yaml"   # cross-attention conditioning
    "config/adaLN.yaml"        # adaptive layer norm conditioning
)

for cfg in "${CONFIGS[@]}"; do
    echo ""
    echo "════════════════════════════════════════"
    echo "Running: $cfg"
    echo "════════════════════════════════════════"
    python train.py --config "$cfg"
done

echo ""
echo "All experiments complete."
echo "Compare: tensorboard --logdir ./exp/llm/"
echo "Obsidian notes: ${OBSIDIAN_VAULT_PATH}/experiments/"
