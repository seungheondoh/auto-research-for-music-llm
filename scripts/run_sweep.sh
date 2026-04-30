#!/usr/bin/env bash
# Run all experiments defined in sweep.config.yaml, then generate a comparative report.
#
# Usage:
#   bash scripts/run_sweep.sh              # all experiments on auto GPU
#   bash scripts/run_sweep.sh --gpu 0      # pin to GPU 0
#   bash scripts/run_sweep.sh --only adaLN # run one method only

set -euo pipefail
cd "$(dirname "$0")/.."

# ── Parse args ────────────────────────────────────────────────────────────────
GPU_ARG=""
ONLY=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --gpu)   GPU_ARG="--gpu $2"; shift 2 ;;
        --only)  ONLY="$2";          shift 2 ;;
        *)       echo "Unknown arg: $1"; exit 1 ;;
    esac
done

# ── Env setup ─────────────────────────────────────────────────────────────────
if [[ -f scripts/setup_env.sh ]]; then
    # shellcheck disable=SC1091
    source scripts/setup_env.sh
fi

# ── Read sweep config ─────────────────────────────────────────────────────────
SWEEP_STEPS=$(python3 -c "import yaml; c=yaml.safe_load(open('sweep.config.yaml')); print(c['steps'])")
mapfile -t EXP_IDS < <(python3 -c "
import yaml
c = yaml.safe_load(open('sweep.config.yaml'))
for e in c['experiments']:
    print(e['id'])
")
mapfile -t CONFIGS < <(python3 -c "
import yaml
c = yaml.safe_load(open('sweep.config.yaml'))
for e in c['experiments']:
    print(e['config'])
")

echo ""
echo "╔══════════════════════════════════════════════════════════╗"
echo "║  Sweep: conditioning_comparison                          ║"
printf "║  Steps: %-49s ║\n" "${SWEEP_STEPS}"
printf "║  Experiments: %-43s ║\n" "${EXP_IDS[*]}"
echo "╚══════════════════════════════════════════════════════════╝"

# ── Run experiments ───────────────────────────────────────────────────────────
FAILED=()
for i in "${!EXP_IDS[@]}"; do
    exp_id="${EXP_IDS[$i]}"
    cfg="${CONFIGS[$i]}"

    if [[ -n "$ONLY" && "$exp_id" != "$ONLY" ]]; then
        echo "  [skip] $exp_id (--only $ONLY)"
        continue
    fi

    echo ""
    echo "────────────────────────────────────────────────────────────"
    echo "  Starting: $exp_id   config: $cfg"
    echo "────────────────────────────────────────────────────────────"

    # shellcheck disable=SC2086
    if python train.py --config "$cfg" $GPU_ARG; then
        echo "  [done] $exp_id"
    else
        echo "  [FAILED] $exp_id — continuing to next experiment"
        FAILED+=("$exp_id")
    fi
done

# ── Generate report via multi-agent orchestrator ──────────────────────────────
echo ""
echo "────────────────────────────────────────────────────────────"
echo "  Generating comparative report (multi-agent orchestrator)..."
echo "────────────────────────────────────────────────────────────"
if [[ -n "${ANTHROPIC_API_KEY:-}" ]]; then
    python scripts/orchestrator.py
else
    echo "  [warn] ANTHROPIC_API_KEY not set — falling back to static report"
    python scripts/generate_report.py
fi

REPORT_NOTE=$(python3 -c "import yaml; c=yaml.safe_load(open('sweep.config.yaml')); print(c['report']['output_note'])")
VAULT=$(python3 -c "import yaml; c=yaml.safe_load(open('sweep.config.yaml')); print(c['report']['vault_path'])")
echo ""
echo "╔══════════════════════════════════════════════════════════╗"
echo "║  Sweep complete                                          ║"
echo "╠══════════════════════════════════════════════════════════╣"
printf "║  Report: %-48s ║\n" "${VAULT}/experiments/${REPORT_NOTE}.md"
echo "║  TensorBoard: tensorboard --logdir ./exp/llm/            ║"
if [[ ${#FAILED[@]} -gt 0 ]]; then
    printf "║  FAILED: %-49s ║\n" "${FAILED[*]}"
fi
echo "╚══════════════════════════════════════════════════════════╝"
