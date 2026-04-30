# Music LLM — Autoresearch Base

A PyTorch Lightning framework for studying **audio-conditioning methods** in music language models.
The same backbone (Qwen3-0.6B + LoRA + MLP adapter) is used across all experiments; only the
conditioning strategy changes. This makes it easy to isolate the effect of each design choice
and to transplant the framework to other music LLM research.

---

## Part 1 — Environment Setup

### 1.1 Install dependencies

```bash
uv venv .venv && source .venv/bin/activate
uv add torch torchvision torchaudio lightning requests anthropic
uv pip install -e .
```

> Replace `uv` with `pip` if preferred. Requires Python ≥ 3.10 and at least one CUDA GPU.

### 1.2 Download the dataset

```bash
bash scripts/fetch_data.sh
python mllm/preprocessing/song_describer.py
```

Downloads the [Song Describer](https://huggingface.co/seungheondoh/song-describer) dataset
to `data/audio/` and `data/json/`.

### 1.3 Pre-fetch the LLM weights (optional)

```bash
python -c "
from transformers import AutoModelForCausalLM, AutoTokenizer
AutoTokenizer.from_pretrained('Qwen/Qwen3-0.6B', cache_dir='./cache')
AutoModelForCausalLM.from_pretrained('Qwen/Qwen3-0.6B', cache_dir='./cache')
"
```

### 1.4 Configure integrations

#### Slack

1. Go to [https://api.slack.com/apps](https://api.slack.com/apps) → **Create New App** → **From scratch**
2. Under **Add features and functionality**, select **Incoming Webhooks** → toggle on
3. Click **Add New Webhook to Workspace** → choose a channel → **Allow**
4. Copy the webhook URL (`https://hooks.slack.com/services/T.../B.../xxx`)

```bash
export SLACK_WEBHOOK_URL="https://hooks.slack.com/services/T.../B.../xxx"
```

The `SlackNotificationCallback` will then post `val_loss`, `train_loss`, and generated captions to that channel at every validation epoch.

#### Obsidian

Experiment notes are written to a **separate git repo** that syncs with the Obsidian app via the [Obsidian Git](https://github.com/denolehov/obsidian-git) plugin.

```bash
# 1. Clone your Obsidian sync repo (or create a new one)
git clone https://github.com/<your-username>/obsidian-sync /workspace/obsidian-sync

# 2. Point the env var to it
export OBSIDIAN_VAULT_PATH="/workspace/obsidian-sync"
```

On your local machine, open `/workspace/obsidian-sync` as an Obsidian vault and enable the Git plugin for automatic pulls. The callback commits and pushes a `.md` note under `experiments/` after every validation epoch.

#### All at once

```bash
source scripts/setup_env.sh   # sets SLACK_WEBHOOK_URL + OBSIDIAN_VAULT_PATH + ANTHROPIC_API_KEY
```

### 1.5 Verify

```bash
python scripts/test_integrations.py
python -c "import torch; print(torch.cuda.device_count(), 'GPU(s)')"
```

---

## Part 2 — Conditioning Method Comparison

### Model Architecture

```
Audio (.mp3, 44.1 kHz, 10 s)
        ↓
Mel-Spectrogram encoder  [B, T, 128]   ← frozen
        ↓
MLP adapter              [B, T, 1024]  ← trainable
        ↓
  ┌─────┴──────────────────────────────────────┐
  │ prefix    : [audio tokens | text tokens]    │  ← LLM self-attention
  │ cross_attn: text tokens + cross-attn hook   │  ← explicit alignment
  │ adaLN     : text tokens + AdaLN hook        │  ← global modulation
  └─────┬──────────────────────────────────────┘
        ↓
Qwen3-0.6B + LoRA (r=128)
        ↓
"A jazz piano piece with soft drums..."
```

| Method | Audio injection | Extra params |
|--------|----------------|-------------|
| `prefix` | Prepended to token sequence | None |
| `cross_attn` | Cross-attention KV at every decoder layer | CrossAttentionLayer × 28 |
| `adaLN` | Scale/shift on every RMSNorm via mean-pooled vector | AdaLNLayer × 28 |

---

### Sweep Strategy: Single GPU vs. Multi-GPU

Choose the path that matches your hardware.

```
                    ┌─────────────────────────────┐
                    │  How many GPUs do you have?  │
                    └──────────┬──────────────────┘
                               │
              ┌────────────────┴────────────────┐
              ▼                                 ▼
        Single GPU                         Multi-GPU
              │                                 │
    run_sweep.sh                      parallel shells
   (sequential)                      + orchestrator.py
              │                                 │
   prefix → cross_attn → adaLN       all three in parallel
   one after another                  one per GPU
              │                                 │
   generate_report.py                orchestrator.py
   (static Markdown)                 (claude-sonnet-4-6 synthesises
                                      3 claude-haiku sub-agents)
              │                                 │
              └────────────────┬────────────────┘
                               ▼
              obsidian_vault/experiments/conditioning_comparison_report.md
```

---

### Path A — Single GPU: `run_sweep.sh`

Runs all three experiments back-to-back on one GPU, then generates the report.

```bash
# Set optional integrations first
source scripts/setup_env.sh

# Run full sweep (prefix → cross_attn → adaLN → report)
bash scripts/run_sweep.sh

# Pin to a specific GPU
bash scripts/run_sweep.sh --gpu 0

# Run one method only
bash scripts/run_sweep.sh --only cross_attn
```

What happens internally:

```
run_sweep.sh
  ├─ python train.py --config config/default.yaml    # prefix, 1000 steps
  ├─ python train.py --config config/cross_attn.yaml # cross_attn, 1000 steps
  ├─ python train.py --config config/adaLN.yaml      # adaLN, 1000 steps
  └─ python scripts/orchestrator.py                  # multi-agent report
     (falls back to scripts/generate_report.py if ANTHROPIC_API_KEY not set)
```

---

### Path B — Multi-GPU: Parallel Training + Multi-Agent Report

Launch each experiment on a separate GPU simultaneously, then call the orchestrator
once all three finish.

```bash
# Step 1: launch all three in parallel, one GPU each
python train.py --config config/default.yaml    --gpu 0 &
python train.py --config config/cross_attn.yaml --gpu 1 &
python train.py --config config/adaLN.yaml      --gpu 2 &

# Step 2: wait for all to finish
wait

# Step 3: multi-agent report
python scripts/orchestrator.py
```

**How the multi-agent report works:**

```
orchestrator.py
│
│  Main Agent  (claude-sonnet-4-6)
│  "Analyze all three experiments and write the Obsidian report."
│
│  Turn 1 ── tool_use × 3 ──────────────────────────────────────┐
│                                                                │  Python
│   analyze_experiment("prefix")    → Sub-Agent A (haiku-4-5)  │  Thread-
│   analyze_experiment("cross_attn")→ Sub-Agent B (haiku-4-5)  │  Pool-
│   analyze_experiment("adaLN")     → Sub-Agent C (haiku-4-5)  │  Executor
│                 ↑ all three spawned in parallel               │
│  Turn 2 ── tool_result × 3 ───────────────────────────────────┘
│
│  Turn 3 ── end_turn ──────────────────────────────────────────
│  Main Agent synthesises → final Obsidian Markdown
│
└── writes: obsidian_vault/experiments/conditioning_comparison_report.md
```

Each sub-agent receives the raw metrics and caption samples for **one** experiment,
returns a structured JSON analysis, and exits. The main agent never reads raw log files —
only the sub-agent summaries — so its context stays small.

Run only the report (after training is already done):

```bash
export ANTHROPIC_API_KEY="sk-ant-..."
python scripts/orchestrator.py

# Analyze specific experiments only
python scripts/orchestrator.py --only prefix cross_attn
```

---

### Individual Training Commands

```bash
python train.py --config config/default.yaml    # prefix (baseline)
python train.py --config config/cross_attn.yaml # cross-attention
python train.py --config config/adaLN.yaml      # adaLN

# Resume from checkpoint
python train.py --config config/cross_attn.yaml --resume exp/llm/cross_attn/last.ckpt
```

### Inference

```bash
python infer.py \
  --ckpt_path exp/llm/default/last.ckpt \
  --ckpt_config_path exp/llm/default/config.yaml \
  --audio_path data/audio/93/945193.mp3 \
  --input_text "Describe the song in detail."
```

### Monitor results

```bash
tensorboard --logdir ./exp/llm/   # overlay val_loss curves for all three
/results                           # Claude Code: side-by-side table + captions
/status                            # Claude Code: which runs are active
```

### Outputs per run

```
exp/llm/{method}/
├── config.yaml            # frozen config snapshot
├── last.ckpt
├── {epoch}-{step}-{val:.2f}.ckpt
├── mlp_weights.pth        # adapter weights only
└── monitor/{step}.json    # generated caption sample at each val epoch
```

---

## Part 3 — Extending to Other Music LLM Research

| Research direction | What to change |
|--------------------|---------------|
| **New conditioning method** | `mllm/modules/conditioning/`, hook in `trainer.py`, new config |
| **New audio encoder** | `mllm/modules/audio_encoder/`, adjust `adapter_config.i_dim` |
| **New adapter** | `mllm/modules/adapter/` |
| **New LLM** | `model_path` in config, adjust `adapter_config.o_dim` |
| **New task (QA, tagging)** | Dataset + instruction format; swap loss if non-captioning |

### General recipe

```
1. cp config/default.yaml config/my_exp.yaml
2. Set model_name          → unique (controls exp/llm/{name}/ output dir)
3. Set conditioning_type   → prefix / cross_attn / adaLN
4. Point data_dir          → your dataset directory
5. Adjust adapter_config   → match encoder output dim + LLM hidden size
6. Add to sweep.config.yaml → experiments list
7. bash scripts/run_sweep.sh   (single GPU)
   or parallel launch + orchestrator.py  (multi-GPU)
```

See [`how_to_setup/04-extending-to-new-research.md`](how_to_setup/04-extending-to-new-research.md)
for detailed walkthroughs: MusicQA, tagging, CLAP encoder, larger LLMs.

---

## Project Layout

```
music-llm-claude-lightning-slack-obsidian/
├── train.py                           # Training entry point
├── infer.py                           # Single-file inference
├── sweep.config.yaml                  # Experiment manifest (read by both sweep scripts)
├── config/
│   ├── default.yaml                   # prefix baseline   (steps: 1000)
│   ├── cross_attn.yaml                # cross-attention   (steps: 1000)
│   └── adaLN.yaml                     # adaLN             (steps: 1000)
├── scripts/
│   ├── run_sweep.sh                   # ← Single-GPU: sequential sweep + report
│   ├── orchestrator.py                # ← Multi-GPU: multi-agent report (Claude API)
│   ├── generate_report.py             # Static fallback report (no API key needed)
│   ├── fetch_data.sh                  # Download Song Describer
│   ├── setup_env.sh                   # Export SLACK / OBSIDIAN / ANTHROPIC env vars
│   └── test_integrations.py           # Smoke test Slack + Obsidian
├── mllm/
│   ├── models/
│   │   ├── trainer.py                 # LMTrainingWrapper — all 3 conditioning paths
│   │   ├── model_setup.py             # LLM + tokenizer init
│   │   └── data/
│   │       ├── pt_dataset.py          # AudioTextDataset
│   │       └── pl_modules.py          # AudioTextDataModule
│   ├── modules/
│   │   ├── audio_encoder/             # mel_spec.py, clap.py
│   │   ├── adapter/                   # linear.py, mlp.py, q_former.py
│   │   └── conditioning/              # cross_attn.py, adaLN.py
│   └── callbacks/
│       ├── slack_callback.py          # SlackNotificationCallback
│       └── obsidian_callback.py       # ObsidianLogCallback
├── how_to_setup/
│   ├── 00-project-overview.md
│   ├── 01-environment-setup.md
│   ├── 02-conditioning-comparison.md
│   ├── 03-monitoring.md
│   ├── 04-extending-to-new-research.md
│   ├── 05-hooks-harness.md
│   ├── 06-full-workflow.md
│   └── 07-multiagent-orchestration.md # ← Multi-agent pattern explained
└── CLAUDE.md                          # Claude Code context (auto-loaded)
```

---

## Key Configuration Parameters

```yaml
model_name: default            # unique name — controls output directory
conditioning_type: prefix      # prefix | cross_attn | adaLN
model_path: Qwen/Qwen3-0.6B
audio_encoder_type: mel_spec   # mel_spec | clap
adapter_type: mlp              # linear | mlp | q_former
adapter_config:
  i_dim: 128                   # encoder output dim
  o_dim: 1024                  # LLM hidden size
apply_lora: True
lora_rank: 128
steps: 1000
batch_size: 4
lr: 5e-5
precision: "bf16-mixed"        # or "32" for debugging
activation_checkpointing: True
```

---

## Metrics

| Metric | Where | Description |
|--------|-------|-------------|
| `train_loss` | TensorBoard, Slack | Cross-entropy per step |
| `val_loss` | TensorBoard, Slack, Obsidian | Cross-entropy on validation split |
| `mean_val_loss` | TensorBoard | Epoch average |
| `learning_rate` | TensorBoard | LR schedule |

---

## Step-by-Step Guide

| # | Guide | Contents |
|---|-------|----------|
| 01 | [Extending to New Research](how_to_setup/01-extending-to-new-research.md) | QA, tagging, new encoders, new LLMs |
| 02 | [Hooks & Harness](how_to_setup/02-hooks-harness.md) | Claude Code hooks, automation |
| 03 | [Full Workflow](how_to_setup/03-full-workflow.md) | End-to-end reference |
| 04 | [Multi-Agent Orchestration](how_to_setup/04-multiagent-orchestration.md) | Shell, Monitor, sub-agent pattern |
