# Music LLM — Claude Code Guide

## Research Goal

A comparative study of how **conditioning methods** affect performance in music captioning models.
Three conditioning strategies are compared using the same audio encoder and LoRA backbone,
making it straightforward to isolate the effect of each design choice.

## Conditioning Methods

| Method | Strategy | Core idea |
|--------|----------|-----------|
| **prefix** | Prepend audio tokens before text tokens | LLM self-attention processes audio directly |
| **cross_attn** | Add cross-attention at each decoder layer | Text hidden states attend to audio features |
| **adaLN** | Apply scale/shift after each RMSNorm | Global audio embedding modulates normalization |

### Architecture Flow

```
mel_spec encoder  →  [B, T, 128]
     ↓ MLP adapter
[B, T, 1024]
     ↓
┌────────────────────────────────────────────────┐
│ prefix    : [audio tokens | text tokens] → LLM │
│ cross_attn: text tokens → LLM + cross-attn hook│
│ adaLN     : text tokens → LLM + adaLN hook     │
└────────────────────────────────────────────────┘
     ↓ Qwen3-0.6B (LoRA r=128)
"A jazz piano piece with soft drums..."
```

### Trainable Parameters

| Method | Additional trainable parameters |
|--------|---------------------------------|
| prefix | adapter + LoRA |
| cross_attn | adapter + LoRA + CrossAttentionLayer × 28 |
| adaLN | adapter + LoRA + AdaLNLayer × 28 (2 linear layers per layer) |

## Project Layout

```
music-llm-claude-lightning-slack-obsidian/
├── train.py                        # Entry point
├── infer.py                        # Inference on a single audio file
├── config/
│   ├── default.yaml                # Prefix conditioning (baseline)
│   ├── cross_attn.yaml             # Cross-attention conditioning
│   └── adaLN.yaml                  # AdaLN conditioning
├── mllm/
│   ├── models/
│   │   ├── trainer.py              # LMTrainingWrapper (all 3 methods)
│   │   ├── model_setup.py          # LLM + tokenizer init
│   │   └── data/
│   │       ├── pt_dataset.py       # AudioTextDataset
│   │       └── pl_modules.py       # LightningDataModule
│   ├── modules/
│   │   ├── audio_encoder/          # mel_spec.py, clap.py
│   │   ├── adapter/                # linear.py, mlp.py, q_former.py
│   │   └── conditioning/           # cross_attn.py, adaLN.py
│   ├── callbacks/
│   │   ├── slack_callback.py       # SlackNotificationCallback
│   │   └── obsidian_callback.py    # ObsidianLogCallback
│   └── common_utils/
│       ├── audio_utils/audio_io.py
│       ├── scheduler.py            # LinearWarmupCosineDecay
│       └── config_utils.py         # instantiate_from_config
├── scripts/
│   ├── fetch_data.sh               # Download Song Describer dataset
│   ├── setup_env.sh                # Set SLACK_WEBHOOK_URL + OBSIDIAN_VAULT_PATH
│   ├── run_experiments.sh          # Run all 3 experiments sequentially
│   └── test_integrations.py        # Smoke test Slack/Obsidian connections
└── obsidian_vault/experiments/     # Auto-generated (gitignored)
```

## Common Commands

```bash
# 1. Configure environment (always run first)
source scripts/setup_env.sh

# 2. Run a single experiment
python train.py --config config/default.yaml       # prefix (baseline)
python train.py --config config/cross_attn.yaml    # cross-attention
python train.py --config config/adaLN.yaml         # adaLN

# 3. Run all comparison experiments sequentially
bash scripts/run_experiments.sh

# 4. Resume from checkpoint
python train.py --config config/default.yaml --resume ./exp/llm/default/last.ckpt

# 5. Inference
python infer.py \
  --ckpt_path ./exp/llm/prefix/last.ckpt \
  --ckpt_config_path ./exp/llm/prefix/config.yaml \
  --audio_path ./data/audio/93/945193.mp3

# 6. Compare results (TensorBoard)
tensorboard --logdir ./exp/llm/

# 7. Test Slack/Obsidian connections
python scripts/test_integrations.py
```

## Key Metrics

| Metric | Logged In | Description |
|--------|-----------|-------------|
| `train_loss` | TensorBoard, Slack | Cross-entropy per step |
| `val_loss` | TensorBoard, Slack, Obsidian | Cross-entropy on val split |
| `mean_val_loss` | TensorBoard | Epoch average |
| `learning_rate` | TensorBoard | LR schedule |

## Experiment Results

> Record results here after experiments complete.

| Method | val_loss | Notes |
|--------|----------|-------|
| prefix | - | baseline |
| cross_attn | - | - |
| adaLN | - | - |

## Outputs Per Run

```
exp/llm/{model_name}/
├── config.yaml              # Frozen config snapshot
├── last.ckpt                # Latest checkpoint
├── {epoch}-{step}-{val:.2f}.ckpt
├── mlp_weights.pth          # Adapter weights only
└── monitor/{step}.json      # Generated captions at each val epoch

obsidian_vault/experiments/{model_name}.md   # Live experiment note (→ GitHub sync)
```

## Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| `SLACK_WEBHOOK_URL` | Optional | Slack notifications (hardcoded in setup_env.sh) |
| `OBSIDIAN_VAULT_PATH` | Optional | `/workspace/obsidian-sync` (default in setup_env.sh) |
| `CUDA_VISIBLE_DEVICES` | Optional | GPU selection |

## Obsidian Sync

Experiment notes are auto-saved to `/workspace/obsidian-sync/experiments/` and pushed to GitHub.
Clone `https://github.com/seungheondoh/obsidian-sync` locally and use the Obsidian Git plugin for automatic pulls.

## Adding a New Conditioning Method

```bash
# 1. Write the new module
vi mllm/modules/conditioning/my_method.py

# 2. Add export to __init__.py
vi mllm/modules/conditioning/__init__.py

# 3. Register hook logic in trainer.py
vi mllm/models/trainer.py  # _register_conditioning_hooks()

# 4. Create a config file
cp config/default.yaml config/my_method.yaml
# → set conditioning_type: my_method, model_name: my_method

# 5. Add to run_experiments.sh
vi scripts/run_experiments.sh
```

## Custom Slash Commands

| Command | What it does |
|---------|-------------|
| `/train` | Start a training run |
| `/status` | Check current training status |
| `/results` | Show latest experiment metrics |

## Permissions (auto-edit settings)

File edits (Read/Edit/Write) and standard bash commands are allowed automatically.
Destructive commands such as `rm -rf`, `dd`, `mkfs` are denied.
Settings location: `.claude/settings.json`
