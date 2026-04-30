# Step 06: Full Workflow Reference

End-to-end walkthrough from a fresh clone to a completed conditioning comparison experiment.

---

## System Diagram

```
┌──────────────────────────────────────────────────────────┐
│                    Claude Code Session                    │
│   CLAUDE.md auto-loaded (project context)                │
│   .claude/commands/ registered (/train /status /results) │
│   .claude/settings.json hooks active                     │
└────────────────────────┬─────────────────────────────────┘
                         │
            /train  or  python train.py
                         │
                         ▼
┌──────────────────────────────────────────────────────────┐
│                      train.py                            │
│   Loads config YAML via OmegaConf                        │
│   Registers SlackNotificationCallback (if URL set)       │
│   Registers ObsidianLogCallback (always)                 │
│   Registers TensorBoardLogger + ModelCheckpoint          │
└────────────────────────┬─────────────────────────────────┘
                         │
                         ▼
┌──────────────────────────────────────────────────────────┐
│                 PyTorch Lightning Trainer                 │
│                                                          │
│   on_train_start                                         │
│     → Slack: experiment config summary                   │
│     → Obsidian: note created (status: running)           │
│                                                          │
│   training_step (every batch)                            │
│     → TensorBoard: train_loss                            │
│                                                          │
│   on_validation_epoch_end                                │
│     → TensorBoard: val_loss, mean_val_loss, lr           │
│     → Slack: val metrics + sample caption                │
│     → Obsidian: metrics row appended                     │
│     → exp/llm/{name}/monitor/{step}.json saved           │
│                                                          │
│   on_train_end                                           │
│     → Slack: completion summary                          │
│     → Obsidian: status: completed                        │
│     → exp/llm/{name}/last.ckpt saved                     │
└────────────────────────┬─────────────────────────────────┘
                         │
          ┌──────────────┴──────────────┐
          ▼                             ▼
   Slack channel                  Obsidian vault
   real-time notifications        experiments/{name}.md
          │                             │
          ▼                             ▼
   Mobile / desktop alerts        Dataview query for comparison
```

---

## Quick Start (from scratch)

```bash
# 1. Clone and enter the repo
git clone <repo-url> && cd music-llm-claude-lightning-slack-obsidian

# 2. Environment
uv venv .venv && source .venv/bin/activate
uv add torch torchvision torchaudio lightning requests
uv pip install -e .

# 3. Data
bash scripts/fetch_data.sh
python mllm/preprocessing/song_describer.py

# 4. (Optional) Integrations
export SLACK_WEBHOOK_URL="https://hooks.slack.com/services/..."
export OBSIDIAN_VAULT_PATH="/path/to/vault"

# 5. Run all three conditioning experiments
bash scripts/run_experiments.sh

# 6. Compare
tensorboard --logdir ./exp/llm/
```

---

## Per-Command Reference

| Goal | Command |
|------|---------|
| Train prefix (baseline) | `python train.py --config config/default.yaml` |
| Train cross-attention | `python train.py --config config/cross_attn.yaml` |
| Train adaLN | `python train.py --config config/adaLN.yaml` |
| Resume any run | `python train.py --config config/X.yaml --resume exp/llm/X/last.ckpt` |
| Single-file inference | `python infer.py --ckpt_path exp/llm/default/last.ckpt --ckpt_config_path exp/llm/default/config.yaml --audio_path ./data/audio/93/945193.mp3` |
| TensorBoard | `tensorboard --logdir ./exp/llm/` |
| Latest caption | `ls -t exp/llm/default/monitor/*.json \| head -1 \| xargs cat` |
| Slack test | `curl -X POST "$SLACK_WEBHOOK_URL" -H 'Content-type: application/json' --data '{"text":"test"}'` |
| Check Obsidian note | `cat ./obsidian_vault/experiments/default.md` |
| Claude: status | `/status` |
| Claude: results | `/results` |

---

## Output Layout

```
exp/llm/
├── default/              # prefix conditioning
│   ├── config.yaml       # frozen config snapshot
│   ├── last.ckpt
│   ├── {epoch}-{step}-{val:.2f}.ckpt
│   ├── mlp_weights.pth   # adapter only
│   └── monitor/
│       └── {step}.json
├── cross_attn/
└── adaLN/

obsidian_vault/
└── experiments/
    ├── default.md
    ├── cross_attn.md
    └── adaLN.md
```

---

## .gitignore

```
obsidian_vault/
.claude/settings.local.json
.env
__pycache__/
*.pyc
.venv/
exp/
cache/
data/
```

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| Slack silent | `echo $SLACK_WEBHOOK_URL` must be non-empty; test with curl |
| Obsidian note not created | `echo $OBSIDIAN_VAULT_PATH`; directory must be writable |
| Hook not firing | `jq . .claude/settings.json` to validate JSON; restart Claude Code |
| OOM on GPU | Set `precision: "bf16-mixed"` and lower `batch_size` |
| `import mllm` fails | `pip install -e .` inside the activated venv |

---

## Obsidian Dataview (bonus)

After installing the Dataview plugin in Obsidian:

```dataview
TABLE status, best_val_loss, started, updated
FROM "experiments"
WHERE status != "failed"
SORT best_val_loss ASC
```

---

## Next Directions

- **New conditioning method** → see `readme.md` (Conditioning Method Comparison section)
- **New task (QA, tagging)** → see `how_to_setup/01-extending-to-new-research.md`
- **New audio encoder** → `mllm/modules/audio_encoder/` + update `__init__.py`
- **WandB integration** → add `mllm/callbacks/wandb_callback.py`
- **Hyperparameter search** → Optuna + multiple config variants
