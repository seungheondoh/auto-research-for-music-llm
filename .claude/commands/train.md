# /train — Start a Training Run

Start a music LLM training run with optional config overrides.

## Usage

```
/train [config=config/default.yaml] [gpu=0] [resume=path/to/ckpt]
```

## Steps

1. Check that the dataset exists at `./data/json/` and `./data/audio/`
2. Verify environment variables (`SLACK_WEBHOOK_URL`, `OBSIDIAN_VAULT_PATH`)
3. Run training with the specified config
4. Show the Obsidian note path and TensorBoard command after launch

## What to do

When the user runs `/train`:
- Ask for the config file path if not specified (default: `config/default.yaml`)
- Ask for GPU IDs if not specified
- Check that `./data` directory has content, warn if empty
- Show the full command that will be run
- After confirming, execute:

```bash
export SLACK_WEBHOOK_URL="${SLACK_WEBHOOK_URL:-}"
export OBSIDIAN_VAULT_PATH="${OBSIDIAN_VAULT_PATH:-./obsidian_vault}"
python train.py --config $CONFIG --gpu $GPU
```

- Print the monitoring URLs:
  - TensorBoard: `tensorboard --logdir ./exp/llm/`
  - Obsidian note: `$OBSIDIAN_VAULT_PATH/experiments/$MODEL_NAME.md`
