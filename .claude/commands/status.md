# /status — Check Training Status

Show the current state of a training run: latest metrics, generated captions, checkpoint info.

## What to do

When the user runs `/status`:

1. Find the latest experiment directory under `./exp/llm/`
2. Read the latest monitor JSON files from `./exp/llm/{model_name}/monitor/`
3. Check checkpoint modification times
4. Read the Obsidian note if it exists

Show a summary table:

```
Experiment : {model_name}
Last step  : {step from latest monitor file}
Latest val_loss : {from Obsidian note or TensorBoard event file}
Latest caption  : {text from latest monitor/{step}.json}
Checkpoint : {mtime of last.ckpt}
Obsidian   : {path to .md note}
```

## Commands to run

```bash
# Find latest experiment
ls -lt ./exp/llm/ | head -5

# Find latest monitor output
ls -t ./exp/llm/*/monitor/*.json | head -1 | xargs cat

# Check checkpoint
ls -lh ./exp/llm/*/last.ckpt 2>/dev/null
```
