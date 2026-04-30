# /results — Show Experiment Results

Display a formatted summary of all completed or running experiments.

## What to do

When the user runs `/results`:

1. Scan all subdirectories under `./exp/llm/`
2. For each experiment, find:
   - The frozen `config.yaml` (model_name, adapter_type, lora_rank)
   - All monitor JSON files → extract the latest generated caption
   - The Obsidian note → extract best_val_loss from frontmatter
3. Display a comparison table

## Output format

```markdown
## Experiment Results

| Experiment | Adapter | LoRA r | Best Val Loss | Steps | Status |
|------------|---------|--------|--------------|-------|--------|
| default    | mlp     | 128    | 2.3412       | 1000  | done   |
| lora64     | mlp     | 64     | 2.5123       | 500   | running|

### Latest Generated Captions

**default** (step 1000):
> "A smooth jazz piano piece with a soft drumbeat..."

**lora64** (step 500):
> "Electronic music with a heavy bassline..."
```

## Commands to run

```bash
# List all experiments
for d in ./exp/llm/*/; do
  name=$(basename $d)
  ckpt=$(ls -t $d*.ckpt 2>/dev/null | head -1)
  latest_monitor=$(ls -t ${d}monitor/*.json 2>/dev/null | head -1)
  echo "=== $name ==="
  [ -f "$latest_monitor" ] && cat "$latest_monitor"
done

# Read Obsidian notes
ls ./obsidian_vault/experiments/*.md 2>/dev/null | xargs grep "best_val_loss" 2>/dev/null
```
