# Step 04: Extending to New Music LLM Research

This repository is designed as an autoresearch base.
The sections below show concrete patterns for adapting it to tasks beyond music captioning.

---

## What is fixed vs. what you change

| Component | Status | When to change it |
|-----------|--------|------------------|
| Audio Encoder | Frozen | Swap for a task-specific encoder (CLAP, EnCodec, etc.) |
| Adapter | Trainable | Change architecture or dimensions |
| LLM + LoRA | Partially trainable | Swap the base LLM; adjust LoRA rank |
| Conditioning type | Config-level | The key ablation axis — keep it switchable |
| Dataset | External | Replace `pt_dataset.py` for a new task |
| Loss function | In `trainer.py` | Change for classification, ranking, etc. |

---

## Example 1: Music Question Answering (MusicQA)

**Goal:** Given audio + a question, generate an answer.

**What changes:**

1. **Dataset** — each sample needs `{"audio_path": "...", "question": "...", "answer": "..."}`.
   Update `AudioTextDataset.build_input_output()` to format the question as the instruction
   and the answer as the target text.

2. **Config** — change `output_length` to match expected answer length (short answers → 64,
   free-form → 256).

3. **Evaluation** — add ROUGE/BLEU in `on_validation_epoch_end` alongside val_loss.

```yaml
# config/musicqa.yaml — only the changed lines
model_name: musicqa_prefix
model:
  params:
    model_config:
      conditioning_type: prefix    # or cross_attn / adaLN — run all three!
      output_length: 128
data:
  params:
    data_dir: ./data/musicqa       # your new dataset
```

---

## Example 2: Music Tagging (Multi-label Classification)

**Goal:** Predict a set of tags (genre, mood, instrument) from audio.

**What changes:**

1. **Loss** — swap cross-entropy for `BCEWithLogitsLoss`. Override `loss_fn()` in a
   subclass of `LMTrainingWrapper` or add a classification head on the audio embedding
   instead of using the LLM output.

2. **Output head** — attach a linear head to `z_audio.mean(dim=1)` (already computed
   for adaLN conditioning). No LLM decoder needed.

3. **Conditioning comparison** — even in a tagging setting, comparing how well each
   conditioning method's intermediate representations support linear probing is useful.

```python
# mllm/models/tagging_trainer.py (new file)
class MusicTaggingWrapper(LMTrainingWrapper):
    def __init__(self, *args, num_tags=183, **kwargs):
        super().__init__(*args, **kwargs)
        self.tag_head = nn.Linear(self.lm_hidden_size, num_tags)

    def forward_pass(self, batch):
        z = self.get_audio_embedding(batch["audio"].to(self.dtype))
        pooled = z.mean(dim=1)          # [B, D]
        logits = self.tag_head(pooled)  # [B, num_tags]
        return F.binary_cross_entropy_with_logits(logits, batch["tags"])
```

---

## Example 3: Swapping the Audio Encoder

**Goal:** Use CLAP instead of Mel-Spectrogram (or a custom encoder).

```bash
# config/clap_prefix.yaml
audio_encoder_type: clap   # mel_spec → clap
adapter_config:
  i_dim: 512   # CLAP output dimension (change to match your encoder)
  o_dim: 1024
```

To add a new encoder:

```python
# mllm/modules/audio_encoder/my_encoder.py
import torch.nn as nn

class MyEncoder(nn.Module):
    def get_local_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, samples]  →  returns [B, T, D]"""
        ...
```

```python
# mllm/modules/audio_encoder/__init__.py
from .my_encoder import MyEncoder

def load_audio_encoder(encoder_type: str):
    if encoder_type == "my_encoder":
        return MyEncoder()
    ...
```

Run the same three conditioning configs with your new encoder to get a clean comparison.

---

## Example 4: Swapping the Language Model

**Goal:** Use a different LLM (Llama-3.2-1B, Mistral-7B, etc.).

```yaml
# config/llama_prefix.yaml
model_type: llama
model_path: meta-llama/Llama-3.2-1B
adapter_config:
  i_dim: 128
  o_dim: 2048   # Llama-3.2-1B hidden size
```

Update `mllm/models/model_setup.py` to handle the new `model_type` string if the
tokenizer initialization differs (chat template, special tokens, etc.).

The conditioning hooks in `trainer.py` use `self.lm.model.layers` and `input_layernorm`/
`post_attention_layernorm` attribute names, which are standard across most decoder-only
models. Verify the layer names for your target model:

```python
from transformers import AutoModelForCausalLM
m = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.2-1B")
print(m.model.layers[0])   # check input_layernorm, post_attention_layernorm names
```

---

## Example 5: Multi-task Research (Captioning + Tagging + QA)

Run three independent experiments using the same `LMTrainingWrapper` but different:
- Dataset (`data_dir`)
- Instruction text (`input_text` in the JSON)
- `output_length`

Then compare whether a shared conditioning method (e.g., cross_attn) transfers across tasks
by evaluating each checkpoint on all three tasks.

---

## General Recipe for a New Experiment

```
1. Copy the closest config:  cp config/default.yaml config/my_exp.yaml
2. Set model_name           → exp/llm/my_exp/ (unique per run)
3. Set conditioning_type    → prefix / cross_attn / adaLN
4. Point data_dir           → your dataset
5. Adjust adapter_config    → match encoder output dim
6. Run:  python train.py --config config/my_exp.yaml
7. Compare in TensorBoard:  tensorboard --logdir ./exp/llm/
8. Use /results in Claude Code to summarize findings
```

---

## Checklist Before Starting a New Research Direction

- [ ] Does the audio encoder output `[B, T, D]`? (required by adapter and cross_attn)
- [ ] Does `adapter_config.i_dim` match the encoder output dimension?
- [ ] Does `adapter_config.o_dim` match the LLM hidden size?
- [ ] Is `model_name` unique for this run?
- [ ] Is the dataset split into train/val?
- [ ] Is the instruction text meaningful for the task?
- [ ] Are the three conditioning configs (prefix/cross_attn/adaLN) all set up?
