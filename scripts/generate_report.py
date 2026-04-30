"""
Generate a comparative Obsidian report from completed sweep experiments.

Reads:
  - sweep.config.yaml          — experiment definitions
  - exp/llm/{id}/config.yaml   — frozen config snapshot per run
  - obsidian_vault/experiments/{id}.md  — per-experiment Obsidian notes (metric tables)
  - exp/llm/{id}/monitor/*.json — generated caption samples

Writes:
  - obsidian_vault/experiments/{report_note}.md
"""

import os
import re
import json
import yaml
import datetime
import subprocess
from pathlib import Path


# ── Paths ─────────────────────────────────────────────────────────────────────

ROOT = Path(__file__).parent.parent
SWEEP_CFG_PATH = ROOT / "sweep.config.yaml"
EXP_BASE = ROOT / "exp" / "llm"


# ── Loaders ───────────────────────────────────────────────────────────────────

def load_sweep_config():
    with open(SWEEP_CFG_PATH) as f:
        return yaml.safe_load(f)


def get_model_name(exp: dict) -> str:
    """Read model_name from the experiment's config file (may differ from sweep id)."""
    config_path = ROOT / exp["config"]
    if config_path.exists():
        with open(config_path) as f:
            cfg = yaml.safe_load(f)
        return cfg.get("model_name", exp["id"])
    return exp["id"]


def parse_obsidian_metrics(note_path: Path) -> list[dict]:
    """Extract metric rows from the Training Metrics table in an Obsidian note."""
    if not note_path.exists():
        return []
    content = note_path.read_text()
    rows = []
    in_table = False
    for line in content.splitlines():
        if "| Epoch | Step | Train Loss | Val Loss | LR |" in line:
            in_table = True
            continue
        if in_table and line.startswith("|") and "---" not in line:
            parts = [p.strip() for p in line.split("|")[1:-1]]
            if len(parts) >= 4:
                try:
                    rows.append({
                        "epoch":       int(parts[0]),
                        "step":        int(parts[1]),
                        "train_loss":  float(parts[2]),
                        "val_loss":    float(parts[3]),
                        "lr":          parts[4] if len(parts) > 4 else "",
                    })
                except ValueError:
                    pass
        elif in_table and not line.startswith("|"):
            in_table = False
    return rows


def load_monitor_samples(exp_id: str, n: int = 3) -> list[dict]:
    """Return the last N generated caption samples."""
    monitor_dir = EXP_BASE / exp_id / "monitor"
    if not monitor_dir.exists():
        return []
    files = sorted(monitor_dir.glob("*.json"), key=lambda p: int(p.stem))
    samples = []
    for fp in files[-n:]:
        data = json.loads(fp.read_text())
        samples.append({"step": int(fp.stem), "output": data.get("output", "")})
    return samples


def load_exp_status(exp_id: str, vault_path: Path) -> str:
    """Read status from YAML frontmatter of the experiment note."""
    note = vault_path / "experiments" / f"{exp_id}.md"
    if not note.exists():
        return "not_started"
    for line in note.read_text().splitlines():
        m = re.match(r"^status:\s*(\w+)", line)
        if m:
            return m.group(1)
    return "unknown"


# ── ASCII chart ───────────────────────────────────────────────────────────────

def ascii_chart(values: list[float], label: str = "", width: int = 44, height: int = 6) -> str:
    if not values:
        return f"{label}: no data"
    min_v, max_v = min(values), max(values)
    span = max_v - min_v or 1e-9
    cols = min(len(values), width)
    step = max(1, len(values) // cols)
    sampled = values[::step][:cols]

    rows = []
    for h in range(height, 0, -1):
        threshold = min_v + span * (h / height)
        row = "".join("█" if v >= threshold else " " for v in sampled)
        y_lbl = f"{threshold:.4f}" if h in (height, 1) else "        "
        prefix = f"{label:<12}" if h == height else " " * 12
        rows.append(f"{prefix} {y_lbl} |{row}|")
    rows.append(f"{' ' * 22}└{'─' * cols}┘")
    rows.append(f"{' ' * 23}step 1{' ' * max(0, cols - 10)}step {len(values)}")
    return "\n".join(rows)


# ── Report generator ──────────────────────────────────────────────────────────

def generate_report(sweep_cfg: dict, results: dict, vault_path: Path) -> str:
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    steps = sweep_cfg["steps"]

    # ── Find best method ──
    best_id, best_val = None, float("inf")
    for exp_id, data in results.items():
        if data["metrics"]:
            v = min(r["val_loss"] for r in data["metrics"])
            if v < best_val:
                best_val, best_id = v, exp_id

    lines = [
        "---",
        "tags: [ml, music-llm, ablation, report]",
        "status: completed",
        f"experiment: {sweep_cfg['name']}",
        f"date: {now}",
        f"steps: {steps}",
        f"best_method: {best_id or 'N/A'}",
        f"best_val_loss: {best_val:.4f}" if best_id else "best_val_loss: N/A",
        "---",
        "",
        f"# Conditioning Method Comparison — Final Report",
        "",
        f"> **Generated:** `{now}`  |  **Steps per run:** {steps:,}  |  **Dataset:** Song Describer",
        "",
    ]

    # ── Research question ──
    lines += [
        "## Research Question",
        "",
        "Does the audio conditioning strategy significantly affect music captioning quality when the backbone (Qwen3-0.6B + LoRA + MLP adapter) is held constant?",
        "",
    ]

    # ── Setup table ──
    lines += [
        "## Experimental Setup",
        "",
        "| Component | Value |",
        "|-----------|-------|",
        "| Base LLM | Qwen/Qwen3-0.6B |",
        "| Audio Encoder | Mel-Spectrogram (128 mel bins, 44.1 kHz, 10 s clips) |",
        "| Adapter | MLP (128 → 1024) |",
        "| LoRA | rank = 128, targets = q/k/v/o_proj |",
        f"| Training Steps | {steps:,} |",
        "| Optimizer | AdamW (lr=5e-5, β=(0.9, 0.99), fused) |",
        "| Scheduler | Cosine Decay |",
        "| Dataset | Song Describer — train 1,000 / val ~106 |",
        "| Batch Size | 4 |",
        "",
    ]

    # ── Method descriptions ──
    lines += [
        "## Conditioning Methods",
        "",
        "| Method | Audio Injection Point | Extra Trainable Params |",
        "|--------|----------------------|------------------------|",
        "| `prefix` | Prepend audio tokens to text token sequence | none |",
        "| `cross_attn` | Per-layer cross-attention (text→audio KV) | CrossAttentionLayer × 28 |",
        "| `adaLN` | Mean-pooled vector modulates each RMSNorm (scale + shift) | AdaLNLayer × 28 |",
        "",
    ]

    # ── Results summary table ──
    lines += [
        "## Results Summary",
        "",
        "| Method | Best Val Loss | Final Val Loss | Final Train Loss | Status |",
        "|--------|-------------|---------------|-----------------|--------|",
    ]
    for exp_id, data in results.items():
        m = data["metrics"]
        status = data["status"]
        if m:
            best  = min(r["val_loss"] for r in m)
            fval  = m[-1]["val_loss"]
            ftrain = m[-1]["train_loss"]
            marker = " ⬅ best" if exp_id == best_id else ""
            lines.append(f"| `{exp_id}` | **{best:.4f}**{marker} | {fval:.4f} | {ftrain:.4f} | {status} |")
        else:
            lines.append(f"| `{exp_id}` | — | — | — | {status} |")
    lines += [""]

    # ── Per-experiment metric tables ──
    lines += ["## Per-Experiment Metrics", ""]
    for exp_id, data in results.items():
        m = data["metrics"]
        lines += [f"### {exp_id}", ""]
        if not m:
            lines += ["> No metrics recorded yet.", ""]
            continue
        lines += [
            "| Epoch | Step | Train Loss | Val Loss | LR |",
            "|-------|------|-----------|---------|-----|",
        ]
        for row in m:
            lines.append(
                f"| {row['epoch']} | {row['step']} | {row['train_loss']:.4f} | {row['val_loss']:.4f} | {row['lr']} |"
            )
        lines += [""]

    # ── ASCII loss curves ──
    lines += ["## Validation Loss Curves", "", "```"]
    for exp_id, data in results.items():
        m = data["metrics"]
        if m:
            vals = [r["val_loss"] for r in m]
            lines.append(ascii_chart(vals, label=exp_id))
            lines.append("")
    lines += ["```", ""]

    # ── Generated captions ──
    lines += ["## Generated Caption Samples", ""]
    for exp_id, data in results.items():
        samples = data["samples"]
        lines += [f"### {exp_id}", ""]
        if not samples:
            lines += ["> No caption samples available.", ""]
            continue
        for s in samples:
            lines += [
                f"**Step {s['step']}:**",
                "",
                f"> {s['output']}",
                "",
            ]

    # ── Analysis ──
    lines += ["## Analysis", ""]

    if best_id:
        lines += [
            f"**Winning method at {steps:,} steps:** `{best_id}` (val_loss = {best_val:.4f})",
            "",
        ]

    lines += [
        "### Method-by-Method Notes",
        "",
        "**prefix** — Zero extra parameters beyond the shared adapter + LoRA. The LLM self-attention",
        "must learn to attend selectively to audio tokens interspersed with text tokens. At short",
        "training budgets this is often competitive because there is no extra module to initialise.",
        "",
        "**cross_attn** — Adds a full cross-attention layer at every decoder layer. This gives the",
        "model the most expressive temporal alignment between audio frames and generated tokens.",
        "The additional initialisation cost may mean it needs more steps to converge than prefix.",
        "",
        "**adaLN** — Uses only a mean-pooled global audio vector; temporal detail is discarded at",
        "the pooling step. The modulation is lightweight and acts on normalisation rather than",
        "attention, making it the lowest-overhead non-trivial conditioning method.",
        "",
        "### Caveats",
        "",
        f"- All results are from only {steps:,} training steps — early-stage dynamics may not predict",
        "  final-convergence rankings. Repeat at 10 k–50 k steps for a definitive conclusion.",
        "- The Song Describer validation set is small (~106 samples). Val loss variance may be high.",
        "- Caption quality is assessed qualitatively here. Automatic metrics (METEOR, BERTScore)",
        "  are needed for robust comparison.",
        "",
    ]

    # ── Conclusions table ──
    lines += [
        "## Conclusions",
        "",
        "| Method | Complexity | Val Loss | Verdict |",
        "|--------|-----------|----------|---------|",
    ]
    complexity_map = {"prefix": "Low", "cross_attn": "High", "adaLN": "Medium"}
    for exp_id, data in results.items():
        m = data["metrics"]
        c = complexity_map.get(exp_id, "?")
        if m:
            v = min(r["val_loss"] for r in m)
            if exp_id == best_id:
                verdict = "**Best at this budget — scale up**"
            elif v < best_val + 0.1:
                verdict = "Competitive — worth scaling"
            else:
                verdict = "Lower priority at this budget"
            lines.append(f"| `{exp_id}` | {c} | {v:.4f} | {verdict} |")
        else:
            lines.append(f"| `{exp_id}` | {c} | — | incomplete |")
    lines += [""]

    # ── Next steps ──
    lines += [
        "## Next Steps",
        "",
        "- [ ] Scale best method (`" + (best_id or "?") + "`) to 10 k steps",
        "- [ ] Evaluate with METEOR, ROUGE-L, BERTScore on full validation set",
        "- [ ] Ablate LoRA rank (64, 128, 256) with the winning conditioning method",
        "- [ ] Replace Mel-Spec encoder with CLAP for richer semantic features",
        "- [ ] Test prompt variants: genre-specific instructions vs. open-ended captioning",
        "",
        "---",
        "",
        "## Linked Notes",
        "",
    ]
    for exp_id in results:
        lines.append(f"- [[{exp_id}]]")
    lines += [
        "",
        "```dataview",
        "TABLE status, best_val_loss, started",
        "FROM \"experiments\"",
        "WHERE file.name != \"" + sweep_cfg["report"]["output_note"] + "\"",
        "SORT best_val_loss ASC",
        "```",
        "",
    ]

    return "\n".join(lines)


# ── Git push ──────────────────────────────────────────────────────────────────

def git_push(vault_path: Path, note_path: Path):
    try:
        subprocess.run(["git", "-C", str(vault_path), "add", str(note_path.resolve())],
                       check=True, capture_output=True)
        result = subprocess.run(["git", "-C", str(vault_path), "diff", "--cached", "--quiet"],
                                capture_output=True)
        if result.returncode != 0:
            now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            subprocess.run(
                ["git", "-C", str(vault_path), "commit", "-m",
                 f"[report] conditioning_comparison — {now}"],
                check=True, capture_output=True,
            )
            subprocess.run(["git", "-C", str(vault_path), "push"],
                           check=True, capture_output=True)
            print("[generate_report] Obsidian note pushed to git.")
    except subprocess.CalledProcessError as e:
        print(f"[generate_report] git push failed: {e.stderr.decode()[:200]}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    sweep_cfg = load_sweep_config()
    vault_path = Path(sweep_cfg["report"]["vault_path"])
    n_samples  = sweep_cfg["report"].get("num_caption_samples", 3)

    print(f"[generate_report] Reading results for sweep: {sweep_cfg['name']}")

    results = {}
    for exp in sweep_cfg["experiments"]:
        exp_id = exp["id"]
        model_name = get_model_name(exp)
        note_path = vault_path / "experiments" / f"{model_name}.md"

        metrics = parse_obsidian_metrics(note_path)
        samples = load_monitor_samples(model_name, n=n_samples)
        status  = load_exp_status(model_name, vault_path)

        results[exp_id] = {
            "metrics": metrics,
            "samples": samples,
            "status":  status,
            "config":  exp,
        }
        n_m = len(metrics)
        n_s = len(samples)
        print(f"  {exp_id}: {n_m} metric rows, {n_s} caption samples, status={status}")

    report_md = generate_report(sweep_cfg, results, vault_path)

    out_note = vault_path / "experiments" / f"{sweep_cfg['report']['output_note']}.md"
    os.makedirs(out_note.parent, exist_ok=True)
    out_note.write_text(report_md)
    print(f"[generate_report] Report written → {out_note}")

    git_push(vault_path, out_note)


if __name__ == "__main__":
    main()
