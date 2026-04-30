"""
Obsidian vault logging callback for PyTorch Lightning training.
Creates and updates a structured Markdown research note in your Obsidian vault.

Note structure:
    {OBSIDIAN_VAULT_PATH}/experiments/{experiment_name}.md

Usage:
    Set environment variable OBSIDIAN_VAULT_PATH to your vault directory.
    The callback is registered in config/default.yaml under lightning.callbacks.
"""
import os
import json
import datetime
import subprocess
import pytorch_lightning as pl
from pytorch_lightning.callbacks import Callback


class ObsidianLogCallback(Callback):
    """
    Writes a live-updating Markdown experiment note to an Obsidian vault.

    The note contains:
        - YAML frontmatter (tags, status, dates)
        - Model / training configuration table
        - Live metric log table (step | train_loss | val_loss | lr)
        - Generated caption samples per epoch
    """

    def __init__(self, vault_path: str = None, experiment_name: str = "default",
                 log_every_n_epochs: int = 1):
        """
        Args:
            vault_path: Absolute path to Obsidian vault root.
                        Falls back to OBSIDIAN_VAULT_PATH env var if None.
            experiment_name: Used as the note filename and title.
            log_every_n_epochs: Write metrics every N validation epochs.
        """
        super().__init__()
        self.vault_path = vault_path or os.environ.get("OBSIDIAN_VAULT_PATH", "/workspace/obsidian-sync")
        self.experiment_name = experiment_name
        self.log_every_n_epochs = log_every_n_epochs
        self._note_path = os.path.join(self.vault_path, "experiments", f"{experiment_name}.md")
        self._metric_rows: list[dict] = []
        self._samples: list[dict] = []
        self._epoch_count = 0
        self._config_snapshot: dict = {}
        self._start_time: str = ""
        self._analysis_text: str = ""

    def on_train_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        os.makedirs(os.path.dirname(self._note_path), exist_ok=True)
        self._start_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cfg = pl_module.model_config
        self._config_snapshot = {
            "model_path": cfg.model_path,
            "audio_encoder": cfg.audio_encoder_type,
            "adapter": cfg.adapter_type,
            "conditioning_type": getattr(cfg, "conditioning_type", "prefix"),
            "lora_rank": cfg.lora_rank,
            "precision": cfg.precision,
            "max_steps": trainer.max_steps,
            "batch_size": trainer.datamodule.hparams.get("batch_size", "?") if hasattr(trainer, "datamodule") and trainer.datamodule else "?",
        }
        self._write_note(status="running")

    def on_validation_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        self._epoch_count += 1
        if self._epoch_count % self.log_every_n_epochs != 0:
            return

        metrics = trainer.callback_metrics
        row = {
            "epoch": self._epoch_count,
            "step": trainer.global_step,
            "train_loss": f"{float(metrics.get('train_loss', -1)):.4f}",
            "val_loss": f"{float(metrics.get('val_loss', -1)):.4f}",
            "lr": f"{float(metrics.get('lr-AdamW', metrics.get('learning_rate', -1))):.2e}",
        }
        self._metric_rows.append(row)

        sample_text = self._load_latest_sample(pl_module.expdir, trainer.global_step)
        if sample_text:
            self._samples.append({"epoch": self._epoch_count, "step": trainer.global_step, "text": sample_text})

        self._write_note(status="running")

    def on_train_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        self._write_note(status="completed")

    def on_exception(self, trainer: pl.Trainer, pl_module: pl.LightningModule, exception: Exception) -> None:
        self._write_note(status="failed", error=str(exception))

    def _write_note(self, status: str = "running", error: str = "") -> None:
        now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        best_val = min((r["val_loss"] for r in self._metric_rows), default="N/A")

        lines = [
            "---",
            f"tags: [ml, music-llm, experiment]",
            f"status: {status}",
            f"experiment: {self.experiment_name}",
            f"started: {self._start_time}",
            f"updated: {now}",
            f"best_val_loss: {best_val}",
            "---",
            "",
            f"# Experiment: {self.experiment_name}",
            "",
            f"> Status: **{status.upper()}** | Started: `{self._start_time}` | Updated: `{now}`",
            "",
            "## Model Configuration",
            "",
            "| Parameter | Value |",
            "|-----------|-------|",
        ]
        for k, v in self._config_snapshot.items():
            lines.append(f"| `{k}` | `{v}` |")

        lines += [
            "",
            "## Training Metrics",
            "",
            "| Epoch | Step | Train Loss | Val Loss | LR |",
            "|-------|------|-----------|---------|-----|",
        ]
        for row in self._metric_rows:
            lines.append(
                f"| {row['epoch']} | {row['step']} | {row['train_loss']} | {row['val_loss']} | {row['lr']} |"
            )

        if self._metric_rows:
            val_losses = [float(r["val_loss"]) for r in self._metric_rows]
            train_losses = [float(r["train_loss"]) for r in self._metric_rows]
            lines += [
                "",
                "## Loss Trend (ASCII)",
                "",
                "```",
                _ascii_chart(val_losses, label="val_loss ", width=50),
                _ascii_chart(train_losses, label="train_loss", width=50),
                "```",
            ]

        if self._samples:
            lines += [
                "",
                "## Generated Captions",
                "",
            ]
            for s in self._samples[-10:]:  # keep last 10
                lines += [
                    f"### Epoch {s['epoch']} (step {s['step']})",
                    "",
                    f"> {s['text']}",
                    "",
                ]

        if error:
            lines += [
                "",
                "## Error",
                "",
                f"```",
                error[:1000],
                "```",
            ]

        with open(self._note_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))

        self._git_push(status)

    def _git_push(self, status: str) -> None:
        try:
            repo = self.vault_path
            now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            msg = f"[{self.experiment_name}] {status} — {now}"
            subprocess.run(["git", "-C", repo, "add", os.path.abspath(self._note_path)], check=True, capture_output=True)
            result = subprocess.run(["git", "-C", repo, "diff", "--cached", "--quiet"], capture_output=True)
            if result.returncode != 0:  # there are staged changes
                subprocess.run(["git", "-C", repo, "commit", "-m", msg], check=True, capture_output=True)
                subprocess.run(["git", "-C", repo, "push"], check=True, capture_output=True)
        except subprocess.CalledProcessError as e:
            print(f"[ObsidianCallback] git push failed: {e.stderr.decode()[:200]}")

    def _load_latest_sample(self, expdir: str, step: int) -> str:
        monitor_path = os.path.join(expdir, "monitor", f"{step}.json")
        if os.path.exists(monitor_path):
            with open(monitor_path) as f:
                data = json.load(f)
            return data.get("output", "")
        return ""


def _ascii_chart(values: list[float], label: str = "", width: int = 50, height: int = 8) -> str:
    if not values:
        return ""
    min_v, max_v = min(values), max(values)
    span = max_v - min_v or 1e-9
    cols = min(len(values), width)
    # downsample
    step = max(1, len(values) // cols)
    sampled = values[::step][:cols]

    rows = []
    for h in range(height, 0, -1):
        threshold = min_v + span * (h / height)
        row = ""
        for v in sampled:
            row += "█" if v >= threshold else " "
        y_label = f"{threshold:.3f}" if h in (height, 1) else "       "
        rows.append(f"{label if h == height else ' ' * len(label)} {y_label} |{row}|")
    rows.append(f"{' ' * (len(label) + 9)} └{'─' * cols}┘")
    rows.append(f"{' ' * (len(label) + 10)}step 1{' ' * (cols - 10)}step {len(values)}")
    return "\n".join(rows)
