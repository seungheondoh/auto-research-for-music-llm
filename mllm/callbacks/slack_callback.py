"""
Slack Webhook notification callback for PyTorch Lightning training.
Sends training events (start, val metrics, generated samples, errors) to a Slack channel.

Usage:
    Set environment variable SLACK_WEBHOOK_URL before training.
    The callback is registered in config/default.yaml under lightning.callbacks.
"""
import os
import json
import datetime
import requests
import pytorch_lightning as pl
from pytorch_lightning.callbacks import Callback


def _post(webhook_url: str, payload: dict) -> None:
    try:
        resp = requests.post(webhook_url, json=payload, timeout=10)
        resp.raise_for_status()
    except Exception as e:
        print(f"[SlackCallback] Failed to send message: {e}")


class SlackNotificationCallback(Callback):
    """
    Sends training lifecycle events to a Slack channel via Incoming Webhook.

    Events sent:
        - on_train_start   : experiment config summary
        - on_validation_epoch_end : val_loss + generated caption sample
        - on_train_end     : final metrics summary
        - on_exception     : error traceback
    """

    def __init__(self, webhook_url: str = None, experiment_name: str = "default",
                 notify_every_n_epochs: int = 1):
        """
        Args:
            webhook_url: Slack Incoming Webhook URL.
                         Falls back to SLACK_WEBHOOK_URL env var if None.
            experiment_name: Name shown in all Slack messages.
            notify_every_n_epochs: Send val metrics every N epochs.
        """
        super().__init__()
        self.webhook_url = webhook_url or os.environ.get("SLACK_WEBHOOK_URL", "")
        self.experiment_name = experiment_name
        self.notify_every_n_epochs = notify_every_n_epochs
        self._epoch_count = 0
        self._start_time = None
        self._best_val_loss = float("inf")

    def _send(self, blocks: list) -> None:
        if not self.webhook_url:
            print("[SlackCallback] No webhook URL set — skipping notification.")
            return
        _post(self.webhook_url, {"blocks": blocks})

    def _header(self, emoji: str, text: str) -> dict:
        return {"type": "header", "text": {"type": "plain_text", "text": f"{emoji} {text}"}}

    def _section(self, text: str) -> dict:
        return {"type": "section", "text": {"type": "mrkdwn", "text": text}}

    def _divider(self) -> dict:
        return {"type": "divider"}

    def on_train_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        self._start_time = datetime.datetime.now()
        config = pl_module.model_config
        blocks = [
            self._header("rocket", f"Training Started — {self.experiment_name}"),
            self._section(
                f"*Model:* `{config.model_path}`\n"
                f"*Audio Encoder:* `{config.audio_encoder_type}`\n"
                f"*Adapter:* `{config.adapter_type}`  |  *LoRA rank:* `{config.lora_rank}`\n"
                f"*Precision:* `{config.precision}`\n"
                f"*Max steps:* `{trainer.max_steps}`\n"
                f"*Started at:* `{self._start_time.strftime('%Y-%m-%d %H:%M:%S')}`"
            ),
        ]
        self._send(blocks)

    def on_validation_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        self._epoch_count += 1
        if self._epoch_count % self.notify_every_n_epochs != 0:
            return

        metrics = trainer.callback_metrics
        val_loss = float(metrics.get("val_loss", -1))
        train_loss = float(metrics.get("train_loss", -1))
        lr = float(metrics.get("lr-AdamW", metrics.get("learning_rate", -1)))
        step = trainer.global_step
        improved = val_loss < self._best_val_loss
        if improved:
            self._best_val_loss = val_loss

        # latest generated sample from monitor directory
        sample_text = self._load_latest_sample(pl_module.expdir, step)

        status_emoji = "white_check_mark" if improved else "chart_with_upwards_trend"
        blocks = [
            self._header(status_emoji, f"Epoch {self._epoch_count} — {self.experiment_name}"),
            self._section(
                f"*Step:* `{step}`\n"
                f"*Val Loss:* `{val_loss:.4f}` {'← best' if improved else ''}\n"
                f"*Train Loss:* `{train_loss:.4f}`\n"
                f"*LR:* `{lr:.2e}`"
            ),
        ]
        if sample_text:
            blocks += [
                self._divider(),
                self._section(f"*Generated Caption:*\n```{sample_text[:500]}```"),
            ]
        self._send(blocks)

    def on_train_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        elapsed = datetime.datetime.now() - self._start_time if self._start_time else None
        elapsed_str = str(elapsed).split(".")[0] if elapsed else "unknown"
        blocks = [
            self._header("tada", f"Training Complete — {self.experiment_name}"),
            self._section(
                f"*Best Val Loss:* `{self._best_val_loss:.4f}`\n"
                f"*Total Steps:* `{trainer.global_step}`\n"
                f"*Duration:* `{elapsed_str}`\n"
                f"*Checkpoint:* `{pl_module.expdir}/last.ckpt`"
            ),
        ]
        self._send(blocks)

    def on_exception(self, trainer: pl.Trainer, pl_module: pl.LightningModule, exception: Exception) -> None:
        blocks = [
            self._header("x", f"Training Error — {self.experiment_name}"),
            self._section(f"```{type(exception).__name__}: {str(exception)[:800]}```"),
        ]
        self._send(blocks)

    def _load_latest_sample(self, expdir: str, step: int) -> str:
        monitor_path = os.path.join(expdir, "monitor", f"{step}.json")
        if os.path.exists(monitor_path):
            with open(monitor_path) as f:
                data = json.load(f)
            return data.get("output", "")
        return ""
