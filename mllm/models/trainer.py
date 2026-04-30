import os
import random
import json
import datetime
import contextlib
from omegaconf import OmegaConf
import torch
import torch.nn as nn
import numpy as np
from torch.optim.lr_scheduler import LambdaLR
import pytorch_lightning as pl
from mllm.common_utils.config_utils import instantiate_from_config
from mllm.models.model_setup import setup_llm
from mllm.modules.audio_encoder import load_audio_encoder
from mllm.modules.adapter import load_adapter
from mllm.modules.conditioning import CrossAttentionLayer, AdaLNLayer


def load_mllm(ckpt_path: str, ckpt_config_path: str, inference_only: bool = True) -> "LMTrainingWrapper":
    exp_config = OmegaConf.load(ckpt_config_path)
    model_params = exp_config["model"]["params"]
    model = LMTrainingWrapper.load_from_checkpoint(
        ckpt_path,
        model_config=model_params["model_config"],
        optimizer_config=model_params["optimizer_config"],
        scheduler_config=model_params["scheduler_config"],
        map_location="cpu",
    )
    if inference_only:
        import gc
        torch.cuda.empty_cache()
        gc.collect()
    return model


class LMTrainingWrapper(pl.LightningModule):
    """
    Music captioning LLM with three interchangeable audio conditioning methods:
      prefix    — audio tokens prepended to the text sequence (baseline)
      cross_attn — per-layer cross-attention from text hidden states to audio features
      adaLN     — per-layer AdaLN modulation of RMSNorm outputs from pooled audio vector
    """

    def __init__(self, model_config=None, optimizer_config=None, scheduler_config=None):
        super().__init__()
        self.model_config    = model_config
        self.optimizer_config = optimizer_config
        self.scheduler_config = scheduler_config
        self.model_type      = model_config.model_type
        self.expdir          = model_config.expdir
        self.max_length      = model_config.max_length
        self.adapter_type    = model_config.adapter_type
        self.conditioning_type = getattr(model_config, "conditioning_type", "prefix")

        self.target_dtype = self.setup_precision()
        self.lm, self.tokenizer = setup_llm(
            model_config.model_path,
            model_config.attn_implementation,
            model_config.cache_dir,
            self.target_dtype,
        )
        self.start_of_audio = self.tokenizer.start_of_audio
        self.audio_token_id = self.tokenizer.encode(self.start_of_audio)
        self.lm_hidden_size = self.lm.config.hidden_size

        self.audio_encoder = load_audio_encoder(model_config.audio_encoder_type)
        self.adapter = load_adapter(self.adapter_type, model_config.adapter_config)

        self.lm.to(self.target_dtype)
        self.audio_encoder.to(self.target_dtype)
        self.adapter.to(self.target_dtype)
        self.lm.eval()
        self.audio_encoder.eval()
        self.adapter.train()
        for param in self.lm.parameters():
            param.requires_grad = False

        # LoRA must be applied before registering hooks (PEFT wraps self.lm)
        if model_config.apply_lora:
            self.apply_lora()

        # Conditioning modules — populated by _register_conditioning_hooks
        self.cross_attn_layers: nn.ModuleList = nn.ModuleList()
        self.adaln_layers: nn.ModuleList = nn.ModuleList()
        self._audio_cond = None  # set before each lm.forward(), cleared after
        self._hook_handles: list = []
        self._register_conditioning_hooks()

        self.validation_step_outputs = []
        self.inference_data = {}

    # ── LLM setup ─────────────────────────────────────────────────────────────

    def apply_lora(self) -> None:
        from peft import LoraConfig, get_peft_model
        lora_config = LoraConfig(
            r=self.model_config.lora_rank,
            lora_alpha=self.model_config.lora_rank * 2,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
        )
        self.lm = get_peft_model(self.lm, lora_config)
        self.lm.print_trainable_parameters()

    def setup_precision(self) -> torch.dtype:
        if self.model_config.precision in ["bf16", "bf16-mixed"]:
            return torch.bfloat16
        return torch.float32

    def _get_decoder_layers(self) -> list:
        """Return decoder layers regardless of PEFT wrapping."""
        if self.model_config.apply_lora:
            return list(self.lm.model.model.layers)
        return list(self.lm.model.layers)

    def _embed_tokens(self, ids: torch.Tensor) -> torch.Tensor:
        if self.model_config.apply_lora:
            return self.lm.model.model.embed_tokens(ids).to(self.device)
        return self.lm.model.embed_tokens(ids).to(self.device)

    # ── Conditioning hooks ─────────────────────────────────────────────────────

    def _register_conditioning_hooks(self) -> None:
        if self.conditioning_type == "prefix":
            return

        layers = self._get_decoder_layers()
        num_layers = len(layers)
        d = self.lm_hidden_size

        if self.conditioning_type == "cross_attn":
            for _ in range(num_layers):
                self.cross_attn_layers.append(
                    CrossAttentionLayer(hidden_dim=d, num_heads=8, head_dim=d // 8).to(self.target_dtype)
                )
            for i, layer in enumerate(layers):
                ca = self.cross_attn_layers[i]
                self._hook_handles.append(layer.register_forward_hook(self._make_ca_hook(ca)))

        elif self.conditioning_type == "adaLN":
            for _ in range(num_layers):
                self.adaln_layers.append(AdaLNLayer(hidden_dim=d).to(self.target_dtype))
            for i, layer in enumerate(layers):
                ada = self.adaln_layers[i]
                pre_ln  = getattr(layer, "input_layernorm", None)
                post_ln = getattr(layer, "post_attention_layernorm", None)
                if pre_ln is not None:
                    self._hook_handles.append(
                        pre_ln.register_forward_hook(self._make_adaln_hook(ada, "pre"))
                    )
                if post_ln is not None:
                    self._hook_handles.append(
                        post_ln.register_forward_hook(self._make_adaln_hook(ada, "post"))
                    )

    def _make_ca_hook(self, ca_module: CrossAttentionLayer):
        def hook(module, inp, out):
            if self._audio_cond is None:
                return out
            hidden = out[0] if isinstance(out, tuple) else out
            hidden = ca_module(hidden, self._audio_cond)
            return (hidden,) + out[1:] if isinstance(out, tuple) else hidden
        return hook

    def _make_adaln_hook(self, ada_module: AdaLNLayer, which: str):
        def hook(module, inp, out):
            if self._audio_cond is None:
                return out
            if which == "pre":
                return ada_module.modulate_pre_attn(out, self._audio_cond)
            return ada_module.modulate_post_attn(out, self._audio_cond)
        return hook

    @contextlib.contextmanager
    def _conditioning_ctx(self, cond: torch.Tensor):
        """Set self._audio_cond for the duration of an lm forward/generate call."""
        self._audio_cond = cond
        try:
            yield
        finally:
            self._audio_cond = None

    # ── Audio embedding ────────────────────────────────────────────────────────

    def get_audio_embedding(self, audio: torch.Tensor) -> torch.Tensor:
        """
        Returns:
            prefix / cross_attn: [B, T_audio, D] temporal sequence
            adaLN:               [B, D]           mean-pooled global vector
        """
        with torch.no_grad():
            h = self.audio_encoder.get_local_embedding(audio).detach()
        z = self.adapter(h)  # [B, T_audio, D]
        if self.conditioning_type == "adaLN":
            z = z.mean(dim=1)  # [B, D]
        return z

    # ── Sequence embedding helpers ─────────────────────────────────────────────

    def _mask_audio_token(
        self,
        input_ids: torch.Tensor,
        input_attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Replace <|vision_start|> with pad and zero its attention mask."""
        tid = self.audio_token_id[0] if isinstance(self.audio_token_id, list) else self.audio_token_id
        mask = input_ids == tid
        input_ids = input_ids.masked_fill(mask, self.tokenizer.pad_token_id)
        input_attention_mask = input_attention_mask.masked_fill(mask, 0)
        return input_ids, input_attention_mask

    def training_multimodal_embedding(
        self,
        input_ids: torch.Tensor,
        output_ids: torch.Tensor,
        input_attention_mask: torch.Tensor,
        output_attention_mask: torch.Tensor,
        z_audio: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:

        if self.conditioning_type != "prefix":
            # Audio is injected via hooks — just mask the placeholder token
            input_ids, input_attention_mask = self._mask_audio_token(input_ids, input_attention_mask)
            inp_emb = self._embed_tokens(input_ids)
            out_emb = self._embed_tokens(output_ids)
            embeds  = torch.cat([inp_emb, out_emb], dim=1)
            attn    = torch.cat([input_attention_mask, output_attention_mask], dim=1)
            labels  = torch.full(embeds.shape[:2], -100, device=self.device, dtype=torch.long)
            labels[:, -out_emb.shape[1]:] = output_ids
            labels[labels == self.tokenizer.pad_token_id] = -100
            return embeds[:, :self.max_length], attn[:, :self.max_length], labels[:, :self.max_length]

        # ── prefix: splice z_audio at <|vision_start|> position ──
        audio_token_id = torch.tensor([self.audio_token_id], device=self.device)
        audio_insert_index = torch.where(input_ids == audio_token_id)[1].tolist()
        inp_emb = self._embed_tokens(input_ids)
        out_emb = self._embed_tokens(output_ids)
        audio_mask = torch.ones(z_audio.shape[:2], device=self.device)

        batch_embeds, batch_attn, batch_labels = [], [], []
        for b, ins_idx in enumerate(audio_insert_index):
            emb = torch.cat([inp_emb[b, :ins_idx], z_audio[b], inp_emb[b, ins_idx+1:], out_emb[b]], dim=0)
            atm = torch.cat([input_attention_mask[b, :ins_idx], audio_mask[b], input_attention_mask[b, ins_idx+1:], output_attention_mask[b]], dim=0)
            lbl = torch.full(emb.shape[:1], -100, device=self.device, dtype=torch.long)
            lbl[-out_emb.shape[1]:] = output_ids[b]
            batch_embeds.append(emb)
            batch_attn.append(atm)
            batch_labels.append(lbl)

        embeds = torch.stack(batch_embeds)
        attn   = torch.stack(batch_attn)
        labels = torch.stack(batch_labels)
        labels[labels == self.tokenizer.pad_token_id] = -100
        return embeds[:, :self.max_length], attn[:, :self.max_length], labels[:, :self.max_length]

    def inference_multimodal_embedding(
        self,
        input_ids: torch.Tensor,
        input_attention_mask: torch.Tensor,
        z_audio: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:

        if self.conditioning_type != "prefix":
            input_ids, input_attention_mask = self._mask_audio_token(input_ids, input_attention_mask)
            return self._embed_tokens(input_ids), input_attention_mask

        audio_token_id = torch.tensor([self.audio_token_id], device=self.device)
        audio_insert_index = torch.where(input_ids == audio_token_id)[1].tolist()
        inp_emb   = self._embed_tokens(input_ids)
        audio_mask = torch.ones(z_audio.shape[:2], device=self.device)

        batch_embeds, batch_attn = [], []
        for b, ins_idx in enumerate(audio_insert_index):
            emb = torch.cat([inp_emb[b, :ins_idx], z_audio[b], inp_emb[b, ins_idx+1:]], dim=0)
            atm = torch.cat([input_attention_mask[b, :ins_idx], audio_mask[b], input_attention_mask[b, ins_idx+1:]], dim=0)
            batch_embeds.append(emb)
            batch_attn.append(atm)
        return torch.stack(batch_embeds), torch.stack(batch_attn)

    # ── Loss ──────────────────────────────────────────────────────────────────

    def loss_fn(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            labels.reshape(-1),
            ignore_index=-100,
        )

    # ── Forward pass ──────────────────────────────────────────────────────────

    def forward_pass(self, batch: dict) -> torch.Tensor:
        tok = lambda texts, max_len, side: self.tokenizer(
            texts, return_tensors="pt", max_length=max_len,
            padding="max_length", truncation=True, padding_side=side,
        )
        inp = tok(batch["input_text"],  self.model_config.input_length,  "left")
        out = tok(batch["output_text"], self.model_config.output_length, "right")

        input_ids  = inp.input_ids.to(self.device)
        input_mask = inp.attention_mask.to(self.device)
        output_ids = out.input_ids.to(self.device)
        output_mask = out.attention_mask.to(self.device)

        z_audio = self.get_audio_embedding(batch["audio"].to(self.dtype))

        embeds, attn, labels = self.training_multimodal_embedding(
            input_ids, output_ids, input_mask, output_mask, z_audio
        )

        cond = z_audio if self.conditioning_type != "prefix" else None
        with self._conditioning_ctx(cond):
            outputs = self.lm.forward(inputs_embeds=embeds, attention_mask=attn, return_dict=True)

        logits = outputs.logits[:, :-1, :].contiguous()
        labels = labels[:, 1:].contiguous()
        return self.loss_fn(logits, labels)

    # ── Lightning steps ────────────────────────────────────────────────────────

    def training_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        loss = self.forward_pass(batch)
        self.log("train_loss", loss, sync_dist=True, prog_bar=True)
        return loss

    @torch.no_grad()
    def validation_step(self, batch: dict, batch_idx: int) -> dict:
        loss = self.forward_pass(batch)
        self.log("val_loss", loss, sync_dist=True)
        self.validation_step_outputs.append({"val_loss": loss})
        idx = random.randint(0, len(batch["input_text"]) - 1)
        self.inference_data = {
            "input_text": batch["input_text"][idx:idx+1],
            "audio":      batch["audio"][idx:idx+1],
        }
        return {"val_loss": loss}

    def on_validation_epoch_end(self) -> None:
        self.generation_monitoring(self.inference_data, self.global_step)
        val_loss = torch.stack([x["val_loss"] for x in self.validation_step_outputs]).mean()
        self.log("mean_val_loss", val_loss, sync_dist=True)
        self.validation_step_outputs.clear()
        self.inference_data = {}

        if self.model_config.save_adapter:
            weights = {k: v.detach() for k, v in self.adapter.state_dict().items()}
            torch.save(weights, os.path.join(self.expdir, f"{self.adapter_type}_weights.pth"))

    # ── Generation monitoring ──────────────────────────────────────────────────

    def generation_monitoring(self, batch: dict, global_step: int) -> list[str]:
        inp = self.tokenizer(
            batch["input_text"], return_tensors="pt", padding=True, truncation=True
        ).to(self.device)
        z_audio = self.get_audio_embedding(batch["audio"].to(self.dtype))
        embeds, attn = self.inference_multimodal_embedding(inp.input_ids, inp.attention_mask, z_audio)

        cond = z_audio if self.conditioning_type != "prefix" else None
        with self._conditioning_ctx(cond):
            outputs = self.lm.generate(
                inputs_embeds=embeds,
                attention_mask=attn,
                max_new_tokens=128,
                num_return_sequences=1,
                do_sample=True,
                temperature=0.7,
                top_p=0.95,
            )

        texts = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)
        os.makedirs(f"{self.expdir}/monitor", exist_ok=True)
        with open(f"{self.expdir}/monitor/{global_step}.json", "w") as f:
            json.dump({"input": batch["input_text"], "output": texts[0]}, f, indent=2)
        return texts

    # ── Optimizer ─────────────────────────────────────────────────────────────

    def configure_optimizers(self):
        optimizer = instantiate_from_config(
            self.optimizer_config,
            params=filter(lambda p: p.requires_grad, self.parameters()),
        )
        scheduler = instantiate_from_config(self.scheduler_config, optimizer=optimizer)
        return [optimizer], [{"scheduler": scheduler, "interval": "step", "frequency": 1}]

    # ── Properties ────────────────────────────────────────────────────────────

    @property
    def device(self):
        return next(self.parameters()).device

    @property
    def dtype(self):
        return next(self.parameters()).dtype
