import torch
import torch.nn as nn


class AdaLNLayer(nn.Module):
    """
    Adaptive Layer Normalization for one decoder layer.
    A mean-pooled global audio vector predicts (gamma, beta) scale/shift
    for each of the two RMSNorms in the layer.

    Applied via forward hooks on Qwen3RMSNorm:
        output = (1 + gamma(c)) * norm_output + beta(c)

    Zero-initialized so the layer starts as identity (gamma=0, beta=0).
    """

    def __init__(self, hidden_dim: int = 1024) -> None:
        super().__init__()
        # Separate heads for input_layernorm and post_attention_layernorm
        self.pre_attn_mod  = nn.Linear(hidden_dim, 2 * hidden_dim, bias=True)
        self.post_attn_mod = nn.Linear(hidden_dim, 2 * hidden_dim, bias=True)

        nn.init.zeros_(self.pre_attn_mod.weight)
        nn.init.zeros_(self.pre_attn_mod.bias)
        nn.init.zeros_(self.post_attn_mod.weight)
        nn.init.zeros_(self.post_attn_mod.bias)

    def _apply_mod(self, linear: nn.Linear, norm_out: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        gamma, beta = linear(c).chunk(2, dim=-1)  # each [B, D]
        return (1.0 + gamma.unsqueeze(1)) * norm_out + beta.unsqueeze(1)

    def modulate_pre_attn(self, norm_out: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """Args: norm_out [B, T, D], c [B, D]"""
        return self._apply_mod(self.pre_attn_mod, norm_out, c)

    def modulate_post_attn(self, norm_out: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """Args: norm_out [B, T, D], c [B, D]"""
        return self._apply_mod(self.post_attn_mod, norm_out, c)
