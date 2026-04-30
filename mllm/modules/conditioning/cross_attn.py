import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossAttentionLayer(nn.Module):
    """
    LLM hidden states (query) attend to audio embeddings (key/value).
    Pre-norm on both sides; out_proj zero-initialized so the layer starts as identity.
    Inserted via forward hooks on each Qwen3DecoderLayer.
    """

    def __init__(self, hidden_dim: int = 1024, num_heads: int = 8, head_dim: int = 128) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.inner_dim = num_heads * head_dim

        self.norm_q  = nn.LayerNorm(hidden_dim)
        self.norm_kv = nn.LayerNorm(hidden_dim)
        self.to_q = nn.Linear(hidden_dim, self.inner_dim, bias=False)
        self.to_k = nn.Linear(hidden_dim, self.inner_dim, bias=False)
        self.to_v = nn.Linear(hidden_dim, self.inner_dim, bias=False)
        self.out  = nn.Linear(self.inner_dim, hidden_dim, bias=True)

        # Zero-init: cross-attention starts as a no-op residual
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x:   LLM hidden states [B, T_text, D]
            ctx: Audio embeddings  [B, T_audio, D]
        Returns:
            Updated hidden states  [B, T_text, D]
        """
        B, T, D = x.shape
        S = ctx.shape[1]
        H, dh = self.num_heads, self.head_dim

        q = self.to_q(self.norm_q(x)).view(B, T, H, dh).transpose(1, 2)
        k = self.to_k(self.norm_kv(ctx)).view(B, S, H, dh).transpose(1, 2)
        v = self.to_v(self.norm_kv(ctx)).view(B, S, H, dh).transpose(1, 2)

        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).contiguous().view(B, T, self.inner_dim)
        return x + self.out(out)
