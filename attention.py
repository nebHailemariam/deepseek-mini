import torch
from torch import nn
from encoding import RotaryPositionalEncoding


class MultiHeadLatentAttention(nn.Module):
    """Implements the dual-path attention mechanism with separate content and positional paths, combining them for learn a representation."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_latent: int,
        d_rope: int,
        max_seq_len: int = 2048,
        dropout: float = 0.0,
    ):
        super().__init__()

        self.d_rope = d_rope
        self.num_heads = num_heads
        self.d_head = d_model // num_heads
        self.max_seq_len = max_seq_len

        self.dropout = nn.Dropout(dropout)

        # TODO: Content Path
        self.W_q_content = nn.Linear(in_features=d_model, out_features=d_model)
        self.W_dkv_content = nn.Linear(in_features=d_model, out_features=d_latent)
        self.W_uk_content = nn.Linear(in_features=d_latent, out_features=d_model)
        self.W_uv_content = nn.Linear(in_features=d_latent, out_features=d_model)

        # TODO: Position Path
        self.rope = RotaryPositionalEncoding(d_rope)
        self.W_q_pos = nn.Linear(in_features=d_model, out_features=d_rope * num_heads)
        self.W_k_pos = nn.Linear(in_features=d_model, out_features=d_rope * num_heads)

        # Projection
        self.W_o = nn.Linear(d_model, d_model)

        self.register_buffer(
            "mask",
            torch.triu(torch.ones(1, 1, max_seq_len, max_seq_len), diagonal=1).bool(),
        )

    def forward(self, x: torch.tensor):

        batch_size, seq_len, d_model = x.shape

        # TODO: Compute Content Calculation

        q_c = (
            self.W_q_content(x)
            .view(batch_size, seq_len, self.num_heads, self.d_head)
            .transpose(1, 2)
        )

        ckv = self.W_dkv_content(x)

        k_c = (
            self.W_uk_content(ckv)
            .view(batch_size, seq_len, self.num_heads, self.d_head)
            .transpose(1, 2)
        )
        v_c = (
            self.W_uv_content(ckv)
            .view(batch_size, seq_len, self.num_heads, self.d_head)
            .transpose(1, 2)
        )

        content_score = (q_c @ k_c.transpose(-2, -1)) / (self.d_head**0.5)

        # TODO: Compute Position Calculation

        k_r_unrotated = (
            self.W_k_pos(x)
            .view(batch_size, seq_len, self.num_heads, self.d_head)
            .transpose(1, 2)
        )
        q_r_unrotated = (
            self.W_q_pos(x)
            .view(batch_size, seq_len, self.num_heads, self.d_head)
            .transpose(1, 2)
        )

        k_r = self.rope(k_r_unrotated)
        q_r = self.rope(q_r_unrotated)

        path_score = (q_r @ k_r.transpose(-2, -1)) / (self.d_head**0.5)

        # TODO: Content + Position

        attn_scores = content_score + path_score

        # TODO: Mask and Apply Softmax
        mask = self.mask[:, :, :seq_len, :seq_len]
        attn_scores = attn_scores.masked_fill(mask, float("-inf"))

        attn_weights = torch.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        context_vector = (
            (attn_weights @ v_c)
            .transpose(1, 2)
            .contiguous()
            .view(batch_size, seq_len, d_model)
        )

        # TODO: Apply Projection
        out = self.W_o(context_vector)
        return out


model = MultiHeadLatentAttention(d_model=512, num_heads=8, d_latent=256, d_rope=64)
input_tensor = torch.randn(2, 128, 512)
output = model(input_tensor)
output.shape
