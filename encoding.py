import torch
from torch import nn


class RotaryPositionalEncoding(nn.Module):
    """Implements rotary positional encoding to encode positional information in the attention mechanism."""

    def __init__(self, d_head, max_seq_len=2048):
        super().__init__()

        self.theta = 1.0 / (10000 ** (torch.arange(0, d_head, 2).float() / d_head))
        self._buffers["theta"] = self.theta

        positions = torch.arange(max_seq_len).unsqueeze(1)
        self.freqs = positions * self.theta.unsqueeze(0)
        self._buffers["freqs"] = self.freqs

    def forward(self, x: torch.tensor):
        _, _, seq, _ = x.shape  # batch, head, seq, d_model

        x_complex = x.float().reshape(*x.shape[:-1], -1, 2)
        x_complex = torch.view_as_complex(x_complex)

        freqs_cis = self.freqs[:seq, :].unsqueeze(0).unsqueeze(0)

        x_rotated = x_complex * freqs_cis

        x_rotated = torch.view_as_real(x_rotated)
        x_rotated = x_rotated.flatten(3)

        return x_rotated.type_as(x)
