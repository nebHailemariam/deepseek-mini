import torch
from torch import nn
import torch.nn.functional as F


class Expert(nn.Module):
    """A feed-forward neural network module that serves as a single expert in the Mixture of Experts architecture."""

    def __init__(self, d_model: int, hidden: int, droupout: float = 0.0):
        super().__init__()

        self.fc1 = nn.Linear(in_features=d_model, out_features=hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(in_features=hidden, out_features=d_model)
        self.dropout = nn.Dropout()

    def forward(self, x: torch.Tensor):

        out = self.fc1(x)
        out = self.act(out)
        out = self.dropout(out)
        logits = self.fc2(out)

        return logits


class DeepSeekMiniMOE(nn.Module):
    """Implements the DeepSeek MoE architecture with routed and shared experts, using a top-k routing mechanism with learnable centroids and bias terms."""

    def __init__(
        self,
        d_model: int,
        n_routed_experts: int,
        n_shared_experts: int,
        top_k: int,
        routed_hidden: int,
        shared_hidden: int,
        bias_lr: float = 0.01,
        dropout: float = 0.0,
    ):

        super().__init__()

        self.d_model = d_model
        self.n_routed_experts = n_routed_experts
        self.n_shared_experts = n_shared_experts
        self.top_k = top_k
        self.routed_hidden = routed_hidden
        self.shared_hidden = shared_hidden
        self.bias_lr = bias_lr

        self.router_experts = nn.ModuleList(
            Expert(d_model, routed_hidden, dropout) for _ in range(n_routed_experts)
        )

        self.shared_experts = nn.ModuleList(
            Expert(d_model, shared_hidden, dropout) for _ in range(n_shared_experts)
        )

        self.centroids = nn.Parameter(
            torch.empty(n_routed_experts, d_model)
        )  # output dim x input dim
        nn.init.normal_(self.centroids, std=d_model**-0.5)
        self._parameters["centroids"] = self.centroids

        self.bias = torch.zeros(n_routed_experts)
        self._buffers["bias"] = self.bias

    def forward(self, x: torch.tensor):

        residual = x

        batch, seq, d_model = x.shape
        x_flat = x.reshape(batch * seq, d_model)

        # Shared Experts
        shared_out = x
        for shared_expert in self.shared_experts:
            shared_out = shared_expert(shared_out)

        # Router
        router_logits = F.linear(x_flat, self.centroids) + self.bias

        # Top k
        topk_logits, topk_idx = torch.topk(router_logits, self.top_k, dim=-1)
        gate = F.softmax(topk_logits, dim=-1, dtype=x.dtype)

        # Routing Experts
        routed_out = torch.zeros_like(x_flat)

        for idx in range(self.n_routed_experts):
            mask = topk_idx == idx
            row_idx, which_k = mask.nonzero(as_tuple=True)
            if row_idx.numel() == 0:
                continue

            exp_in = x_flat.index_select(0, row_idx)
            out = self.router_experts[idx](exp_in)
            w = gate[row_idx, which_k].unsqueeze(-1)

            routed_out.index_add(0, row_idx, out * w)

        routed_out = routed_out.view(batch, seq, d_model)

        return residual + routed_out + shared_out

    @torch.no_grad()
    def load_balance(self, x: torch.tensor):

        batch, seq, d_model = x.shape
        x_flat = x.reshape(batch * seq, d_model)

        # Router
        router_logits = F.linear(x_flat, self.centroids) + self.bias

        # Top k
        topk_logits, topk_idx = torch.topk(router_logits, self.top_k, dim=-1)
        gate = F.softmax(topk_logits, dim=-1, dtype=x.dtype)

        counts = torch.bincount(
            topk_idx.flatten(), minlength=self.n_routed_experts
        ).float()
        avg = counts.sum() / max(1, self.n_routed_experts)

        violation = (avg - counts) / (avg + 1e-6)
        self.bias.add_(self.bias_lr * torch.tanh(violation))
