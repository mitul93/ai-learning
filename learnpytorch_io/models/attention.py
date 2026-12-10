import math

import torch
import torch.nn.functional as F
from torch import nn


def scaled_dot_product_attention(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    attn_mask: torch.Tensor | None = None,
    dropout: float = 0.0,
):
    """
    Q: [..., N_q, d_k]
    K: [..., N_k, d_k]
    V: [..., N_k, d_v]

    `...` is any number of leading batch dimensions, e.g. [B] or [B, H].
    attn_mask: broadcastable to [..., N_q, N_k]; True/nonzero = may attend.

    Do not set dropout during inference. Currently, it does not perform check if code is in train or eval mode.
    """

    d_k = Q.size(-1)

    # matmul is easy way to implement dot product of Q and K^T when data is batched
    # K.transpose : []..., N_k, d_k] to [..., d_k, N_k]
    # scores : [..., N_q, d_k] @ [..., d_k, N_k] -> [..., N_q, N_k]
    scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)

    if attn_mask is not None:
        scores = scores.masked_fill(attn_mask == 0, float("-inf"))

    attention_weights = F.softmax(scores, dim=-1)  # [..., N_q, N_k]

    if dropout > 0.0:
        attention_weights = F.dropout(attention_weights, p=dropout)

    # [..., N_q, N_k] @ [..., N_k, d_v] -> [..., N_q, d_v]
    output = torch.matmul(attention_weights, V)

    # [..., N_q, d_v]
    return output


class MultiHeadAttention(nn.Module):
    def __init__(self, h, d_model, d_k, d_v, d_q_in=None, d_k_in=None, d_v_in=None):
        super().__init__()

        d_q_in = d_q_in or d_model
        d_k_in = d_k_in or d_model
        d_v_in = d_v_in or d_model

        # number of heads
        self.h = h

        # Independent projections for each head
        self.W_Q = nn.ModuleList([nn.Linear(d_q_in, d_k, bias=False) for _ in range(h)])
        self.W_K = nn.ModuleList([nn.Linear(d_k_in, d_k, bias=False) for _ in range(h)])
        self.W_V = nn.ModuleList([nn.Linear(d_v_in, d_v, bias=False) for _ in range(h)])

        # Final output projection
        self.W_O = nn.Linear(h * d_v, d_model, bias=False)

    def forward(self, Q, K, V, mask=None):
        """
        Q: [B, N_q, d_q_in]
        K: [B, N_k, d_k_in]
        V: [B, N_k, d_v_in]

        output: [B, N_q, d_model]
        """

        heads = []

        # Calculate each attention head
        for i in range(self.h):
            Q_i = self.W_Q[i](Q)  # [B, N_q, d_k]
            K_i = self.W_K[i](K)  # [B, N_k, d_k]
            V_i = self.W_V[i](V)  # [B, N_k, d_v]

            # [B, N_q, d_v]
            head_i = scaled_dot_product_attention(Q_i, K_i, V_i, mask)

            heads.append(head_i)

        # Concatenate all heads [B, N_q, d_v] -> [B, N_q, h * d_v]
        head = torch.cat(heads, dim=-1)

        # Final projection  [B, N_q, d_model]
        output = self.W_O(head)

        return output
