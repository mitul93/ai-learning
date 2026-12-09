import math

import torch
import torch.nn.functional as F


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
