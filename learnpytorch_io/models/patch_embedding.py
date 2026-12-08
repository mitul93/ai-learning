import torch
from torch import nn


class PatchEmbedding(nn.Module):
    def __init__(self, patch_size=16, in_channels=3, embed_dim=16 * 16 * 3):
        super().__init__()

        # [B, C, H, W] to [B, D, H/P, W/P]
        self.patcher = nn.Conv2d(
            in_channels=in_channels,  # C
            out_channels=embed_dim,  ## D
            kernel_size=patch_size,  ## P
            stride=patch_size,
        )

        # [B, D, H/P, W/P] to [B, D, H/P * W/P] = [B, D, N]
        self.flatten = nn.Flatten(start_dim=2, end_dim=3)

    def forward(self, x):
        # [B, C, H, W] to [B, D, H/P, W/P]
        x_patched = self.patcher(x)

        # [B, D, H/P, W/P] to [B, D, H/P * W/P] = [B, D, N]
        x_flattened = self.flatten(x_patched)

        # [B, D, N] to [B, N, D]
        return torch.transpose(x_flattened, dim0=1, dim1=2)


class PatchEmbeddingLazy(nn.Module):
    def __init__(self, patch_size=16, embed_dim=16 * 16 * 3):
        super().__init__()

        # [B, C, H, W] to [B, D, H/P, W/P]
        # in_channels is inferred on the first forward pass
        self.patcher = nn.LazyConv2d(
            out_channels=embed_dim,  # D
            kernel_size=patch_size,  # P
            stride=patch_size,
        )

        # [B, D, H/P, W/P] to [B, D, N]
        self.flatten = nn.Flatten(start_dim=2, end_dim=3)

    def forward(self, x):
        x = self.patcher(x)  ###### [B, D, H/P, W/P]
        x = self.flatten(x)  ###### [B, D, N]
        return x.transpose(1, 2)  # [B, N, D]
