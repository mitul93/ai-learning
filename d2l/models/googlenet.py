import torch
import torch.nn.functional as F
from torch import nn

googlenet_arch = (
    ##### stage 1
    (
        (64, (96, 128), (16, 32), 32),  ### 256
        (128, (128, 192), (32, 96), 64),  # 480
    ),
    ##### stage 2
    (
        (192, (96, 208), (16, 48), 64),  #### 512
        (160, (112, 224), (24, 64), 64),  ### 512
        (128, (128, 256), (24, 64), 64),  ### 512
        (112, (144, 288), (32, 64), 64),  ### 528
        (256, (160, 320), (32, 128), 128),  # 832
    ),
    ##### stage 3
    (
        (256, (160, 320), (32, 128), 128),  # 832
        (384, (192, 384), (48, 128), 128),  # 1024
    ),
)


class Inception(nn.Module):
    # c1-c4 are the numbers of output channels of the four branches
    def __init__(self, c1, c2, c3, c4):
        super().__init__()

        # Branch 1: 1x1 convolution
        self.b1 = nn.Sequential(
            nn.LazyConv2d(c1, kernel_size=1),
            nn.ReLU(),
        )

        # Branch 2: 1x1 convolution -> 3x3 convolution
        self.b2 = nn.Sequential(
            nn.LazyConv2d(c2[0], kernel_size=1),
            nn.ReLU(),
            nn.LazyConv2d(c2[1], kernel_size=3, padding=1),
            nn.ReLU(),
        )

        # Branch 3: 1x1 convolution -> 5x5 convolution
        self.b3 = nn.Sequential(
            nn.LazyConv2d(c3[0], kernel_size=1),
            nn.ReLU(),
            nn.LazyConv2d(c3[1], kernel_size=5, padding=2),
            nn.ReLU(),
        )

        # Branch 4: Max pooling -> 1x1 convolution
        self.b4 = nn.Sequential(
            nn.MaxPool2d(kernel_size=3, stride=1, padding=1),
            nn.LazyConv2d(c4, kernel_size=1),
            nn.ReLU(),
        )

    def forward(self, x):
        b1 = self.b1(x)
        b2 = self.b2(x)
        b3 = self.b3(x)
        b4 = self.b4(x)

        return torch.cat((b1, b2, b3, b4), dim=1)


class GoogLeNet(nn.Module):
    # c1-c4 are the numbers of output channels of the four branches
    def __init__(self, arch=googlenet_arch, num_classes=10):
        super().__init__()
        pool = lambda: nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        stem = nn.Sequential(
            nn.LazyConv2d(64, kernel_size=7, stride=2, padding=3),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            nn.LazyConv2d(64, kernel_size=1),
            nn.ReLU(),
            nn.LazyConv2d(192, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )

        body = []

        total_stage = len(arch)

        for stage_idx, stage in enumerate(arch):
            block_seq = []
            for block in stage:
                c1, c2, c3, c4 = block
                block_seq += [Inception(c1, c2, c3, c4)]
            # last stage
            if stage_idx == (total_stage - 1):
                body += [nn.Sequential(*block_seq)]
            else:
                body += [nn.Sequential(*block_seq), pool()]

        head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(), nn.LazyLinear(num_classes)
        )

        self.net = nn.Sequential(stem, *body, head)

    def forward(self, x):
        out = self.net(x)
        return out
