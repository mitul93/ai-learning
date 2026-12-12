from torch import nn


def nin_block(
    out_channels: int,
    kernel_size: int,
    stride: int = 1,
    padding: int = 0,
    num_classes: int | None = None,
):
    layers = [
        nn.LazyConv2d(
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
        ),
        nn.ReLU(),
        nn.LazyConv2d(
            out_channels=out_channels,
            kernel_size=1,
        ),
        nn.ReLU(),
    ]

    if num_classes is None:
        layers += [nn.LazyConv2d(out_channels=out_channels, kernel_size=1), nn.ReLU()]
    else:
        # Last block: one map of scores per class, no ReLU
        layers.append(nn.LazyConv2d(num_classes, kernel_size=1))

    return nn.Sequential(*layers)


class NiN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()

        # out channels, kernel size, stride, padding of nin_block is exactly same as Alexnet
        self.net = nn.Sequential(
            # LazyConv2d infers input channel from input
            nin_block(96, kernel_size=11, stride=4, padding=0),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nin_block(256, kernel_size=5, stride=1, padding=2),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nin_block(384, kernel_size=3, stride=1, padding=1),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Dropout(p=0.5),
            nin_block(384, kernel_size=3, stride=1, padding=1, num_classes=num_classes),
            # https://docs.pytorch.org/docs/2.14/generated/torch.nn.AdaptiveAvgPool2d.html
            # torch automatically determines the kernel size, stride, padding etc based on output
            # size given to this function. Following line means no matter what is input,
            # AdaptiveAvgPool2d returns [x,y, 1, 1].
            nn.AdaptiveAvgPool2d((1, 1)),  # [B, num_classes, 1, 1]
            nn.Flatten(),  # [B, num_classes]
        )

    def forward(self, x):
        return self.net(x)
