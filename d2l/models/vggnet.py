from torch import nn


def vgg_block(num_conv: int, out_channels: int):
    layers = []
    for _ in range(num_conv):
        layers.append(
            nn.LazyConv2d(out_channels=out_channels, kernel_size=3, padding=1)
        )
        layers.append(nn.ReLU())

    layers.append(nn.MaxPool2d(kernel_size=2, stride=2))

    # star(*) is unpacking operator in python
    # *layers pass the list as separate argument e.g. nn.Sequential(layer1, layer2, ...)
    return nn.Sequential(*layers)


class VGG(nn.Module):
    def __init__(self, arch: list[tuple[int, int]], num_classes: int):
        super().__init__()

        self.num_classes = num_classes

        # Create VGG blocks
        vgg_blocks = [
            vgg_block(num_conv, out_channel) for (num_conv, out_channel) in arch
        ]

        self.features = nn.Sequential(*vgg_blocks)

        # separate classifier is useful for transfer learning
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.LazyLinear(4096),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.LazyLinear(4096),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.LazyLinear(num_classes),
        )

    def forward(self, x):
        out = self.features(x)
        out = self.classifier(out)
        return out


class PooledVGG(VGG):
    def __init__(
        self,
        arch: list[tuple[int, int]],
        num_classes: int,
    ):
        super().__init__(arch, num_classes)

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(), nn.LazyLinear(self.num_classes)
        )
