import torch
from torch import nn

from xai.model.modules.mixin import SummaryMixin, SymmetricAntisymmetricMixin


class ConstantLRScheduler(torch.optim.lr_scheduler.LambdaLR):
    def __init__(self, optimizer):
        super().__init__(optimizer, lambda x: 1.0)


class BasicBlock1D(nn.Module):
    """Basic residual block for 1D ResNet"""

    expansion = 1

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        downsample: nn.Module | None = None,
    ):
        super(BasicBlock1D, self).__init__()

        # First convolution
        self.conv1 = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.bn1 = nn.BatchNorm1d(out_channels)

        # Second convolution
        self.conv2 = nn.Conv1d(
            out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm1d(out_channels)

        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x):
        identity = x

        # First conv block
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        # Second conv block
        out = self.conv2(out)
        out = self.bn2(out)

        # Skip connection
        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out


class ResNet1D(nn.Module):
    """1D ResNet architecture adapted for protein sequence embeddings"""

    def __init__(self, block, layers, input_channels: int = 960, num_classes: int = 1):
        super(ResNet1D, self).__init__()

        self.in_channels = 64

        # Initial convolution layer
        self.conv1 = nn.Conv1d(
            input_channels, 64, kernel_size=7, stride=2, padding=3, bias=False
        )
        self.bn1 = nn.BatchNorm1d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)

        # Residual layers
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)

        # Global average pooling and final classifier
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(512 * block.expansion, num_classes, bias=False)

        # Initialize weights
        self._initialize_weights()

    def _make_layer(self, block, out_channels, blocks, stride=1):
        downsample = None
        if stride != 1 or self.in_channels != out_channels * block.expansion:
            downsample = nn.Sequential(
                nn.Conv1d(
                    self.in_channels,
                    out_channels * block.expansion,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm1d(out_channels * block.expansion),
            )

        layers = []
        layers.append(block(self.in_channels, out_channels, stride, downsample))
        self.in_channels = out_channels * block.expansion

        for _ in range(1, blocks):
            layers.append(block(self.in_channels, out_channels))

        return nn.Sequential(*layers)

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        # Input shape: (B, L=292, C=960)
        # Transpose to (B, C=960, L=292) for Conv1d
        x = x.transpose(1, 2)

        # Initial layers
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        # Residual blocks
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        # Global average pooling
        x = self.avgpool(x)
        x = torch.flatten(x, 1)

        # Final prediction
        x = self.fc(x)

        return x


def resnet18_1d(input_channels: int = 960, num_classes: int = 1):
    """
    Create ResNet18 for 1D convolutions

    Args:
        input_channels (int): Number of input channels (960 for your embeddings)
        num_classes (int): Number of output classes (1 for regression)

    Returns:
        ResNet1D model
    """
    return ResNet1D(BasicBlock1D, [2, 2, 2, 2], input_channels, num_classes)


class DyAbModel(nn.Module, SymmetricAntisymmetricMixin, SummaryMixin):
    """Complete model for property difference prediction"""

    def __init__(self, input_channels: int = 960):
        super(DyAbModel, self).__init__()
        self.resnet = resnet18_1d(input_channels=input_channels, num_classes=1)

    def forward(self, x):
        # x should be relative embeddings with shape (B, L=292, C=960)
        return self.resnet(x)
