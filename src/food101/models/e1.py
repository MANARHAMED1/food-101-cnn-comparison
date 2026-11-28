"""E1 -- custom CNN, validated CP4 architecture (G4.1).

Stem (stride 2) + 4 stages of 1/1/2/2 convolution blocks with BatchNorm and ReLU,
max-pooling after stages 1-3, GAP, Dropout(0.2), Linear(256 -> 101).

At 128 px input the final feature map is 256 x 8 x 8 and GAP makes the classifier
independent of the spatial size.  Conv biases are disabled because each
convolution is followed by BatchNorm.  Total parameters: 1,199,173.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def _conv_bn_relu(c_in: int, c_out: int, stride: int = 1) -> nn.Sequential:
    conv = nn.Conv2d(c_in, c_out, kernel_size=3, stride=stride, padding=1, bias=False)
    return nn.Sequential(conv, nn.BatchNorm2d(c_out), nn.ReLU(inplace=True))


class CustomCNN(nn.Module):
    def __init__(self, num_classes: int = 101, dropout: float = 0.2):
        super().__init__()
        self.stem = _conv_bn_relu(3, 32, stride=2)

        self.stage1 = nn.Sequential(_conv_bn_relu(32, 32), nn.MaxPool2d(2))
        self.stage2 = nn.Sequential(
            _conv_bn_relu(32, 64), _conv_bn_relu(64, 64), nn.MaxPool2d(2))
        self.stage3 = nn.Sequential(
            _conv_bn_relu(64, 128), _conv_bn_relu(128, 128), nn.MaxPool2d(2))
        self.stage4 = nn.Sequential(
            _conv_bn_relu(128, 256), _conv_bn_relu(256, 256))  # no pooling

        self.gap = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(p=dropout)
        self.fc = nn.Linear(256, num_classes)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.gap(x).flatten(1)
        x = self.dropout(x)
        return self.fc(x)
