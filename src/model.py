"""Small CNN in PyTorch (lazy import: data/calibration/tests need only numpy).

Deliberately small -- 3 conv blocks, global average pooling, dropout.
Why not a big pretrained backbone by default? On a small dataset a huge
model memorises patients faster (see data.py leakage), and GAP+dropout
is the regularisation that matters at this scale. `pretrained=True`
switches to a ResNet-18 backbone for real datasets where transfer
learning earns its keep; the choice is explicit, not cargo-culted.
"""
from __future__ import annotations


def build_model(n_classes=2, pretrained=False):
    import torch
    import torch.nn as nn

    if pretrained:
        from torchvision import models
        net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        net.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        net.fc = nn.Linear(net.fc.in_features, n_classes)
        return net

    class SmallCNN(nn.Module):
        def __init__(self):
            super().__init__()
            def block(cin, cout):
                return nn.Sequential(
                    nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout),
                    nn.ReLU(), nn.Conv2d(cout, cout, 3, padding=1),
                    nn.BatchNorm2d(cout), nn.ReLU(), nn.MaxPool2d(2))
            self.features = nn.Sequential(block(1, 32), block(32, 64), block(64, 128))
            self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                      nn.Dropout(0.35), nn.Linear(128, n_classes))

        def forward(self, x):
            return self.head(self.features(x))

    return SmallCNN()


def count_parameters(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
