"""
Trainable CNN (Part B)

Architecture (baseline):
  [Conv3x3 -> ReLU -> MaxPool2] x 3  (channels 16, 32, 64)
  Flatten -> Linear(128) -> ReLU -> Dropout -> Linear(num_classes)

The variation adds BatchNorm after each convolution. Everything else
(data, seed, optimizer, learning rate, epochs) is kept the same.
"""
import torch
import torch.nn as nn


class HelmetCNN(nn.Module):
    def __init__(
        self,
        num_classes: int = 3,
        channels: tuple = (16, 32, 64),
        batch_norm: bool = False,
        dropout: float = 0.3,
        image_size: int = 96,
    ):
        super().__init__()
        layers = []
        in_ch = 3
        for out_ch in channels:
            layers.append(nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1))
            if batch_norm:
                layers.append(nn.BatchNorm2d(out_ch))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.MaxPool2d(2))
            in_ch = out_ch
        self.features = nn.Sequential(*layers)

        final_size = image_size // (2 ** len(channels))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_ch * final_size * final_size, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

        # Random He initialization for every learnable layer, except the output
        # layer, which gets small weights so the starting predictions are near
        # uniform instead of confidently wrong.
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)
        nn.init.normal_(self.classifier[-1].weight, std=0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


MODEL_CONFIGS = {
    "baseline": {"batch_norm": False},
    "batchnorm": {"batch_norm": True},
}


def build_model(name: str) -> HelmetCNN:
    return HelmetCNN(**MODEL_CONFIGS[name])