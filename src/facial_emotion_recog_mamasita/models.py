"""The two learned classifiers. Both return logits, not softmax probabilities."""

import torch
from torch import nn

CNN_CHANNELS = {"small": (32, 64, 128), "wide": (64, 128, 256, 512)}


class EmotionCNN(nn.Module):
    """48x48 grayscale -> configurable convolutional stages -> five expressions."""

    def __init__(self, num_classes: int = 5, channels: tuple[int, ...] = CNN_CHANNELS["small"]):
        super().__init__()
        if not channels or len(channels) > 4 or any(not isinstance(n, int) or n <= 0 for n in channels):
            raise ValueError("CNN channels must contain one to four positive integers")
        self.channels = tuple(channels)
        layers = []
        incoming = 1
        for width in self.channels:
            layers.extend([
                nn.Conv2d(incoming, width, 3, padding=1, bias=False),
                nn.BatchNorm2d(width), nn.ReLU(),
                nn.Conv2d(width, width, 3, padding=1, bias=False),
                nn.BatchNorm2d(width), nn.ReLU(), nn.MaxPool2d(2),
                nn.Dropout2d(0.1),
            ])
            incoming = width
        self.features = nn.Sequential(*layers)
        # A 3x3 grid retains coarse eye/mouth location instead of averaging it all away.
        self.classifier = nn.Sequential(nn.AdaptiveAvgPool2d((3, 3)), nn.Flatten(),
                                        nn.Linear(incoming * 3 * 3, 128), nn.ReLU(),
                                        nn.Dropout(0.4), nn.Linear(128, num_classes))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(inputs))


class EmotionMLP(nn.Module):
    """Standardized blendshapes (or optional landmarks) -> a deep MLP."""

    def __init__(self, input_dim: int = 52, num_classes: int = 5):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 128), nn.LayerNorm(128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 64), nn.LayerNorm(64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, num_classes),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.network(inputs)


def build_model(kind: str, input_dim: int = 52, cnn_variant: str = "small") -> nn.Module:
    if kind == "cnn":
        if cnn_variant not in CNN_CHANNELS:
            raise ValueError(f"Unknown CNN variant {cnn_variant!r}")
        return EmotionCNN(channels=CNN_CHANNELS[cnn_variant])
    if kind == "mlp":
        return EmotionMLP(input_dim)
    raise ValueError(f"Unknown model {kind!r}")
