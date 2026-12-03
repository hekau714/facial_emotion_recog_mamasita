"""Multiclass focal loss on logits, with numerically stable cross-entropy."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class FocalLoss(nn.Module):
    """Return one loss per example: alpha_y * (1 - p_y)^gamma * CE."""

    def __init__(self, gamma: float = 2.0, weight: torch.Tensor | None = None):
        super().__init__()
        if not math.isfinite(gamma) or gamma < 0:
            raise ValueError("Focal gamma must be finite and nonnegative")
        self.gamma = gamma
        self.register_buffer("weight", weight)

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, labels, reduction="none")
        # Compute p_y from UNWEIGHTED CE; class weights must not change the probability.
        probability = torch.exp(-ce)
        losses = (1 - probability).pow(self.gamma) * ce
        if self.weight is not None:
            losses = losses * self.weight[labels]
        return losses
