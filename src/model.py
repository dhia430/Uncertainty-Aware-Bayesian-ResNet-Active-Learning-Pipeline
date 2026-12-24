"""Bayesian ResNet-50 architecture with MC Dropout and Multi-Class Focal Loss."""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet50_Weights, resnet50


class BayesianResNet50(nn.Module):
    """ResNet-50 classifier augmented with Monte Carlo Dropout for epistemic uncertainty.

    Replaces the ImageNet classification head with:
        Dropout(p) -> Linear(2048, 512) -> ReLU -> Dropout(p) -> Linear(512, num_classes)
    """

    def __init__(
        self,
        num_classes: int = 5,
        dropout_p: float = 0.25,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.dropout_p = dropout_p

        weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        self.backbone = resnet50(weights=weights)

        in_features = self.backbone.fc.in_features  # 2048
        self.backbone.fc = nn.Sequential(
            nn.Dropout(p=dropout_p),
            nn.Linear(in_features, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_p),
            nn.Linear(512, num_classes),
        )

    def extract_embeddings(self, x: torch.Tensor) -> torch.Tensor:
        """Return 2048-dimensional penultimate feature vectors before the classifier head."""
        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)

        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        x = self.backbone.layer3(x)
        x = self.backbone.layer4(x)

        x = self.backbone.avgpool(x)
        return torch.flatten(x, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute raw class logits of shape (B, num_classes)."""
        return self.backbone(x)

    def enable_mc_dropout(self) -> None:
        """Set ONLY Dropout layers to train() mode while keeping BatchNorm layers in eval() mode."""
        self.eval()
        for module in self.modules():
            if isinstance(module, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
                module.train()

    def freeze_backbone(self) -> None:
        """Freeze all convolutional stages, keeping only the classifier head (fc) trainable."""
        for param in self.backbone.parameters():
            param.requires_grad = False
        for param in self.backbone.fc.parameters():
            param.requires_grad = True

    def unfreeze_top_blocks(self) -> None:
        """Unfreeze layer3, layer4, and fc for Stage-2 domain fine-tuning."""
        for param in self.backbone.parameters():
            param.requires_grad = False
        for block in (self.backbone.layer3, self.backbone.layer4, self.backbone.fc):
            for param in block.parameters():
                param.requires_grad = True

    def parameter_summary(self) -> Dict[str, int]:
        """Return total and trainable parameter counts."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total_params": total, "trainable_params": trainable}


class FocalLoss(nn.Module):
    """Multi-Class Focal Loss for severe class imbalance.

    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    """

    def __init__(
        self,
        alpha: Optional[Union[Sequence[float], torch.Tensor]] = None,
        gamma: float = 2.0,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction
        if alpha is not None:
            alpha_tensor = (
                alpha.clone().detach().float()
                if isinstance(alpha, torch.Tensor)
                else torch.tensor(alpha, dtype=torch.float32)
            )
            self.register_buffer("alpha", alpha_tensor)
        else:
            self.alpha: Optional[torch.Tensor] = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute multi-class focal loss from raw logits (B, C) and integer targets (B,)."""
        log_probs = F.log_softmax(logits, dim=-1)
        probs = torch.exp(log_probs)

        targets = targets.long()
        target_log_probs = log_probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
        target_probs = probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)

        focal_weight = (1.0 - target_probs).pow(self.gamma)
        loss = -focal_weight * target_log_probs

        if self.alpha is not None:
            alpha_t = self.alpha.to(logits.device).gather(dim=0, index=targets)
            loss = alpha_t * loss

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss
