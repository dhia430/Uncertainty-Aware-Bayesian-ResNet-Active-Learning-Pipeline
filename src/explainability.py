"""Pure-PyTorch Grad-CAM visual explainability and 2048-d UMAP embedding projection."""

from __future__ import annotations

import os
import tempfile
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.model import BayesianResNet50


class GradCAM:
    """Pure-PyTorch Grad-CAM targeting `model.backbone.layer4[-1]`."""

    def __init__(self, model: BayesianResNet50) -> None:
        self.model = model
        self.target_layer = self.model.backbone.layer4[-1]
        self._activations: Optional[torch.Tensor] = None
        self._gradients: Optional[torch.Tensor] = None
        self._forward_handle = self.target_layer.register_forward_hook(self._forward_hook)

    def _forward_hook(
        self,
        module: torch.nn.Module,
        inputs: Tuple[torch.Tensor, ...],
        output: torch.Tensor,
    ) -> None:
        self._activations = output
        if output.requires_grad:
            output.register_hook(self._save_gradient)

    def _save_gradient(self, grad: torch.Tensor) -> None:
        self._gradients = grad

    def remove_hooks(self) -> None:
        """Detach forward hook from the target layer."""
        self._forward_handle.remove()

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None,
        output_size: Tuple[int, int] = (224, 224),
    ) -> Tuple[np.ndarray, int]:
        """Compute a normalized (H, W) Grad-CAM heatmap in [0, 1] for a single image tensor.

        Args:
            input_tensor: Tensor of shape (1, 3, H, W) or (3, H, W).
            target_class: Class index to explain; defaults to top predicted class.
            output_size: Target spatial resolution (H, W).

        Returns:
            (heatmap, class_idx) where heatmap is float32 ndarray of shape output_size in [0, 1].
        """
        if input_tensor.ndim == 3:
            input_tensor = input_tensor.unsqueeze(0)
        if input_tensor.size(0) != 1:
            raise ValueError(f"GradCAM.generate expects batch size 1, got {input_tensor.size(0)}")

        self.model.eval()
        self._activations = None
        self._gradients = None

        # Temporarily ensure gradient flow even if backbone layers were frozen
        prev_grad_states = [p.requires_grad for p in self.model.parameters()]
        for p in self.model.parameters():
            p.requires_grad_(True)

        try:
            x = input_tensor.detach().clone().requires_grad_(True)
            self.model.zero_grad(set_to_none=True)
            logits = self.model(x)
            if target_class is None:
                target_class = int(logits.argmax(dim=-1).item())

            score = logits[:, target_class].sum()
            score.backward()

            if self._activations is None or self._gradients is None:
                raise RuntimeError("Grad-CAM hooks failed to capture activations or gradients.")

            # Global average pooling over spatial dimensions -> channel weights (1, C, 1, 1)
            weights = self._gradients.mean(dim=(2, 3), keepdim=True)
            cam = (weights * self._activations).sum(dim=1, keepdim=True)
            cam = F.relu(cam)
            cam = F.interpolate(cam, size=output_size, mode="bilinear", align_corners=False)

            heatmap = cam.squeeze().detach().cpu().numpy().astype(np.float32)
            max_val = float(heatmap.max())
            min_val = float(heatmap.min())
            if max_val - min_val > 1e-8:
                heatmap = (heatmap - min_val) / (max_val - min_val)
            else:
                heatmap = np.zeros(output_size, dtype=np.float32)

            return heatmap, target_class
        finally:
            self.model.zero_grad(set_to_none=True)
            for p, state in zip(self.model.parameters(), prev_grad_states):
                p.requires_grad_(state)


def overlay_gradcam(
    rgb_image: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.45,
) -> np.ndarray:
    """Blend a [0, 1] Grad-CAM heatmap over an RGB uint8 image."""
    if rgb_image.shape[:2] != heatmap.shape[:2]:
        heatmap = cv2.resize(heatmap, (rgb_image.shape[1], rgb_image.shape[0]))
    heatmap_uint8 = np.uint8(np.clip(heatmap, 0.0, 1.0) * 255)
    bgr_colormap = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    rgb_colormap = cv2.cvtColor(bgr_colormap, cv2.COLOR_BGR2RGB)
    blended = (1.0 - alpha) * rgb_image.astype(np.float32) + alpha * rgb_colormap.astype(np.float32)
    return np.clip(blended, 0, 255).astype(np.uint8)


@torch.no_grad()
def extract_validation_embeddings(
    model: BayesianResNet50,
    loader: DataLoader,
    device: torch.device,
) -> Dict[str, np.ndarray]:
    """Extract 2048-d penultimate embeddings and labels for a DataLoader."""
    model.eval()
    model.to(device)
    embeddings_list = []
    labels_list = []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        emb = model.extract_embeddings(images)
        embeddings_list.append(emb.detach().cpu().numpy())
        labels_list.append(labels.numpy() if isinstance(labels, torch.Tensor) else np.asarray(labels))

    return {
        "embeddings": np.concatenate(embeddings_list, axis=0),
        "labels": np.concatenate(labels_list, axis=0),
    }


def compute_umap_projection(
    embeddings: np.ndarray,
    n_neighbors: int = 15,
    min_dist: float = 0.1,
    random_state: int = 42,
) -> np.ndarray:
    """Project 2048-d embeddings into 2D using UMAP."""
    os.environ.setdefault("NUMBA_CACHE_DIR", os.path.join(tempfile.gettempdir(), "numba_cache"))
    os.makedirs(os.environ["NUMBA_CACHE_DIR"], exist_ok=True)
    import umap  # Lazy import after setting writable NUMBA_CACHE_DIR

    n_samples = embeddings.shape[0]
    effective_neighbors = max(2, min(n_neighbors, n_samples - 1))
    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=effective_neighbors,
        min_dist=min_dist,
        random_state=random_state,
    )
    return reducer.fit_transform(embeddings)
