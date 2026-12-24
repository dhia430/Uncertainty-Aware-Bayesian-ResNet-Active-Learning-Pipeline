"""Domain-specific retinal preprocessing, stratified splitting, and OOD generation."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from torchvision import transforms

from src.config import ProjectConfig


def crop_image_from_gray(img: np.ndarray, tol: int = 7) -> np.ndarray:
    """Crop dark circular borders around retinal fundus photographs."""
    if img.ndim == 2:
        mask = img > tol
        if not np.any(mask):
            return img
        return img[np.ix_(mask.any(1), mask.any(0))]

    gray_img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    mask = gray_img > tol
    check_shape = img[:, :, 0][np.ix_(mask.any(1), mask.any(0))].shape[0]
    if check_shape == 0:
        return img
    img1 = img[:, :, 0][np.ix_(mask.any(1), mask.any(0))]
    img2 = img[:, :, 1][np.ix_(mask.any(1), mask.any(0))]
    img3 = img[:, :, 2][np.ix_(mask.any(1), mask.any(0))]
    return np.stack([img1, img2, img3], axis=-1)


def apply_circular_mask(img: np.ndarray) -> np.ndarray:
    """Apply a centered circular mask to suppress residual corner artifacts."""
    height, width = img.shape[:2]
    center_x, center_y = width // 2, height // 2
    radius = min(center_x, center_y)
    y_grid, x_grid = np.ogrid[:height, :width]
    dist_sq = (x_grid - center_x) ** 2 + (y_grid - center_y) ** 2
    mask = (dist_sq <= radius ** 2).astype(np.uint8)
    if img.ndim == 3:
        return img * mask[:, :, None]
    return img * mask


def ben_graham_preprocess(
    image: np.ndarray,
    image_size: int = 224,
    sigma_x: float = 10.0,
    circular_mask: bool = True,
) -> np.ndarray:
    """Apply Ben Graham preprocessing: border crop, resize, and Gaussian blur subtraction.

    Args:
        image: Input RGB image as uint8 NumPy array (H, W, 3).
        image_size: Target spatial resolution (square).
        sigma_x: Gaussian blur standard deviation for illumination normalization.
        circular_mask: Whether to mask outside the inscribed retinal circle.

    Returns:
        Preprocessed RGB uint8 image of shape (image_size, image_size, 3).
    """
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)

    cropped = crop_image_from_gray(image, tol=7)
    resized = cv2.resize(cropped, (image_size, image_size), interpolation=cv2.INTER_AREA)
    blurred = cv2.GaussianBlur(resized, (0, 0), sigma_x)
    normalized = cv2.addWeighted(resized, 4.0, blurred, -4.0, 128.0)
    normalized = np.clip(normalized, 0, 255).astype(np.uint8)

    if circular_mask:
        normalized = apply_circular_mask(normalized)
    return normalized


class BenGrahamTransform:
    """Torchvision-compatible callable applying Ben Graham retinal preprocessing."""

    def __init__(
        self,
        image_size: int = 224,
        sigma_x: float = 10.0,
        circular_mask: bool = True,
    ) -> None:
        self.image_size = image_size
        self.sigma_x = sigma_x
        self.circular_mask = circular_mask

    def __call__(self, img: Image.Image) -> Image.Image:
        arr = np.asarray(img.convert("RGB"))
        processed = ben_graham_preprocess(
            arr,
            image_size=self.image_size,
            sigma_x=self.sigma_x,
            circular_mask=self.circular_mask,
        )
        return Image.fromarray(processed)


class RandomRightAngleRotation:
    """Rotate PIL image randomly by 0, 90, 180, or 270 degrees (domain-safe)."""

    def __call__(self, img: Image.Image) -> Image.Image:
        k = int(torch.randint(0, 4, (1,)).item())
        if k == 0:
            return img
        return img.rotate(90 * k)


def build_transforms(
    image_size: int = 224,
    sigma_x: float = 10.0,
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
    use_ben_graham: bool = True,
) -> Dict[str, transforms.Compose]:
    """Build train and eval/test transform pipelines with domain-safe augmentations."""
    base_steps: List[Callable] = []
    if use_ben_graham:
        base_steps.append(BenGrahamTransform(image_size=image_size, sigma_x=sigma_x))
    else:
        base_steps.append(transforms.Resize((image_size, image_size)))

    train_transform = transforms.Compose(
        base_steps
        + [
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            RandomRightAngleRotation(),
            transforms.ColorJitter(brightness=0.15, contrast=0.15),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )

    eval_transform = transforms.Compose(
        base_steps
        + [
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )

    return {"train": train_transform, "eval": eval_transform}


def create_stratified_splits(
    df: pd.DataFrame,
    label_col: str = "diagnosis",
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split a labeled DataFrame into stratified 70% / 15% / 15% train/val/test sets."""
    total = train_ratio + val_ratio + test_ratio
    if not np.isclose(total, 1.0, atol=1e-5):
        raise ValueError(f"Split ratios must sum to 1.0, got {total:.4f}")

    train_df, temp_df = train_test_split(
        df,
        test_size=(1.0 - train_ratio),
        stratify=df[label_col],
        random_state=seed,
    )
    relative_test_size = test_ratio / (val_ratio + test_ratio)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test_size,
        stratify=temp_df[label_col],
        random_state=seed,
    )

    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def compute_inverse_class_weights(labels: np.ndarray, num_classes: int = 5) -> torch.Tensor:
    """Compute normalized inverse class frequency weights for Focal Loss alpha."""
    counts = np.bincount(labels.astype(int), minlength=num_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    inv_freq = 1.0 / counts
    weights = inv_freq / inv_freq.sum() * num_classes
    return torch.tensor(weights, dtype=torch.float32)


def generate_synthetic_ood_images(
    ood_dir: Path,
    count: int = 150,
    image_size: int = 224,
    seed: int = 42,
) -> List[Path]:
    """Populate data/ood/ with synthetic OOD images if empty.

    Generates three distinct corruption/OOD families in equal proportions:
    1. Heavy Gaussian noise
    2. Severe motion/Gaussian blur over geometric textures
    3. Inverted high-contrast patchwork patterns
    """
    ood_dir = Path(ood_dir)
    ood_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(
        [p for p in ood_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}]
    )
    if existing:
        return existing

    rng = np.random.default_rng(seed)
    generated: List[Path] = []
    for idx in range(count):
        mode = idx % 3
        if mode == 0:
            # Heavy Gaussian noise
            arr = rng.normal(loc=127.0, scale=65.0, size=(image_size, image_size, 3))
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        elif mode == 1:
            # Severe blur over random color blocks
            base = rng.integers(0, 256, size=(16, 16, 3), dtype=np.uint8)
            upscaled = cv2.resize(base, (image_size, image_size), interpolation=cv2.INTER_NEAREST)
            arr = cv2.GaussianBlur(upscaled, (31, 31), sigmaX=12.0)
        else:
            # Inverted geometric patches
            arr = np.zeros((image_size, image_size, 3), dtype=np.uint8)
            tile = 28
            for y in range(0, image_size, tile):
                for x in range(0, image_size, tile):
                    color = rng.integers(0, 256, size=3, dtype=np.uint8)
                    arr[y : y + tile, x : x + tile] = 255 - color
            noise = rng.normal(0, 20, size=arr.shape)
            arr = np.clip(arr.astype(np.float32) + noise, 0, 255).astype(np.uint8)

        out_path = ood_dir / f"ood_synthetic_{idx:03d}.png"
        Image.fromarray(arr).save(out_path)
        generated.append(out_path)

    return generated


def generate_synthetic_fundus_image(
    grade: int = 0,
    image_size: int = 256,
    seed: int = 42,
) -> np.ndarray:
    """Create a realistic synthetic fundus-like RGB image for demos and smoke tests."""
    rng = np.random.default_rng(seed + grade * 101)
    canvas = np.zeros((image_size, image_size, 3), dtype=np.uint8)
    center = (image_size // 2, image_size // 2)
    radius = int(image_size * 0.44)

    # Fundus background disc with radial shading
    y_grid, x_grid = np.ogrid[:image_size, :image_size]
    dist = np.sqrt((x_grid - center[0]) ** 2 + (y_grid - center[1]) ** 2)
    mask = dist <= radius
    radial = np.clip(1.0 - (dist / max(radius, 1)) ** 2 * 0.45, 0.0, 1.0)

    canvas[:, :, 0] = (radial * 205 * mask).astype(np.uint8)
    canvas[:, :, 1] = (radial * 95 * mask).astype(np.uint8)
    canvas[:, :, 2] = (radial * 45 * mask).astype(np.uint8)

    # Optic disc (bright yellow-orange region)
    od_center = (int(center[0] - radius * 0.35), center[1])
    cv2.circle(canvas, od_center, int(image_size * 0.075), (245, 195, 110), -1)

    # Retinal vascular tree
    for angle in np.linspace(-1.2, 1.2, 8):
        pts = [od_center]
        cur_x, cur_y = float(od_center[0]), float(od_center[1])
        for step in range(1, 7):
            cur_x += np.cos(angle + rng.normal(0, 0.22)) * (image_size * 0.07)
            cur_y += np.sin(angle + rng.normal(0, 0.22)) * (image_size * 0.07)
            pts.append((int(cur_x), int(cur_y)))
        for p1, p2 in zip(pts[:-1], pts[1:]):
            cv2.line(canvas, p1, p2, (125, 35, 22), thickness=2)

    # Grade-dependent lesions (microaneurysms, hemorrhages, exudates)
    num_lesions = grade * 6
    for idx in range(num_lesions):
        r = rng.uniform(0.08 * radius, 0.85 * radius)
        theta = rng.uniform(0, 2 * np.pi)
        lx = int(center[0] + r * np.cos(theta))
        ly = int(center[1] + r * np.sin(theta))
        if idx % 3 == 0 and grade >= 2:
            # Hard exudate
            cv2.circle(canvas, (lx, ly), int(rng.integers(2, 5)), (240, 215, 120), -1)
        else:
            # Microaneurysm / hemorrhage
            cv2.circle(canvas, (lx, ly), int(rng.integers(2, 3 + grade)), (95, 18, 18), -1)

    canvas = cv2.GaussianBlur(canvas, (3, 3), 0.8)
    canvas[~mask] = 0
    return canvas


class RetinalFundusDataset(Dataset):
    """PyTorch Dataset for APTOS 2019 retinal fundus images or generic image folders."""

    def __init__(
        self,
        df: Optional[pd.DataFrame] = None,
        images_dir: Optional[Path] = None,
        image_paths: Optional[List[Path]] = None,
        labels: Optional[List[int]] = None,
        transform: Optional[Callable] = None,
        extensions: Tuple[str, ...] = (".png", ".jpg", ".jpeg"),
    ) -> None:
        self.transform = transform
        self.samples: List[Tuple[Path, int]] = []

        if df is not None and images_dir is not None:
            images_dir = Path(images_dir)
            for _, row in df.iterrows():
                id_code = str(row["id_code"])
                label = int(row["diagnosis"]) if "diagnosis" in row else -1
                resolved: Optional[Path] = None
                for ext in extensions:
                    candidate = images_dir / f"{id_code}{ext}"
                    if candidate.exists():
                        resolved = candidate
                        break
                if resolved is None:
                    resolved = images_dir / f"{id_code}.png"
                self.samples.append((resolved, label))
        elif image_paths is not None:
            lbls = labels if labels is not None else [-1] * len(image_paths)
            self.samples = [(Path(p), int(l)) for p, l in zip(image_paths, lbls)]
        else:
            raise ValueError("Provide either (df, images_dir) or image_paths.")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        path, label = self.samples[idx]
        with Image.open(path) as img:
            rgb = img.convert("RGB")
            tensor = self.transform(rgb) if self.transform is not None else transforms.ToTensor()(rgb)
        return tensor, label


def load_aptos_dataframe(config: ProjectConfig) -> pd.DataFrame:
    """Load APTOS 2019 train.csv if present, raising a clear error otherwise."""
    if not config.aptos_csv.exists():
        raise FileNotFoundError(
            f"APTOS 2019 metadata not found at {config.aptos_csv}. "
            "Download from Kaggle (`kaggle competitions download -c aptos2019-blindness-detection`) "
            "and extract into data/raw/aptos2019/."
        )
    df = pd.read_csv(config.aptos_csv)
    if not {"id_code", "diagnosis"}.issubset(df.columns):
        raise ValueError(f"Expected columns ['id_code', 'diagnosis'] in {config.aptos_csv}")
    return df
