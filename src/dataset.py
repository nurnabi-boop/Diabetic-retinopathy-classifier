"""APTOS 2019 dataset + albumentations pipelines.

The APTOS layout after `kaggle competitions download -c aptos2019-blindness-detection`
and unzipping is:

    data/aptos2019-blindness-detection/
        train.csv               id_code, diagnosis (0..4)
        test.csv                id_code only (no labels released)
        train_images/<id>.png
        test_images/<id>.png

We always preprocess with Ben Graham *before* augmentation. The
preprocessed image is in BGR uint8; we convert to RGB inside the
Dataset and let albumentations + ToTensorV2 do normalization.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from albumentations.pytorch import ToTensorV2
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import Dataset

from src.preprocessing import ben_graham

NUM_CLASSES = 5
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class APTOSPaths:
    """Resolves paths inside the APTOS dataset directory."""

    root: Path

    @property
    def train_csv(self) -> Path:
        return self.root / "train.csv"

    @property
    def train_images(self) -> Path:
        return self.root / "train_images"

    @property
    def test_csv(self) -> Path:
        return self.root / "test.csv"

    @property
    def test_images(self) -> Path:
        return self.root / "test_images"


def load_train_df(data_dir: str | Path) -> pd.DataFrame:
    paths = APTOSPaths(Path(data_dir))
    if not paths.train_csv.exists():
        raise FileNotFoundError(
            f"train.csv not found at {paths.train_csv}. "
            "Run: kaggle competitions download -c aptos2019-blindness-detection -p data"
        )
    df = pd.read_csv(paths.train_csv)
    df["path"] = df["id_code"].map(lambda x: str(paths.train_images / f"{x}.png"))
    return df


def make_folds(df: pd.DataFrame, n_splits: int = 5, seed: int = 42) -> pd.DataFrame:
    """Add a `fold` column with stratified K-fold assignments."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    df = df.copy()
    df["fold"] = -1
    for fold, (_, val_idx) in enumerate(skf.split(df, df["diagnosis"])):
        df.loc[df.index[val_idx], "fold"] = fold
    return df


def class_weights(labels: Sequence[int], num_classes: int = NUM_CLASSES) -> torch.Tensor:
    """Inverse-frequency weights, normalized to mean 1. Used by CE loss."""
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    counts = np.where(counts == 0, 1.0, counts)
    inv = 1.0 / counts
    inv = inv * (num_classes / inv.sum())
    return torch.tensor(inv, dtype=torch.float32)


def train_transforms(image_size: int = 384) -> A.Compose:
    """Augmentations chosen to be safe for fundus photography.

    - Rotations and flips: orientation is not diagnostic.
    - CLAHE: extra local-contrast variation helps generalize across
      camera vendors.
    - Brightness/contrast: matches device-to-device variation.
    - We deliberately avoid heavy colour shifts (HueSat) — the red/orange
      retinal palette carries diagnostic signal.
    """
    return A.Compose(
        [
            A.Resize(image_size, image_size),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.Rotate(limit=180, border_mode=cv2.BORDER_CONSTANT, p=0.7),
            A.RandomBrightnessContrast(
                brightness_limit=0.2, contrast_limit=0.2, p=0.5
            ),
            A.CLAHE(clip_limit=2.0, p=0.3),
            A.ShiftScaleRotate(
                shift_limit=0.05,
                scale_limit=0.1,
                rotate_limit=0,
                border_mode=cv2.BORDER_CONSTANT,
                p=0.5,
            ),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )


def val_transforms(image_size: int = 384) -> A.Compose:
    return A.Compose(
        [
            A.Resize(image_size, image_size),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )


class APTOSDataset(Dataset):
    """Returns (image_tensor, label) tuples.

    Set `cache_preprocessed=True` to keep Ben Graham outputs in memory
    after the first epoch. With ~3.6k images at 512x512x3 uint8 that's
    ~2.7 GB — fine for most workstations and removes the JPEG decode +
    Gaussian blur from the per-batch hot path.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        transform: A.Compose | None,
        image_size: int = 384,
        ben_size: int = 512,
        cache_preprocessed: bool = False,
        load_fn: Callable[[str, int], np.ndarray] | None = None,
    ) -> None:
        if "path" not in df.columns:
            raise ValueError("df must have a `path` column (use load_train_df)")
        if "diagnosis" not in df.columns:
            raise ValueError("df must have a `diagnosis` column")
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.image_size = image_size
        self.ben_size = ben_size
        self.cache_preprocessed = cache_preprocessed
        self._cache: dict[int, np.ndarray] = {}
        self._load_fn = load_fn or self._default_load

    def _default_load(self, path: str, ben_size: int) -> np.ndarray:
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"could not read {path}")
        return ben_graham(img, image_size=ben_size)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        if self.cache_preprocessed and idx in self._cache:
            img = self._cache[idx]
        else:
            row = self.df.iloc[idx]
            img = self._load_fn(row["path"], self.ben_size)
            if self.cache_preprocessed:
                self._cache[idx] = img

        # cv2 returns BGR, albumentations expects RGB
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if self.transform is not None:
            img_rgb = self.transform(image=img_rgb)["image"]

        label = int(self.df.iloc[idx]["diagnosis"])
        return img_rgb, label


def split_by_fold(
    df: pd.DataFrame, fold: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if "fold" not in df.columns:
        raise ValueError("df must have a `fold` column (call make_folds first)")
    val = df[df["fold"] == fold].reset_index(drop=True)
    train = df[df["fold"] != fold].reset_index(drop=True)
    return train, val
