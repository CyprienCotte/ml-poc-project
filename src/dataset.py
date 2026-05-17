"""Dataset PyTorch pour les glyphes pixelises 50x50.

Lit data/processed/manifest.csv et applique les transformations :
- Upscale 50x50 -> 224x224 (interpolation bilineaire)
- Duplication channel 1 -> 3 (pour ResNet pre-entraine)
- Normalization avec mean/std ImageNet
- (optionnel) Data augmentation conservatrice pour le training

Mode in_d : retourne (image, font_label_int) pour l'entrainement classification.
Mode all : retourne (image, font_label_int_ou_-1) pour l'evaluation OOD.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = PROJECT_ROOT / "data" / "processed" / "manifest.csv"

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
INPUT_SIZE = 224

OOD_LABEL = -1


def build_eval_transform() -> transforms.Compose:
    """Pipeline 50x50 grayscale -> 224x224x3 normalise ImageNet (sans augmentation)."""
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def build_train_transform() -> transforms.Compose:
    """Pipeline + data augmentation conservatrice (pas de rotation ni flip)."""
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
        transforms.RandomAffine(
            degrees=0,
            translate=(0.05, 0.05),
            scale=(0.95, 1.05),
            fill=0,
        ),
        transforms.ColorJitter(brightness=0.2),
        transforms.RandomApply(
            [transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0))],
            p=0.3,
        ),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


class GlyphDataset(Dataset):
    def __init__(
        self,
        partition: Literal["in_d", "ood", "all"] = "in_d",
        manifest_path: Path = MANIFEST_PATH,
        augment: bool = False,
    ) -> None:
        df = pd.read_csv(manifest_path)
        if partition != "all":
            df = df[df["partition"] == partition].reset_index(drop=True)

        self.df = df
        self.transform = build_train_transform() if augment else build_eval_transform()

        # Mapping label stable : on lit toujours le manifest complet pour avoir
        # le mapping label, meme si le dataset courant ne contient que la partition OOD.
        full_df = pd.read_csv(manifest_path)
        in_d_slugs = sorted(full_df.loc[full_df["partition"] == "in_d", "font_slug"].unique())
        self.label_to_idx = {slug: i for i, slug in enumerate(in_d_slugs)}
        self.idx_to_label = {i: slug for slug, i in self.label_to_idx.items()}

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        row = self.df.iloc[idx]
        image_path = PROJECT_ROOT / row["image_path"]
        image = Image.open(image_path).convert("L")
        x = self.transform(image)

        if row["partition"] == "in_d":
            y = self.label_to_idx[row["font_slug"]]
        else:
            y = OOD_LABEL

        return x, y

    @property
    def num_classes(self) -> int:
        return len(self.label_to_idx)
