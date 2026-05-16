"""ResNet18 fine-tune + wrapper FontSimilarityClassifier.

Architecture :
- ResNet18 pre-entraine ImageNet (torchvision)
- Couches gelees : conv1, bn1, layer1, layer2 (features bas-niveau universelles)
- Couches fine-tunees : layer3, layer4, fc
- fc remplacee par Linear(512, num_classes) pour classification des polices in-D

L'embedding utilise pour la similarity = sortie de avgpool (512 dim, avant fc).

Le wrapper FontSimilarityClassifier expose .predict(X) compatible avec le
contrat du template. X peut etre :
- un torch.Tensor (N, 3, 224, 224) -> batch unique (usage Streamlit en live)
- un torch.utils.data.Dataset -> iteration interne via DataLoader (usage main.py)
"""

from __future__ import annotations

from typing import Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import models


def build_resnet18(num_classes: int) -> nn.Module:
    """ResNet18 pre-entraine, gel des premiers blocs, FC remplacee."""
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

    for name, param in model.named_parameters():
        if name.startswith(("conv1", "bn1", "layer1", "layer2")):
            param.requires_grad = False

    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)

    return model


def extract_embedding(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Forward jusqu'a l'avgpool (avant fc) -> embedding 512-dim."""
    x = model.conv1(x)
    x = model.bn1(x)
    x = model.relu(x)
    x = model.maxpool(x)
    x = model.layer1(x)
    x = model.layer2(x)
    x = model.layer3(x)
    x = model.layer4(x)
    x = model.avgpool(x)
    return torch.flatten(x, 1)


class FontSimilarityClassifier:
    """Wrapper picklable exposant .predict(X) pour le contrat du template.

    .predict(X) accepte un torch.Tensor batche OU un Dataset PyTorch et retourne :
    - "predicted_label" : ndarray (N,) indice de police ou -1 pour Inconnu
    - "max_similarity"  : ndarray (N,) similarite max brute (pour AUROC)
    - "softmax_distribution" : ndarray (N, N_inD) distribution sur les polices ref
    """

    def __init__(
        self,
        resnet: nn.Module,
        reference_embeddings: np.ndarray,
        reference_labels: list[str],
        threshold: float = 0.5,
        temperature: float = 10.0,
    ) -> None:
        self.resnet = resnet.eval()
        self.reference_embeddings = reference_embeddings
        self.reference_labels = reference_labels
        self.threshold = threshold
        self.temperature = temperature

    def predict(
        self, X: Union[torch.Tensor, Dataset], batch_size: int = 32
    ) -> dict[str, np.ndarray]:
        """Inference sur un tensor batche ou un Dataset PyTorch."""
        if isinstance(X, torch.Tensor):
            embeddings = self._extract_normalized_embeddings(X)
        elif isinstance(X, Dataset):
            loader = DataLoader(X, batch_size=batch_size, shuffle=False)
            all_emb = []
            for x, _ in loader:
                all_emb.append(self._extract_normalized_embeddings(x))
            embeddings = np.concatenate(all_emb, axis=0)
        else:
            raise TypeError(
                f"X must be a torch.Tensor or a torch.utils.data.Dataset, "
                f"got {type(X).__name__}"
            )

        return self._scores_from_embeddings(embeddings)

    def _extract_normalized_embeddings(self, x: torch.Tensor) -> np.ndarray:
        device = next(self.resnet.parameters()).device
        with torch.no_grad():
            emb = extract_embedding(self.resnet, x.to(device))
            emb = F.normalize(emb, p=2, dim=1).cpu().numpy()
        return emb

    def _scores_from_embeddings(self, embeddings: np.ndarray) -> dict[str, np.ndarray]:
        ref = self.reference_embeddings  # deja L2-normalise
        sim = embeddings @ ref.T  # (N, N_inD)

        max_sim = sim.max(axis=1)
        argmax = sim.argmax(axis=1)
        predicted_label = np.where(max_sim >= self.threshold, argmax, -1)

        # Softmax temperature pour le top-k, avec stabilite numerique
        logits = self.temperature * sim
        logits = logits - logits.max(axis=1, keepdims=True)
        softmax = np.exp(logits)
        softmax /= softmax.sum(axis=1, keepdims=True)

        return {
            "predicted_label": predicted_label,
            "max_similarity": max_sim,
            "softmax_distribution": softmax,
        }
