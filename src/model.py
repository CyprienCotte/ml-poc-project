"""ResNet18 fine-tune + wrapper FontSimilarityClassifier.

Architecture :
- ResNet18 pre-entraine ImageNet (torchvision)
- Couches gelees : conv1, bn1, layer1, layer2 (features bas-niveau universelles)
- Couches fine-tunees : layer3, layer4, fc
- fc remplacee par Linear(512, num_classes) pour classification des polices in-D

L'embedding utilise pour la similarity = sortie de avgpool (512 dim, avant fc).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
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

    .predict(X) accepte des images (tensor (N, 3, 224, 224) deja normalisees)
    et retourne un dict :
    - "predicted_label" : ndarray (N,) indice de police ou -1 pour Inconnu
    - "max_similarity" : ndarray (N,) similarite max brute (pour AUROC)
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

    def predict(self, X: torch.Tensor) -> dict[str, np.ndarray]:
        """Inference complete sur un batch d'images.

        Args:
            X: tenseur (N, 3, 224, 224) deja normalise (sortie GlyphDataset).

        Returns:
            dict avec predicted_label, max_similarity, softmax_distribution.
        """
        device = next(self.resnet.parameters()).device

        with torch.no_grad():
            embeddings = extract_embedding(self.resnet, X.to(device))
            embeddings = F.normalize(embeddings, p=2, dim=1).cpu().numpy()

        ref = self.reference_embeddings  # deja L2-normalise
        sim = embeddings @ ref.T  # (N, N_inD)

        max_sim = sim.max(axis=1)
        argmax = sim.argmax(axis=1)

        # Decision OOD via seuil sur la similarite max brute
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
