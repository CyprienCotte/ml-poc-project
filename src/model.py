"""ResNet18 fine-tune + wrapper FontSimilarityClassifier.

Architecture :
- ResNet18 pre-entraine ImageNet (torchvision)
- Couches gelees : conv1, bn1, layer1, layer2 (features bas-niveau universelles)
- Couches fine-tunees : layer3, layer4, fc

Pipeline d'inference :
1. Image -> ResNet -> embedding 512-dim (avant fc)
2. (optionnel) PCA -> embedding 64-dim
3. L2 normalize
4. Cosine similarity vs reference_embeddings
5. Decision :
   - Si max(sim) >= threshold -> argmax = police predite
   - Sinon -> -1 (Inconnu)
6. softmax(temperature * sim) -> distribution top-k

Le wrapper FontSimilarityClassifier est picklable et compatible avec le contrat
.predict(X) du template. X peut etre un torch.Tensor batche ou un Dataset PyTorch.
"""

from __future__ import annotations

from typing import Optional, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA
from torch.utils.data import DataLoader, Dataset
from torchvision import models


def build_resnet18(num_classes: int, freeze_low_level: bool = True) -> nn.Module:
    """ResNet18 pre-entraine. Si freeze_low_level, gel des premiers blocs.

    Args:
        num_classes: nombre de classes pour la fc finale.
        freeze_low_level: si True, gel conv1+bn1+layer1+layer2.
    """
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

    if freeze_low_level:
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
    """Wrapper picklable expose .predict(X) pour le contrat du template.

    Pipeline d'inference :
    1. ResNet18 extrait l'embedding (512-dim)
    2. (optionnel) PCA reduit a une dim plus petite
    3. L2 normalize
    4. Cosine similarity vs reference_embeddings (deja L2-normalises et projetes)
    5. Decision Connu/Inconnu via seuil + softmax temperature pour top-k

    .predict(X) accepte :
    - torch.Tensor (N, 3, 224, 224) deja normalise (usage Streamlit en live)
    - torch.utils.data.Dataset (usage scripts/main.py)
    """

    def __init__(
        self,
        resnet: nn.Module,
        reference_embeddings: np.ndarray,
        reference_labels: list[str],
        pca: Optional[PCA] = None,
        threshold: float = 0.5,
        temperature: float = 10.0,
    ) -> None:
        self.resnet = resnet.eval()
        self.reference_embeddings = reference_embeddings  # deja projete + L2-normalise
        self.reference_labels = reference_labels
        self.pca = pca
        self.threshold = threshold
        self.temperature = temperature

    def predict(
        self, X: Union[torch.Tensor, Dataset], batch_size: int = 32
    ) -> dict[str, np.ndarray]:
        """Inference sur un tensor batche ou un Dataset PyTorch."""
        embeddings = self.extract_embeddings(X, batch_size=batch_size)
        return self._scores_from_embeddings(embeddings)

    def extract_embeddings(
        self, X: Union[torch.Tensor, Dataset], batch_size: int = 32
    ) -> np.ndarray:
        """Retourne les embeddings projetes + L2-normalises (utilisable pour viz)."""
        if isinstance(X, torch.Tensor):
            return self._extract_processed_embeddings(X)
        if isinstance(X, Dataset):
            loader = DataLoader(X, batch_size=batch_size, shuffle=False)
            all_emb = []
            for x, _ in loader:
                all_emb.append(self._extract_processed_embeddings(x))
            return np.concatenate(all_emb, axis=0)
        raise TypeError(
            f"X must be a torch.Tensor or a torch.utils.data.Dataset, "
            f"got {type(X).__name__}"
        )

    def scores_from_embeddings(self, embeddings: np.ndarray) -> dict[str, np.ndarray]:
        """Public wrapper autour de _scores_from_embeddings (utile pour l'app)."""
        return self._scores_from_embeddings(embeddings)

    def _extract_processed_embeddings(self, x: torch.Tensor) -> np.ndarray:
        """ResNet -> (optionnel PCA) -> L2 normalize."""
        device = next(self.resnet.parameters()).device
        with torch.no_grad():
            emb = extract_embedding(self.resnet, x.to(device))
            emb = emb.cpu().numpy()

        if self.pca is not None:
            emb = self.pca.transform(emb)

        # L2 normalize en numpy (pour que cosine similarity = dot product)
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return emb / norms

    def _scores_from_embeddings(self, embeddings: np.ndarray) -> dict[str, np.ndarray]:
        ref = self.reference_embeddings  # deja projete + L2-normalise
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


def calibrate_threshold_youden(
    max_similarities: np.ndarray, is_ood: np.ndarray
) -> float:
    """Calibre le seuil OOD via Youden's J statistic (max TPR - FPR).

    Args:
        max_similarities: ndarray (N,) similarites max brutes.
        is_ood: ndarray (N,) booleen, True si glyphe OOD.

    Returns:
        Seuil optimal sur max_similarities (en dessous -> classer "Inconnu").
    """
    from sklearn.metrics import roc_curve

    # On veut detecter in-D (1) vs OOD (0). Score eleve = in-D probable.
    y_true = (~is_ood).astype(np.int32)
    fpr, tpr, thresholds = roc_curve(y_true, max_similarities)
    j_scores = tpr - fpr
    best_idx = int(np.argmax(j_scores))
    return float(thresholds[best_idx])
