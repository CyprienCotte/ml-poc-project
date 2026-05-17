"""Baseline : ResNet18 pre-entraine ImageNet SANS fine-tuning.

Sert de point de comparaison pour mesurer l'apport du fine-tuning sur les polices.
Pipeline identique a scripts/train.py mais sans entrainement :
1. Charge ResNet18 ImageNet (pas de fine-tune).
2. Extrait les embeddings 512-dim sur tout le dataset (in-D + OOD).
3. Fit PCA(64) sur les embeddings in-D.
4. Calcule les embeddings de reference (moyenne par police in-D).
5. Calibre le seuil OOD via Youden's J.
6. Sauvegarde le FontSimilarityClassifier baseline.
"""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.decomposition import PCA
from torch.utils.data import DataLoader
from torchvision import models

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR.parent / "src"))

from dataset import GlyphDataset, OOD_LABEL  # noqa: E402
from model import (  # noqa: E402
    FontSimilarityClassifier,
    calibrate_threshold_youden,
    extract_embedding,
)

PROJECT_ROOT = SCRIPT_DIR.parent
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "baseline_resnet18.joblib"

SEED = 42
BATCH_SIZE = 32
PCA_DIM = 64


def build_pretrained_resnet18() -> torch.nn.Module:
    """ResNet18 ImageNet brut. La fc reste celle d'ImageNet (1000 classes).

    On l'utilise uniquement pour extract_embedding() qui s'arrete avant la fc.
    """
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    return model.eval()


@torch.no_grad()
def extract_all_embeddings(model, dataset, device) -> tuple[np.ndarray, np.ndarray]:
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)
    all_emb, all_labels = [], []
    for x, y in loader:
        emb = extract_embedding(model, x.to(device)).cpu().numpy()
        all_emb.append(emb)
        all_labels.append(y.numpy())
    return np.concatenate(all_emb, axis=0), np.concatenate(all_labels, axis=0)


def l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return x / norms


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device : {device}")

    eval_all = GlyphDataset(partition="all", augment=False)
    eval_in_d_only = GlyphDataset(partition="in_d", augment=False)
    n_classes = eval_in_d_only.num_classes
    print(f"Dataset all : {len(eval_all)} images, {n_classes} polices in-D")

    print("Construction de ResNet18 ImageNet pre-entraine (sans fine-tuning)...")
    model = build_pretrained_resnet18().to(device)

    print("Extraction des embeddings ResNet (512-dim) sur tout le dataset...")
    raw_embeddings_all, labels_all = extract_all_embeddings(model, eval_all, device)
    in_d_mask = labels_all != OOD_LABEL

    print(f"Fit PCA : 512 -> {PCA_DIM} dim sur {in_d_mask.sum()} embeddings in-D...")
    pca = PCA(n_components=PCA_DIM, random_state=SEED)
    pca.fit(raw_embeddings_all[in_d_mask])
    print(f"  Variance expliquee : {pca.explained_variance_ratio_.sum():.3f}")

    projected_all = l2_normalize(pca.transform(raw_embeddings_all))

    ref_embeddings = np.zeros((n_classes, PCA_DIM), dtype=np.float32)
    for k in range(n_classes):
        mask = (labels_all == k)
        mean_vec = projected_all[mask].mean(axis=0)
        norm = np.linalg.norm(mean_vec)
        ref_embeddings[k] = mean_vec / norm if norm > 0 else mean_vec

    print("Calibration du seuil OOD via Youden's J...")
    sim = projected_all @ ref_embeddings.T
    max_sim = sim.max(axis=1)
    is_ood = labels_all == OOD_LABEL
    threshold = calibrate_threshold_youden(max_sim, is_ood)
    print(f"  Seuil calibre : {threshold:.4f}")

    labels_in_order = [eval_in_d_only.idx_to_label[i] for i in range(n_classes)]
    classifier = FontSimilarityClassifier(
        resnet=model.cpu(),
        reference_embeddings=ref_embeddings,
        reference_labels=labels_in_order,
        pca=pca,
        threshold=threshold,
        temperature=10.0,
    )
    joblib.dump(classifier, MODEL_PATH)
    print(f"Baseline sauvegarde -> {MODEL_PATH}")


if __name__ == "__main__":
    main()
