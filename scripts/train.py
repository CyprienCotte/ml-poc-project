"""Entraine ResNet18 fine-tune sur les 16 polices in-D.

Pipeline :
1. Charge GlyphDataset(in_d, augment=True) pour train, augment=False pour val/eval.
2. Split train/val 80/20 stratifie sur la police.
3. Entraine en classification (CrossEntropyLoss, Adam, 30 epochs).
4. Extrait les embeddings 512-dim sur tout le dataset (in-D + OOD).
5. Fit PCA(64) sur les embeddings in-D (debruite et reduit la dim).
6. Calcule les embeddings de reference (moyenne par police, L2-normalisee).
7. Calibre le seuil OOD via Youden's J max sur tout le dataset.
8. Sauvegarde FontSimilarityClassifier (resnet + pca + ref + threshold) en .joblib.
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from torch.utils.data import DataLoader, Subset

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR.parent / "src"))

from dataset import GlyphDataset, OOD_LABEL  # noqa: E402
from model import (  # noqa: E402
    FontSimilarityClassifier,
    build_resnet18,
    calibrate_threshold_youden,
    extract_embedding,
)

PROJECT_ROOT = SCRIPT_DIR.parent
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "font_similarity_resnet18.joblib"

SEED = 42
VAL_RATIO = 0.20
BATCH_SIZE = 32
EPOCHS = 30
LR = 1e-4
WEIGHT_DECAY = 1e-4
PCA_DIM = 64


def stratified_split(dataset: GlyphDataset, val_ratio: float, seed: int) -> tuple[list[int], list[int]]:
    rng = np.random.default_rng(seed)
    indices_by_label: dict[int, list[int]] = defaultdict(list)
    for i in range(len(dataset)):
        _, label = dataset[i]
        indices_by_label[int(label)].append(i)

    train_idx, val_idx = [], []
    for label, idx_list in indices_by_label.items():
        idx_array = np.array(idx_list)
        rng.shuffle(idx_array)
        n_val = max(1, int(round(len(idx_array) * val_ratio)))
        val_idx.extend(idx_array[:n_val].tolist())
        train_idx.extend(idx_array[n_val:].tolist())

    return train_idx, val_idx


def train_one_epoch(model, loader, optimizer, criterion, device) -> tuple[float, float]:
    model.train()
    total_loss, total_correct, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * x.size(0)
        total_correct += (logits.argmax(1) == y).sum().item()
        total += x.size(0)

    return total_loss / total, total_correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device) -> tuple[float, float]:
    model.eval()
    total_loss, total_correct, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = criterion(logits, y)

        total_loss += loss.item() * x.size(0)
        total_correct += (logits.argmax(1) == y).sum().item()
        total += x.size(0)

    return total_loss / total, total_correct / total


@torch.no_grad()
def extract_all_embeddings(model, dataset, device) -> tuple[np.ndarray, np.ndarray]:
    """Extrait les embeddings 512-dim ResNet pour tout le dataset (in-D + OOD)."""
    model.eval()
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

    # Datasets : train avec augmentation, val/eval sans
    train_dataset = GlyphDataset(partition="in_d", augment=True)
    eval_in_d = GlyphDataset(partition="in_d", augment=False)
    eval_all = GlyphDataset(partition="all", augment=False)
    n_classes = train_dataset.num_classes
    print(f"Dataset in-D : {len(train_dataset)} images, {n_classes} polices")
    print(f"Dataset all : {len(eval_all)} images")

    train_idx, val_idx = stratified_split(eval_in_d, VAL_RATIO, SEED)
    train_loader = DataLoader(Subset(train_dataset, train_idx), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(Subset(eval_in_d, val_idx), batch_size=BATCH_SIZE, shuffle=False)
    print(f"Train : {len(train_idx)} | Val : {len(val_idx)}")

    # Training
    model = build_resnet18(num_classes=n_classes).to(device)
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=LR,
        weight_decay=WEIGHT_DECAY,
    )
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0
    best_state = None
    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        print(
            f"Epoch {epoch:2d}/{EPOCHS} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.3f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.3f}"
        )
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    print(f"\nMeilleur val_acc : {best_val_acc:.3f}")
    model.load_state_dict(best_state)

    # Embeddings 512-dim sur tout le dataset
    print("Extraction des embeddings ResNet (512-dim) sur tout le dataset...")
    raw_embeddings_all, labels_all = extract_all_embeddings(model, eval_all, device)
    in_d_mask = labels_all != OOD_LABEL

    # Fit PCA sur les embeddings in-D
    print(f"Fit PCA : 512 -> {PCA_DIM} dim sur {in_d_mask.sum()} embeddings in-D...")
    pca = PCA(n_components=PCA_DIM, random_state=SEED)
    pca.fit(raw_embeddings_all[in_d_mask])
    print(f"  Variance expliquee : {pca.explained_variance_ratio_.sum():.3f}")

    # Projection PCA + L2 normalize pour tout le dataset
    projected_all = l2_normalize(pca.transform(raw_embeddings_all))

    # Embeddings de reference : moyenne par police in-D
    ref_embeddings = np.zeros((n_classes, PCA_DIM), dtype=np.float32)
    for k in range(n_classes):
        mask = labels_all == k
        mean_vec = projected_all[mask].mean(axis=0)
        norm = np.linalg.norm(mean_vec)
        ref_embeddings[k] = mean_vec / norm if norm > 0 else mean_vec

    # Calibration seuil OOD via Youden's J
    print("Calibration du seuil OOD via Youden's J...")
    sim = projected_all @ ref_embeddings.T
    max_sim = sim.max(axis=1)
    is_ood = labels_all == OOD_LABEL
    threshold = calibrate_threshold_youden(max_sim, is_ood)
    print(f"  Seuil calibre : {threshold:.4f}")

    # Build wrapper et sauvegarde
    labels_in_order = [eval_in_d.idx_to_label[i] for i in range(n_classes)]
    classifier = FontSimilarityClassifier(
        resnet=model.cpu(),
        reference_embeddings=ref_embeddings,
        reference_labels=labels_in_order,
        pca=pca,
        threshold=threshold,
        temperature=10.0,
    )
    joblib.dump(classifier, MODEL_PATH)
    print(f"Modele sauvegarde -> {MODEL_PATH}")


if __name__ == "__main__":
    main()
