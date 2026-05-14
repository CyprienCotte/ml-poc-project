"""Entraine ResNet18 fine-tune sur les 16 polices in-D.

Pipeline :
1. Charge GlyphDataset (in_d).
2. Split train/val 80/20 stratifie sur la police.
3. Entraine en classification (CrossEntropyLoss, Adam, ~20 epochs).
4. Calcule les embeddings de reference (un par police in-D).
5. Construit FontSimilarityClassifier et sauvegarde via joblib.
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR.parent / "src"))

from dataset import GlyphDataset  # noqa: E402
from model import (  # noqa: E402
    FontSimilarityClassifier,
    build_resnet18,
    extract_embedding,
)

PROJECT_ROOT = SCRIPT_DIR.parent
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "font_similarity_resnet18.joblib"

SEED = 42
VAL_RATIO = 0.20
BATCH_SIZE = 32
EPOCHS = 20
LR = 1e-4
WEIGHT_DECAY = 1e-4


def stratified_split(dataset: GlyphDataset, val_ratio: float, seed: int) -> tuple[list[int], list[int]]:
    """Split train/val stratifie sur la police (label).

    Garantit que chaque police a au moins quelques echantillons en val.
    """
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


def compute_reference_embeddings(model, dataset, device) -> tuple[np.ndarray, list[str]]:
    """Pour chaque police in-D, calcule l'embedding moyen sur tous ses glyphes."""
    model.eval()
    embeddings_by_label: dict[int, list[np.ndarray]] = defaultdict(list)

    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)
    with torch.no_grad():
        for x, y in loader:
            emb = extract_embedding(model, x.to(device))
            emb = F.normalize(emb, p=2, dim=1).cpu().numpy()
            for vec, label in zip(emb, y.numpy()):
                embeddings_by_label[int(label)].append(vec)

    n_labels = max(embeddings_by_label.keys()) + 1
    ref_embeddings = np.zeros((n_labels, emb.shape[1]), dtype=np.float32)
    for label, vecs in embeddings_by_label.items():
        mean_vec = np.mean(vecs, axis=0)
        ref_embeddings[label] = mean_vec / np.linalg.norm(mean_vec)  # re-normalize

    labels_in_order = [dataset.idx_to_label[i] for i in range(n_labels)]
    return ref_embeddings, labels_in_order


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device : {device}")

    full_dataset = GlyphDataset(partition="in_d")
    print(f"Dataset in-D : {len(full_dataset)} images, {full_dataset.num_classes} polices")

    train_idx, val_idx = stratified_split(full_dataset, VAL_RATIO, SEED)
    train_loader = DataLoader(Subset(full_dataset, train_idx), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(Subset(full_dataset, val_idx), batch_size=BATCH_SIZE, shuffle=False)
    print(f"Train : {len(train_idx)} | Val : {len(val_idx)}")

    model = build_resnet18(num_classes=full_dataset.num_classes).to(device)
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

    print("Calcul des embeddings de reference (toutes images in-D)...")
    ref_embeddings, ref_labels = compute_reference_embeddings(model, full_dataset, device)

    classifier = FontSimilarityClassifier(
        resnet=model.cpu(),
        reference_embeddings=ref_embeddings,
        reference_labels=ref_labels,
        threshold=0.5,
        temperature=10.0,
    )
    joblib.dump(classifier, MODEL_PATH)
    print(f"Modele sauvegarde -> {MODEL_PATH}")


if __name__ == "__main__":
    main()