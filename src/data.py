"""Implementation du contrat load_dataset_split pour scripts/main.py.

Retourne :
- X_train, y_train : None (le modele est deja entraine via scripts/train.py).
- X_test : GlyphDataset partition="all" (1144 glyphes : 832 in-D + 312 OOD).
- y_test : ndarray de labels alignes a l'ordre du Dataset (-1 pour OOD, 0-15 pour in-D).

Le format X_test = Dataset PyTorch est consomme par FontSimilarityClassifier.predict()
qui sait iterer en interne via un DataLoader (batch_size=32) sans charger 700MB en RAM.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

# Garantit que src/ est dans sys.path pour importer dataset (run via main.py)
_SRC_DIR = Path(__file__).resolve().parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from dataset import OOD_LABEL, GlyphDataset  # noqa: E402


def load_dataset_split() -> tuple[None, GlyphDataset, None, np.ndarray]:
    """Retourne (X_train, X_test, y_train, y_test) pour scripts/main.py.

    X_test : Dataset PyTorch (toutes les images in-D + OOD), iteration deterministe.
    y_test : labels alignes avec l'ordre du Dataset (-1 pour OOD, 0-15 pour in-D).
    """
    dataset = GlyphDataset(partition="all")

    labels = []
    for row in dataset.df.itertuples(index=False):
        if row.partition == "in_d":
            labels.append(dataset.label_to_idx[row.font_slug])
        else:
            labels.append(OOD_LABEL)
    y_test = np.array(labels, dtype=np.int64)

    return None, dataset, None, y_test
