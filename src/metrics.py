"""Implementation du contrat compute_metrics pour scripts/main.py.

Quatre metriques sur la tache de font similarity / OOD detection :
- auroc_ood       : qualite de la detection in-D vs OOD (sur max_similarity),
                    independante du seuil.
- top1_accuracy_inD : police predite = police reelle (sur glyphes in-D).
- top3_accuracy_inD : police reelle dans le top-3 du softmax (sur glyphes in-D).
- unknown_recall  : taux de glyphes OOD bien classes "Inconnu" au seuil par defaut.

Convention y_true : -1 pour OOD, 0..N_inD-1 pour les polices in-D.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score


def compute_metrics(y_true: np.ndarray, y_pred: dict[str, Any]) -> dict[str, float]:
    """Calcule les 4 metriques du projet font similarity.

    Args:
        y_true: ndarray (N,). -1 pour OOD, 0..N_inD-1 pour les polices in-D.
        y_pred: dict produit par FontSimilarityClassifier.predict() avec :
            - "predicted_label" : ndarray (N,)
            - "max_similarity"  : ndarray (N,)
            - "softmax_distribution" : ndarray (N, N_inD)

    Returns:
        dict[str, float] : 4 metriques numeriques.
    """
    predicted_label = np.asarray(y_pred["predicted_label"])
    max_sim = np.asarray(y_pred["max_similarity"])
    softmax = np.asarray(y_pred["softmax_distribution"])
    y_true = np.asarray(y_true)

    ood_mask = y_true == -1
    in_d_mask = ~ood_mask

    # AUROC : score eleve = plus probable OOD = max_sim faible -> on inverse le signe
    auroc = float(roc_auc_score(ood_mask.astype(np.int32), -max_sim))

    # Top-1 accuracy in-D : exact match sur les glyphes in-D
    top1 = float((predicted_label[in_d_mask] == y_true[in_d_mask]).mean())

    # Top-3 accuracy in-D : la police reelle est-elle dans le top-3 du softmax ?
    softmax_inD = softmax[in_d_mask]
    y_true_inD = y_true[in_d_mask]
    top3_indices = np.argsort(-softmax_inD, axis=1)[:, :3]
    top3 = float(np.any(top3_indices == y_true_inD[:, None], axis=1).mean())

    # Unknown recall : glyphes OOD bien classes "Inconnu" au seuil par defaut
    unknown_recall = float((predicted_label[ood_mask] == -1).mean())

    return {
        "auroc_ood": auroc,
        "top1_accuracy_inD": top1,
        "top3_accuracy_inD": top3,
        "unknown_recall": unknown_recall,
    }
