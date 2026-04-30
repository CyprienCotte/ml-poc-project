# Font Similarity POC

Outil basé sur du **Deep Learning** et des méthodes mathématiques (PCA) qui, à partir d'un glyphe pixélisé, détermine si ce glyphe **provient d'une police connue** de la base, et si oui, retourne la **distribution de probabilités** sur les polices de référence (top-k des polices les plus proches).

Projet de cours noté — Albert School, BA-MS 2526, *Machine Learning — Achieving POC*.

---

## 1. Objectif

Étant donné une **image 50×50 d'un caractère** (a–z ou A–Z) :

1. **Décider** si le glyphe vient d'une police de la base (« Connu ») ou d'une police inconnue (« Inconnu ») — c'est de la **détection out-of-distribution (OOD)**.
2. **Si connu** : retourner le **top-k** des polices les plus probables avec une probabilité associée (softmax sur similarités cosinus).

L'application Streamlit accepte un fichier `.ttf` / `.otf` ou un glyphe à la volée et présente la décision + le top-k + une visualisation 2D (PCA).

## 2. Pipeline ML

```
.ttf / .otf
   ↓ rendu d'images 50×50 niveaux de gris (52 glyphes a–z + A–Z)
images de glyphes
   ↓ CNN (LeNet-like)
embedding par glyphe
   ↓ similarité cosinus avec embeddings de la base
vecteur de similarités sur les N polices in-D
   ↓
   ├── max(sim) > seuil ? ── OUI ──→ "Connu" + softmax(τ × sim) → top-k
   └─────────────────────── NON ──→ "Inconnu"
```

**PCA** intervient à deux endroits :

- (optionnel) réduction de dimension de l'embedding avant la similarité,
- visualisation 2D dans Streamlit (nuage des polices in-D + glyphe query).

## 3. Architectures

| Modèle | Type | Rôle |
| --- | --- | --- |
| **LeNet-like** | Petit CNN custom (~2 conv + 2 FC) | Modèle principal, entraîné from scratch |
| **ResNet pré-entraîné** | CNN ImageNet | Baseline, extraction de features sans ré-entraînement |
| **VGG16 pré-entraîné** | CNN ImageNet | Baseline, extraction de features sans ré-entraînement |

Les trois modèles sont enregistrés dans [src/config.py](src/config.py) (`MODELS`) et comparés via le même `compute_metrics`.

## 4. Protocole train/test

- **Split au niveau police** : sur les 24 polices, ~18 sont in-distribution (in-D), ~6 sont out-of-distribution (OOD).
- **Polices in-D** : utilisées pour entraîner le CNN ET pour constituer la base de référence.
- **Polices OOD** : jamais vues, simulent les "polices inconnues" au test.
- **Test set** : glyphes des 18 polices in-D (devraient être classés "Connu" + bonne police) **et** glyphes des 6 polices OOD (devraient être classés "Inconnu").

## 5. Métriques

| Métrique | Calculée sur | Sens |
| --- | --- | --- |
| `auroc_ood` | tout le test set | Qualité de la détection in-D vs OOD, indépendante du seuil |
| `top1_accuracy_inD` | glyphes in-D | Police prédite = police réelle |
| `top3_accuracy_inD` | glyphes in-D | Police réelle dans le top-3 |
| `unknown_recall` | glyphes OOD | Taux de glyphes OOD correctement classés "Inconnu" (au seuil par défaut) |

Le **seuil OOD** est exposé via un slider dans Streamlit pour ajustement à la volée.

## 6. Architecture du repo (template)

| Chemin | Rôle |
| --- | --- |
| [data/](data/) | `raw/` (24 polices brutes) + `processed/` (images 50×50 générées) |
| [models/](models/) | Modèles entraînés sérialisés (`.joblib` / `.pkl` / `.pickle`) |
| [notebooks/](notebooks/) | Exploration et expérimentation |
| [plots/](plots/) | Visualisations générées |
| [results/](results/) | `model_metrics.csv` |
| [scripts/main.py](scripts/main.py) | Orchestrateur fixe : data → models → metrics → CSV → Streamlit |
| [src/config.py](src/config.py) | Chemins, registre `MODELS`, config Streamlit |
| [src/data.py](src/data.py) | À implémenter : `load_dataset_split() -> (X_train, X_test, y_train, y_test)` |
| [src/metrics.py](src/metrics.py) | À implémenter : `compute_metrics(y_true, y_pred) -> dict[str, float]` |
| [src/app.py](src/app.py) | À customiser : `build_app() -> None` (Streamlit) |

**Contraintes** : signatures fixes pour `data.py`, `metrics.py`, `app.py` ; chaque modèle dans `MODELS` doit exposer `.predict(X)`.

## 7. Plan d'action (5 étapes)

- [x] **Étape 1** — Mettre à jour ce README avec le plan + lignes directrices
- [ ] **Étape 2** — Coder la génération des images pixélisées 50×50 → `data/processed/`
- [ ] **Étape 3** — Coder le modèle (LeNet-like, entraînement, sauvegarde)
- [ ] **Étape 4** — Compléter [src/data.py](src/data.py), [src/metrics.py](src/metrics.py), [src/results.py](src/results.py), [src/config.py](src/config.py)
- [ ] **Étape 5** — Coder l'application Streamlit dans [src/app.py](src/app.py)

## 8. Lignes directrices

- **Format des images** : 50×50, niveaux de gris (1 canal).
- **Caractères** : a–z + A–Z = 52 glyphes par police.
- **Modèles** : LeNet-like principal + ResNet/VGG pré-entraînés en baseline.
- **Score de ressemblance** : softmax sur similarités cosinus pour le top-k ; similarité max brute pour la décision OOD.
- **Seuil OOD** : exposé en slider Streamlit.
- **Bonnes pratiques Git** : commits atomiques, messages clairs, structure standard du template respectée.

## 9. Lancement

```bash
pip install -r requirements.txt
python scripts/main.py
```

Lance l'évaluation puis l'app Streamlit sur `http://localhost:8501`.
