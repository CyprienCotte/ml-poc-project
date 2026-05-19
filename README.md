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

## 3. Architecture

| Modèle | Type | Rôle |
| --- | --- | --- |
| **ResNet18 fine-tuné** | CNN pré-entraîné ImageNet, fine-tuné sur les glyphes (gel conv1+layer1+layer2, fine-tune layer3+layer4+FC) | Modèle unique pour cette POC |

**Stratégie** : transfer learning. Tâche d'entraînement = classification des 16 polices in-D ; on extrait l'embedding avant le softmax pour la similarity learning (approche type FaceNet). Inputs adaptés : `50×50×1 → 224×224×3` (upscale + duplication channel) pour rester compatible avec les poids ImageNet.

Le modèle est enregistré dans [src/config.py](src/config.py) (`MODELS`) et évalué via `compute_metrics`.

## 4. Protocole train/test

- **Split au niveau police** : sur les **22 polices retenues** (voir §10), **16 sont in-distribution (in-D)**, **6 sont out-of-distribution (OOD)** (seed=42, ratio OOD=0.25).
- **Polices in-D** : utilisées pour entraîner le CNN ET pour constituer la base de référence.
- **Polices OOD** : jamais vues, simulent les "polices inconnues" au test.
- **Test set** : glyphes des polices in-D (devraient être classés "Connu" + bonne police) **et** glyphes des polices OOD (devraient être classés "Inconnu").
- **Reproductibilité** : split déterministe via `random_state=42`, persisté dans `data/processed/split.json`.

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
| [data/](data/) | `raw/` (polices brutes versionnées) + `processed/` (images 50×50 générées, ignoré par git) |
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
- [x] **Étape 2** — Coder la génération des images pixélisées 50×50 → `data/processed/`
- [x] **Étape 3** — Coder le modèle (ResNet18 fine-tuné, entraînement, sauvegarde)
- [x] **Étape 4** — Compléter [src/data.py](src/data.py), [src/metrics.py](src/metrics.py), [src/config.py](src/config.py)
- [x] **Étape 5** — Coder l'application Streamlit dans [src/app.py](src/app.py)

## 8. Lignes directrices

- **Format des images** : 50×50, niveaux de gris (1 canal).
- **Caractères** : a–z + A–Z = 52 glyphes par police.
- **Modèle** : ResNet18 pré-entraîné ImageNet, fine-tuné par transfer learning sur les 16 polices in-D.
- **Score de ressemblance** : softmax sur similarités cosinus pour le top-k ; similarité max brute pour la décision OOD.
- **Seuil OOD** : exposé en slider Streamlit.
- **Bonnes pratiques Git** : commits atomiques, messages clairs, structure standard du template respectée.

## 9. Lancement

### Lancement complet (pipeline reproductible)

Pour relancer toute la chaîne depuis un clone propre :

```bash
pip install -r requirements.txt
python scripts/run_pipeline.py    # enchaîne dataset + training + baseline
python -m streamlit run src/app.py
```

Le script [scripts/run_pipeline.py](scripts/run_pipeline.py) enchaîne dans l'ordre :

1. `build_dataset.py` — rend les 1144 images 50×50 dans `data/processed/`
2. `train.py` — entraîne le ResNet18 fine-tuné (~15-25 min sur CPU)
3. `build_baseline.py` — construit le baseline ResNet18 brut (~1 min)

Par défaut, le script **skippe les étapes dont l'output existe déjà**. Pour tout regénérer :

```bash
python scripts/run_pipeline.py --force
```

### Lancement étape par étape

Si tu veux lancer chaque étape manuellement :

```bash
pip install -r requirements.txt
python scripts/build_dataset.py
python scripts/train.py
python scripts/build_baseline.py
python scripts/main.py            # évalue les modèles + lance Streamlit
```

L'app Streamlit est servie sur `http://localhost:8501`.

### Note sur la reproductibilité stricte des chiffres

Même avec `torch.manual_seed(42)`, les chiffres exacts (val_acc, AUROC, etc.) peuvent varier de **±1-3 points** entre deux exécutions sur des machines différentes (versions PyTorch/CUDA, ordre des opérations multi-thread, CPU vs GPU). Le pipeline est **fonctionnellement reproductible** (mêmes ordres de grandeur, même structure), pas strictement reproductible bit-pour-bit.

## 10. Note de reproductibilité — polices exclues

Deux fichiers présents à l'origine ont été **exclus du repo** car leur licence interdit la redistribution publique :

- `Valentine Heart PERSONAL USE ONLY!.ttf`
- `Valentine Rose PERSONAL USE ONLY!.ttf`

Ces fichiers sont listés dans [.gitignore](.gitignore) **et** explicitement filtrés par [scripts/build_dataset.py](scripts/build_dataset.py) (constante `EXCLUDED_FONTS`). Résultat : que tu aies 22 ou 24 polices sur ton disque, le pipeline tourne toujours sur les **22 polices versionnées** et produit le même split → reproductibilité garantie.

Si tu veux les ajouter localement à titre personnel, télécharge-les sur le site de l'auteur d'origine et place-les dans `data/raw/`. Elles seront ignorées par le pipeline et par git.
