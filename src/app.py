"""Streamlit app for the Font Similarity POC.

Permet a l'utilisateur d'uploader un fichier .ttf ou .otf, puis :
- Rend les 52 glyphes a-z + A-Z en 50x50.
- Calcule l'embedding de chaque glyphe via le modele selectionne (fine-tuned ou baseline).
- Decide Connu / Inconnu avec un seuil ajustable (slider).
- Affiche le top-3 polices ressemblantes (softmax moyen).
- Visualise les polices in-D et OOD dans un espace 2D PCA, avec la nouvelle police en surimpression.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import torch
from PIL import Image
from sklearn.decomposition import PCA

# Garantit que src/ est dans sys.path quand on lance via streamlit run
_SRC_DIR = Path(__file__).resolve().parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from config import MODEL_METRICS_FILE, MODELS, PROJECT_ROOT  # noqa: E402
from dataset import GlyphDataset, OOD_LABEL, build_eval_transform  # noqa: E402
from glyph_renderer import CHARS, render_glyph  # noqa: E402
from model_io import load_model  # noqa: E402


# ----------------------------- Cache helpers -----------------------------


@st.cache_resource(show_spinner="Chargement du modele...")
def load_classifier(model_key: str):
    """Charge un FontSimilarityClassifier depuis disque (cache joblib)."""
    return load_model(MODELS[model_key]["path"])


@st.cache_data(show_spinner="Calcul des embeddings pour la viz 2D...")
def compute_visualization_data(model_key: str) -> dict:
    """Calcule les embeddings 2D pour tout le dataset (in-D + OOD) via PCA(2).

    Returns un dict :
    - points : DataFrame (N, [x, y, font, partition, char])
    - in_d_centroids : DataFrame (N_inD, [x, y, font])
    - pca2 : sklearn.decomposition.PCA(2) (re-utilisable pour projeter de nouveaux points)
    - ref_embeddings : ndarray (N_inD, 64) embeddings de reference du modele
    """
    classifier = load_classifier(model_key)
    dataset = GlyphDataset(partition="all", augment=False)
    embeddings = classifier.extract_embeddings(dataset)  # (1144, 64) L2-normalise

    pca2 = PCA(n_components=2, random_state=42)
    coords_2d = pca2.fit_transform(embeddings)

    df = dataset.df.copy().reset_index(drop=True)
    df["x"] = coords_2d[:, 0]
    df["y"] = coords_2d[:, 1]

    # Centroides 2D par police (pour scatter plus lisible)
    centroids = df.groupby(["font_slug", "partition"]).agg(x=("x", "mean"), y=("y", "mean")).reset_index()

    return {
        "points": df,
        "centroids": centroids,
        "pca2": pca2,
        "ref_embeddings_64d": classifier.reference_embeddings,
    }


# ----------------------------- Glyph rendering helpers -----------------------------


def render_uploaded_font(ttf_bytes: bytes) -> tuple[list[np.ndarray], list[str]]:
    """Rend les 52 glyphes a-z + A-Z a partir des bytes d'un .ttf/.otf.

    Returns (images, chars) ou images est une liste de ndarray 50x50 uint8.
    """
    with tempfile.NamedTemporaryFile(suffix=".ttf", delete=False) as tmp:
        tmp.write(ttf_bytes)
        tmp_path = Path(tmp.name)

    images, chars_ok = [], []
    try:
        for char in CHARS:
            try:
                img = render_glyph(tmp_path, char)
                images.append(img)
                chars_ok.append(char)
            except Exception:
                continue
    finally:
        tmp_path.unlink(missing_ok=True)

    return images, chars_ok


def images_to_batch_tensor(images: list[np.ndarray]) -> torch.Tensor:
    """Convertit une liste d'images 50x50 uint8 en tensor batch (N, 3, 224, 224) normalise."""
    transform = build_eval_transform()
    tensors = []
    for arr in images:
        pil = Image.fromarray(arr, mode="L")
        tensors.append(transform(pil))
    return torch.stack(tensors, dim=0)


# ----------------------------- UI sections -----------------------------


def section_metrics() -> None:
    st.subheader("Evaluation comparative des modeles")
    if MODEL_METRICS_FILE.exists():
        df = pd.read_csv(MODEL_METRICS_FILE)
        display_cols = [
            "model_name",
            "auroc_ood",
            "top1_accuracy_inD",
            "top3_accuracy_inD",
            "unknown_recall",
        ]
        existing = [c for c in display_cols if c in df.columns]
        st.dataframe(df[existing], width="stretch", hide_index=True)
        st.caption(
            "Metriques calculees par scripts/main.py. Le seuil OOD utilise dans ce CSV "
            "est celui calibre via Youden's J (figure dans le modele sauvegarde)."
        )
    else:
        st.info(
            "Aucune metrique disponible. Lance `python scripts/main.py` pour les calculer."
        )


def section_demo(model_key: str, threshold_override: float) -> None:
    st.subheader("Demo : analyse d'une police uploadee")
    uploaded = st.file_uploader(
        "Depose un fichier .ttf ou .otf",
        type=["ttf", "otf"],
        help="L'app va generer les 52 glyphes (a-z + A-Z) et les comparer aux polices de la base.",
    )

    if uploaded is None:
        st.info(
            "Aucun fichier charge. Tu peux tester avec une police de `data/raw/` "
            "ou en uploader une nouvelle."
        )
        return

    classifier = load_classifier(model_key)

    with st.spinner("Rendu des 52 glyphes + inference..."):
        images, chars_ok = render_uploaded_font(uploaded.getvalue())
        if not images:
            st.error("Aucun glyphe n'a pu etre rendu. Verifie que le fichier est une police valide.")
            return

        batch = images_to_batch_tensor(images)
        raw = classifier.predict(batch)

    softmax = raw["softmax_distribution"]  # (N, 16)
    max_sim = raw["max_similarity"]  # (N,)

    # Agrégation au niveau police : moyenne des distributions softmax
    mean_softmax = softmax.mean(axis=0)
    mean_max_sim = float(max_sim.mean())
    is_known_global = mean_max_sim >= threshold_override
    top3_idx = np.argsort(-mean_softmax)[:3]
    labels = classifier.reference_labels

    # Decision par glyphe selon le seuil override
    per_glyph_known = (max_sim >= threshold_override).astype(int)
    n_known = int(per_glyph_known.sum())

    # --- Affichage des indicateurs ---
    col1, col2, col3 = st.columns(3)
    col1.metric(
        "Decision globale",
        "Connu" if is_known_global else "Inconnu",
        help=f"Basee sur mean_max_sim ({mean_max_sim:.3f}) vs seuil ({threshold_override:.3f}).",
    )
    col2.metric(
        "Similarite moyenne",
        f"{mean_max_sim:.3f}",
        delta=f"{mean_max_sim - threshold_override:+.3f} vs seuil",
    )
    col3.metric(
        "Glyphes 'Connu'",
        f"{n_known}/{len(images)}",
        help="Nombre de glyphes individuellement classes 'Connu' avec le seuil courant.",
    )

    # --- Top-3 polices ressemblantes ---
    st.markdown("#### Top-3 polices les plus proches (softmax moyen)")
    top_df = pd.DataFrame(
        {
            "Police": [labels[i] for i in top3_idx],
            "Score softmax moyen": [float(mean_softmax[i]) for i in top3_idx],
        }
    )
    fig_top = px.bar(
        top_df,
        x="Score softmax moyen",
        y="Police",
        orientation="h",
        text=top_df["Score softmax moyen"].map(lambda v: f"{v:.1%}"),
    )
    fig_top.update_traces(textposition="outside")
    fig_top.update_layout(yaxis=dict(autorange="reversed"), height=260, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig_top, width="stretch")

    # --- Preview de quelques glyphes ---
    with st.expander("Apercu de quelques glyphes rendus"):
        preview_chars = ["a", "e", "g", "n", "A", "M", "R", "S"]
        preview = [(c, images[chars_ok.index(c)]) for c in preview_chars if c in chars_ok]
        cols = st.columns(len(preview))
        for col, (c, img) in zip(cols, preview):
            col.image(Image.fromarray(img), caption=c, width=80)

    # --- Embedding pour la viz 2D (retourne dans la section viz) ---
    st.session_state["uploaded_embeddings"] = classifier.extract_embeddings(batch)
    st.session_state["uploaded_font_name"] = uploaded.name


def section_pca_visualization(model_key: str) -> None:
    st.subheader("Espace 2D des polices (PCA des embeddings)")

    viz = compute_visualization_data(model_key)
    points = viz["points"]

    # Plot des points individuels colores par police, formes par partition
    fig = px.scatter(
        points,
        x="x",
        y="y",
        color="font_slug",
        symbol="partition",
        hover_data=["char", "font_file", "partition"],
        symbol_map={"in_d": "circle", "ood": "x"},
        opacity=0.7,
    )
    fig.update_traces(marker=dict(size=8))

    # Ajout des centroides en gros marqueurs
    centroids = viz["centroids"]
    for partition, marker in [("in_d", "diamond"), ("ood", "star")]:
        sub = centroids[centroids["partition"] == partition]
        fig.add_trace(
            go.Scatter(
                x=sub["x"],
                y=sub["y"],
                mode="markers+text",
                marker=dict(symbol=marker, size=18, color="white", line=dict(color="black", width=2)),
                text=sub["font_slug"],
                textposition="top center",
                name=f"Centroide {partition}",
                showlegend=True,
                hovertemplate="<b>%{text}</b><br>centroide<extra></extra>",
            )
        )

    # Si une police a ete uploadee, projeter ses embeddings dans le meme espace 2D
    if "uploaded_embeddings" in st.session_state:
        emb = st.session_state["uploaded_embeddings"]
        coords = viz["pca2"].transform(emb)
        font_name = st.session_state.get("uploaded_font_name", "uploaded")
        fig.add_trace(
            go.Scatter(
                x=coords[:, 0],
                y=coords[:, 1],
                mode="markers",
                marker=dict(symbol="cross", size=14, color="red", line=dict(color="black", width=1)),
                name=f"Upload : {font_name}",
            )
        )

    fig.update_layout(height=620, legend=dict(orientation="v", y=1.0))
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "Chaque point = 1 glyphe. Cercles = polices in-D (connues), croix = polices OOD. "
        "Les marqueurs blancs = centroides par police. Si tu uploades une police, ses 52 glyphes "
        "apparaissent en rouge."
    )


# ----------------------------- Streamlit entry point -----------------------------


def build_app() -> None:
    """Render the Streamlit application (entry point called by scripts/main.py)."""
    st.set_page_config(page_title="Font Similarity POC", layout="wide")
    st.title("Font Similarity POC")
    st.markdown(
        "**Outil de comparaison de polices de caracteres** base sur du Deep Learning. "
        "Charge un fichier `.ttf` / `.otf` pour decouvrir si la police est connue de la base "
        "(Roboto, Inter, IBM Plex...) ou si elle est inconnue, et voir ses 3 polices les plus "
        "ressemblantes."
    )

    # --- Sidebar ---
    st.sidebar.header("Parametres")
    model_keys = list(MODELS.keys())
    model_key = st.sidebar.selectbox(
        "Modele",
        model_keys,
        format_func=lambda k: MODELS[k]["name"],
        help="ResNet18 fine-tune sur les polices in-D vs baseline ImageNet sans fine-tuning.",
    )

    classifier = load_classifier(model_key)
    default_threshold = float(classifier.threshold)

    threshold = st.sidebar.slider(
        "Seuil OOD (similarite max)",
        min_value=0.0,
        max_value=1.0,
        value=default_threshold,
        step=0.01,
        help=(
            "En dessous du seuil, la police est classee 'Inconnu'. "
            f"Valeur calibree par Youden's J : {default_threshold:.3f}."
        ),
    )

    if abs(threshold - default_threshold) > 1e-6:
        st.sidebar.caption(f"Seuil par defaut (Youden) : {default_threshold:.3f}")

    with st.sidebar.expander("Details du modele selectionne"):
        st.write(MODELS[model_key]["description"])
        st.write(f"**Polices in-D** : {len(classifier.reference_labels)}")
        if classifier.pca is not None:
            st.write(
                f"**PCA** : {classifier.pca.n_components_} dim "
                f"({classifier.pca.explained_variance_ratio_.sum():.1%} variance)"
            )

    # --- Sections principales ---
    section_metrics()
    st.divider()
    section_demo(model_key, threshold)
    st.divider()
    section_pca_visualization(model_key)


if __name__ == "__main__":
    build_app()
