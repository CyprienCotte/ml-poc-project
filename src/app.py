"""Streamlit app for the Font Similarity POC.

3 onglets :
- Demo : upload d'un .ttf/.otf, decision Connu/Inconnu, top-3 polices, viz 2D.
- Methodologie : timeline des 5 phases du projet.
- Sous le capot : schema interactif du pipeline mathematique sur un glyphe.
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
from sklearn.metrics import auc, roc_curve

_SRC_DIR = Path(__file__).resolve().parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from config import MODEL_METRICS_FILE, MODELS, PROJECT_ROOT  # noqa: E402
from dataset import MANIFEST_PATH, GlyphDataset, build_eval_transform  # noqa: E402
from glyph_renderer import CHARS, char_filename, render_glyph  # noqa: E402
from gradcam import compute_grad_cam, make_gradcam_overlay  # noqa: E402
from report_generator import generate_pdf_report  # noqa: E402
from model import extract_embedding  # noqa: E402
from model_io import load_model  # noqa: E402


# ----------------------------- Theme / constants -----------------------------

PRIMARY = "#F97316"     # orange
SOFT_BLUE = "#E0F2FE"   # bleu clair (panels)
ACCENT_BLUE = "#0EA5E9" # bleu accent
TEXT_DARK = "#1F2937"
TEXT_MUTED = "#6B7280"
COLOR_KNOWN = "#16A34A"      # vert pour "Connu"
COLOR_UNKNOWN = "#DC2626"    # rouge pour "Inconnu"
COLOR_UPLOAD = "#7C3AED"     # violet pour les uploads sur la viz 2D

PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="sans serif", color=TEXT_DARK),
    margin=dict(l=10, r=10, t=30, b=10),
)


def inject_custom_css() -> None:
    st.markdown(
        f"""
        <style>
        /* ----- Smooth scrolling & transitions globales ----- */
        html {{ scroll-behavior: smooth; }}

        /* ----- Tab panels : fade-in a chaque switch ----- */
        [data-baseweb="tab-panel"] {{
            animation: fadeIn 0.45s ease-out;
        }}
        @keyframes fadeIn {{
            from {{ opacity: 0; transform: translateY(10px); }}
            to   {{ opacity: 1; transform: translateY(0); }}
        }}

        /* ----- Cards animees a l'apparition ----- */
        .step-card, .pipeline-step,
        .decision-known, .decision-unknown {{
            animation: fadeInUp 0.55s ease-out backwards;
        }}
        @keyframes fadeInUp {{
            from {{ opacity: 0; transform: translateY(24px); }}
            to   {{ opacity: 1; transform: translateY(0); }}
        }}

        /* ----- Cascade pour les step-cards de la methodologie ----- */
        .step-card:nth-of-type(1) {{ animation-delay: 0.0s; }}
        .step-card:nth-of-type(2) {{ animation-delay: 0.08s; }}
        .step-card:nth-of-type(3) {{ animation-delay: 0.16s; }}
        .step-card:nth-of-type(4) {{ animation-delay: 0.24s; }}
        .step-card:nth-of-type(5) {{ animation-delay: 0.32s; }}

        /* ----- Hover lift sur les cards ----- */
        .step-card, .pipeline-step {{
            transition: transform 0.3s cubic-bezier(.2,.8,.2,1),
                        box-shadow 0.3s cubic-bezier(.2,.8,.2,1);
        }}
        .step-card:hover {{
            transform: translateY(-4px);
            box-shadow: 0 12px 28px rgba(249,115,22,0.18);
        }}
        .pipeline-step:hover {{
            transform: translateY(-2px);
            box-shadow: 0 8px 22px rgba(249,115,22,0.15);
        }}

        /* ----- Containers Streamlit (border=True) : fade + hover ----- */
        [data-testid="stVerticalBlockBorderWrapper"] {{
            animation: fadeInUp 0.5s ease-out backwards;
            transition: transform 0.3s cubic-bezier(.2,.8,.2,1),
                        box-shadow 0.3s cubic-bezier(.2,.8,.2,1);
        }}
        [data-testid="stVerticalBlockBorderWrapper"]:hover {{
            transform: translateY(-2px);
        }}

        /* ----- Plotly charts : fade-in ----- */
        .stPlotlyChart {{ animation: fadeIn 0.7s ease-out; }}

        /* ----- Boutons : hover lift ----- */
        .stButton button, .stDownloadButton button {{
            transition: transform 0.2s ease-out, box-shadow 0.25s ease-out,
                        background-color 0.2s ease-out;
        }}
        .stButton button:hover, .stDownloadButton button:hover {{
            transform: translateY(-2px);
            box-shadow: 0 8px 20px rgba(249,115,22,0.35);
        }}
        .stButton button:active, .stDownloadButton button:active {{
            transform: translateY(0);
        }}

        /* ----- Spinner Streamlit : couleur orange ----- */
        [data-testid="stSpinner"] > div > div {{
            border-color: rgba(249,115,22,0.20) !important;
            border-top-color: {PRIMARY} !important;
        }}

        /* ----- Tabs : underline + transition lisse ----- */
        [data-baseweb="tab"] {{
            transition: color 0.25s ease-out;
        }}
        [data-baseweb="tab-highlight"] {{
            transition: left 0.35s cubic-bezier(.2,.8,.2,1),
                        width 0.35s cubic-bezier(.2,.8,.2,1) !important;
            background: {PRIMARY} !important;
            height: 3px !important;
            border-radius: 2px !important;
        }}

        /* ----- File uploader : hover lift ----- */
        [data-testid="stFileUploader"] section {{
            transition: border-color 0.25s ease-out, background 0.25s ease-out;
        }}
        [data-testid="stFileUploader"] section:hover {{
            border-color: {PRIMARY} !important;
            background: rgba(249,115,22,0.06) !important;
        }}

        /* Background anime orange dominant + pattern dots blancs */
        [data-testid="stMain"], section.main {{
            background:
                /* Pattern dots blancs */
                radial-gradient(circle, rgba(255,255,255,0.22) 1.3px, transparent 2px) 0 0 / 28px 28px,
                /* Spots lumineux mobiles */
                radial-gradient(ellipse at 20% 25%, rgba(255,255,255,0.30) 0%, transparent 50%),
                radial-gradient(ellipse at 80% 75%, rgba(255,237,213,0.35) 0%, transparent 55%),
                radial-gradient(ellipse at 50% 50%, rgba(255,255,255,0.22) 0%, transparent 60%),
                /* Fond orange degrade */
                linear-gradient(135deg, #F97316 0%, #FB923C 35%, #FDBA74 65%, #FB923C 100%);
            background-attachment: fixed;
            background-size: 28px 28px, 100% 100%, 100% 100%, 100% 100%, 100% 100%;
            animation: bgDrift 30s ease-in-out infinite alternate;
        }}
        @keyframes bgDrift {{
            0%   {{ background-position: 0 0, 0% 0%, 0% 0%, 0% 0%, 0% 0%; }}
            100% {{ background-position: 0 0, 12% -8%, -10% 12%, 6% 4%, 0% 0%; }}
        }}
        /* Containers + cards : fond blanc opaque pour rester lisibles sur le orange */
        [data-testid="stMain"] .stContainer,
        [data-testid="stMain"] [data-testid="stExpander"],
        [data-testid="stMain"] [data-testid="stFileUploader"],
        [data-testid="stMain"] [data-testid="stMetric"],
        [data-testid="stMain"] .stPlotlyChart {{
            background: rgba(255,255,255,0.95);
            border-radius: 12px;
            box-shadow: 0 4px 18px rgba(249,115,22,0.20);
        }}
        [data-testid="stMain"] .stPlotlyChart {{
            padding: 0.5rem;
        }}
        /* Tabs : fond translucide pour rester sur le orange */
        [data-testid="stTabs"] [data-baseweb="tab-list"] {{
            background: rgba(255,255,255,0.18);
            border-radius: 10px;
            padding: 0.25rem;
        }}
        .hero {{
            background: linear-gradient(135deg, {PRIMARY} 0%, #FB923C 100%);
            padding: 2rem 2.5rem;
            border-radius: 14px;
            color: white;
            box-shadow: 0 4px 12px rgba(0,0,0,0.08);
            margin-bottom: 1.5rem;
        }}
        .hero h1 {{
            color: white !important;
            margin: 0 0 0.5rem 0;
            font-size: 2.2rem;
            font-weight: 700;
        }}
        .hero p {{
            color: #FFEDD5;
            margin: 0;
            font-size: 1.05rem;
            line-height: 1.5;
        }}
        .hero-animated {{
            position: relative;
            background: linear-gradient(-45deg, #F97316, #FB923C, #FDBA74, #FF6B35);
            background-size: 400% 400%;
            animation: gradientShift 14s ease infinite;
            padding: 2.5rem 2.5rem;
            border-radius: 16px;
            color: white;
            box-shadow: 0 12px 32px rgba(249,115,22,0.25);
            margin: 0.5rem 0 1.75rem 0;
            overflow: hidden;
        }}
        .hero-animated h2 {{
            color: white !important;
            margin: 0 0 0.6rem 0;
            font-size: 2rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            position: relative;
            z-index: 2;
        }}
        .hero-animated p {{
            color: #FFEDD5;
            margin: 0;
            font-size: 1.1rem;
            line-height: 1.55;
            max-width: 680px;
            position: relative;
            z-index: 2;
        }}
        .hero-blob {{
            position: absolute;
            border-radius: 50%;
            filter: blur(45px);
            opacity: 0.55;
            z-index: 1;
            pointer-events: none;
        }}
        .hero-blob-1 {{
            width: 260px;
            height: 260px;
            background: rgba(255,255,255,0.5);
            top: -80px;
            right: -60px;
            animation: floatBlob 11s ease-in-out infinite;
        }}
        .hero-blob-2 {{
            width: 180px;
            height: 180px;
            background: rgba(224,242,254,0.6);
            bottom: -60px;
            left: 35%;
            animation: floatBlob 9s ease-in-out infinite reverse;
        }}
        .hero-blob-3 {{
            width: 140px;
            height: 140px;
            background: rgba(255,237,213,0.7);
            top: 35%;
            left: -40px;
            animation: floatBlob 13s ease-in-out infinite;
        }}
        .hero-network {{
            position: absolute;
            inset: 0;
            width: 100%;
            height: 100%;
            opacity: 0.55;
            z-index: 1;
            pointer-events: none;
        }}
        .hero-network .node {{
            fill: rgba(255,255,255,0.85);
            stroke: rgba(255,255,255,0.5);
            stroke-width: 1;
        }}
        .hero-network .edge {{
            stroke: rgba(255,255,255,0.35);
            stroke-width: 1;
            fill: none;
        }}
        .hero-network .pulse {{
            transform-origin: center;
            animation: pulseNode 3.5s ease-in-out infinite;
        }}
        .hero-network .pulse-2 {{
            animation: pulseNode 4.2s ease-in-out infinite;
            animation-delay: 0.8s;
        }}
        .hero-network .pulse-3 {{
            animation: pulseNode 3.8s ease-in-out infinite;
            animation-delay: 1.6s;
        }}
        @keyframes pulseNode {{
            0%, 100% {{ opacity: 0.4; r: 3; }}
            50%      {{ opacity: 1.0; r: 5; }}
        }}
        @keyframes gradientShift {{
            0%   {{ background-position: 0% 50%; }}
            50%  {{ background-position: 100% 50%; }}
            100% {{ background-position: 0% 50%; }}
        }}
        @keyframes floatBlob {{
            0%, 100% {{ transform: translate(0, 0) scale(1); }}
            33%      {{ transform: translate(40px, -30px) scale(1.1); }}
            66%      {{ transform: translate(-25px, 25px) scale(0.95); }}
        }}
        .decision-known {{
            background: #ECFDF5;
            border: 2px solid {COLOR_KNOWN};
            color: {COLOR_KNOWN};
            padding: 1rem 1.5rem;
            border-radius: 10px;
            font-size: 1.4rem;
            font-weight: 700;
            text-align: center;
        }}
        .decision-unknown {{
            background: #FEF2F2;
            border: 2px solid {COLOR_UNKNOWN};
            color: {COLOR_UNKNOWN};
            padding: 1rem 1.5rem;
            border-radius: 10px;
            font-size: 1.4rem;
            font-weight: 700;
            text-align: center;
        }}
        .step-card {{
            background: {SOFT_BLUE};
            border-left: 4px solid {PRIMARY};
            padding: 1.25rem 1.5rem;
            border-radius: 8px;
            margin-bottom: 1rem;
        }}
        .step-card h3 {{
            margin: 0 0 0.5rem 0;
            color: {TEXT_DARK};
        }}
        .step-card p {{
            margin: 0;
            color: {TEXT_MUTED};
        }}
        .pipeline-step {{
            background: white;
            border: 1px solid {SOFT_BLUE};
            border-radius: 10px;
            padding: 1rem 1.25rem;
            margin: 0.5rem 0;
            box-shadow: 0 1px 3px rgba(0,0,0,0.03);
        }}
        .pipeline-step h4 {{
            margin: 0 0 0.25rem 0;
            color: {PRIMARY};
            font-size: 1.05rem;
        }}
        .pipeline-step .desc {{
            color: {TEXT_MUTED};
            font-size: 0.9rem;
            margin-bottom: 0.5rem;
        }}
        .arrow {{
            text-align: center;
            color: {PRIMARY};
            font-size: 1.5rem;
            margin: 0.25rem 0;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


# ----------------------------- Cache helpers -----------------------------


@st.cache_resource(show_spinner="Chargement du modele...")
def load_classifier(model_key: str):
    return load_model(MODELS[model_key]["path"])


@st.cache_data(show_spinner="Calcul des embeddings pour la viz 3D...")
def compute_visualization_data(model_key: str) -> dict:
    classifier = load_classifier(model_key)
    dataset = GlyphDataset(partition="all", augment=False)
    embeddings = classifier.extract_embeddings(dataset)

    pca_viz = PCA(n_components=3, random_state=42)
    coords_3d = pca_viz.fit_transform(embeddings)

    df = dataset.df.copy().reset_index(drop=True)
    df["x"] = coords_3d[:, 0]
    df["y"] = coords_3d[:, 1]
    df["z"] = coords_3d[:, 2]

    centroids = (
        df.groupby(["font_slug", "partition"])
        .agg(x=("x", "mean"), y=("y", "mean"), z=("z", "mean"))
        .reset_index()
    )

    explained = pca_viz.explained_variance_ratio_

    return {
        "points": df,
        "centroids": centroids,
        "pca_viz": pca_viz,
        "explained_variance": explained,
    }


# ----------------------------- Helpers : rendering glyphs from upload -----------------------------


def render_uploaded_font(ttf_bytes: bytes) -> tuple[list[np.ndarray], list[str]]:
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
    transform = build_eval_transform()
    tensors = []
    for arr in images:
        pil = Image.fromarray(arr, mode="L")
        tensors.append(transform(pil))
    return torch.stack(tensors, dim=0)


# ----------------------------- Hero / Sidebar -----------------------------


def render_hero() -> None:
    st.markdown(
        """
        <div class="hero">
            <h1>Font Similarity POC</h1>
            <p>Identifie une police inconnue et trouve les polices de notre base qui lui ressemblent le plus.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_demo_hero() -> None:
    st.markdown(
        """
        <div class="hero-animated">
            <div class="hero-blob hero-blob-1"></div>
            <div class="hero-blob hero-blob-2"></div>
            <div class="hero-blob hero-blob-3"></div>
            <svg class="hero-network" viewBox="0 0 800 240" preserveAspectRatio="xMidYMid slice">
                <g class="edges">
                    <line class="edge" x1="60" y1="50" x2="180" y2="120"/>
                    <line class="edge" x1="60" y1="50" x2="200" y2="40"/>
                    <line class="edge" x1="180" y1="120" x2="320" y2="80"/>
                    <line class="edge" x1="180" y1="120" x2="300" y2="180"/>
                    <line class="edge" x1="200" y1="40" x2="320" y2="80"/>
                    <line class="edge" x1="320" y1="80" x2="460" y2="50"/>
                    <line class="edge" x1="320" y1="80" x2="460" y2="150"/>
                    <line class="edge" x1="300" y1="180" x2="460" y2="150"/>
                    <line class="edge" x1="300" y1="180" x2="420" y2="220"/>
                    <line class="edge" x1="460" y1="50" x2="600" y2="100"/>
                    <line class="edge" x1="460" y1="150" x2="600" y2="100"/>
                    <line class="edge" x1="460" y1="150" x2="620" y2="200"/>
                    <line class="edge" x1="420" y1="220" x2="620" y2="200"/>
                    <line class="edge" x1="600" y1="100" x2="740" y2="60"/>
                    <line class="edge" x1="600" y1="100" x2="740" y2="160"/>
                    <line class="edge" x1="620" y1="200" x2="740" y2="160"/>
                </g>
                <g class="nodes">
                    <circle class="node pulse"   cx="60"  cy="50"  r="4"/>
                    <circle class="node"         cx="180" cy="120" r="4"/>
                    <circle class="node pulse-2" cx="200" cy="40"  r="4"/>
                    <circle class="node pulse-3" cx="320" cy="80"  r="4"/>
                    <circle class="node"         cx="300" cy="180" r="4"/>
                    <circle class="node pulse"   cx="460" cy="50"  r="4"/>
                    <circle class="node pulse-2" cx="460" cy="150" r="4"/>
                    <circle class="node"         cx="420" cy="220" r="4"/>
                    <circle class="node pulse-3" cx="600" cy="100" r="4"/>
                    <circle class="node"         cx="620" cy="200" r="4"/>
                    <circle class="node pulse"   cx="740" cy="60"  r="4"/>
                    <circle class="node pulse-2" cx="740" cy="160" r="4"/>
                </g>
            </svg>
            <h2>Quelle est cette police ?</h2>
            <p>Charge un fichier <strong>.ttf</strong> ou <strong>.otf</strong>, et l'app te dit en un clin d'oeil si elle est connue de la base et quelles polices lui ressemblent le plus.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar() -> tuple[str, float]:
    st.sidebar.header("Parametres")
    model_keys = list(MODELS.keys())
    model_key = st.sidebar.selectbox(
        "Modele",
        model_keys,
        format_func=lambda k: MODELS[k]["name"],
        help="ResNet18 fine-tune vs baseline ImageNet sans fine-tuning.",
    )

    classifier = load_classifier(model_key)
    default_threshold = float(classifier.threshold)

    threshold = st.sidebar.slider(
        "Seuil OOD (similarite max)",
        min_value=0.0,
        max_value=1.0,
        value=default_threshold,
        step=0.01,
        help=f"Seuil calibre par Youden's J : {default_threshold:.3f}.",
    )

    if abs(threshold - default_threshold) > 1e-6:
        st.sidebar.caption(f"Defaut Youden : {default_threshold:.3f}")

    with st.sidebar.expander("Details du modele"):
        st.write(MODELS[model_key]["description"])
        st.write(f"Polices in-D : **{len(classifier.reference_labels)}**")
        if classifier.pca is not None:
            st.write(
                f"PCA : **{classifier.pca.n_components_} dim** "
                f"({classifier.pca.explained_variance_ratio_.sum():.1%} variance)"
            )

    return model_key, threshold


# ----------------------------- Tab 1 : Demo -----------------------------


def render_metrics_overview() -> None:
    st.subheader("Evaluation comparative des modeles")
    if not MODEL_METRICS_FILE.exists():
        st.info("Lance `python scripts/main.py` pour generer les metriques.")
        return

    df = pd.read_csv(MODEL_METRICS_FILE)
    cols = st.columns(len(df))
    for col, (_, row) in zip(cols, df.iterrows()):
        with col:
            with st.container(border=True):
                st.markdown(f"**{row['model_name']}**")
                m1, m2 = st.columns(2)
                m1.metric("Top-1 in-D", f"{row['top1_accuracy_inD']:.1%}")
                m2.metric("AUROC OOD", f"{row['auroc_ood']:.3f}")
                m3, m4 = st.columns(2)
                m3.metric("Top-3 in-D", f"{row['top3_accuracy_inD']:.1%}")
                m4.metric("Unknown recall", f"{row['unknown_recall']:.1%}")


def render_confidence_gauge(
    mean_max_sim: float, threshold: float, is_known: bool, top_label: str
) -> None:
    """Gauge Plotly 0-100% : zone rouge sous le seuil, zone verte au-dessus, marqueur orange sur le seuil."""
    value_pct = float(mean_max_sim) * 100
    threshold_pct = float(threshold) * 100
    bar_color = COLOR_KNOWN if is_known else COLOR_UNKNOWN

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=value_pct,
            number={"suffix": " %", "font": {"size": 36, "color": TEXT_DARK}},
            gauge={
                "axis": {
                    "range": [0, 100],
                    "tickwidth": 1,
                    "tickcolor": TEXT_DARK,
                    "tickfont": {"color": TEXT_DARK, "size": 11},
                },
                "bar": {"color": bar_color, "thickness": 0.28},
                "bgcolor": "rgba(255,255,255,0.5)",
                "borderwidth": 2,
                "bordercolor": "#E5E7EB",
                "steps": [
                    {"range": [0, threshold_pct], "color": "#FEE2E2"},
                    {"range": [threshold_pct, 100], "color": "#D1FAE5"},
                ],
                "threshold": {
                    "line": {"color": PRIMARY, "width": 4},
                    "thickness": 0.85,
                    "value": threshold_pct,
                },
            },
            domain={"x": [0, 1], "y": [0, 1]},
        )
    )
    fig.update_layout(
        height=230,
        margin=dict(l=20, r=20, t=30, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        font={"family": "sans serif", "color": TEXT_DARK},
    )
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

    status_color = COLOR_KNOWN if is_known else COLOR_UNKNOWN
    status_text = "Police connue" if is_known else "Police inconnue"
    detail = (
        f"Ressemble le plus a <strong>{top_label}</strong>"
        if is_known
        else "Aucune police de la base ne ressemble suffisamment"
    )
    st.markdown(
        f"<div style='text-align:center;padding:0.85rem 1rem;background:rgba(255,255,255,0.97);"
        f"border-radius:10px;border-left:4px solid {status_color};"
        f"box-shadow:0 4px 14px rgba(0,0,0,0.08);margin:-0.5rem 0 1rem 0'>"
        f"<div style='font-size:1.3rem;font-weight:700;color:{status_color}'>{status_text}</div>"
        f"<div style='font-size:0.95rem;color:{TEXT_MUTED};margin-top:0.25rem'>{detail}</div>"
        f"</div>",
        unsafe_allow_html=True,
    )


def render_demo(model_key: str, threshold: float) -> None:
    st.subheader("Analyse d'une police uploadee")

    uploaded = st.file_uploader(
        "Depose un fichier .ttf ou .otf",
        type=["ttf", "otf"],
        help="L'app rend les 52 glyphes (a-z + A-Z) et calcule leur ressemblance aux polices de la base.",
    )

    if uploaded is None:
        st.info("Aucun fichier charge. Tu peux tester avec n'importe quelle police de `data/raw/`.")
        return

    classifier = load_classifier(model_key)

    with st.spinner("Rendu des 52 glyphes + inference..."):
        images, chars_ok = render_uploaded_font(uploaded.getvalue())
        if not images:
            st.error("Aucun glyphe n'a pu etre rendu.")
            return
        batch = images_to_batch_tensor(images)
        raw = classifier.predict(batch)

    softmax = raw["softmax_distribution"]
    max_sim = raw["max_similarity"]

    mean_softmax = softmax.mean(axis=0)
    mean_max_sim = float(max_sim.mean())
    is_known_global = mean_max_sim >= threshold
    top3_idx = np.argsort(-mean_softmax)[:3]
    labels = classifier.reference_labels

    per_glyph_known = (max_sim >= threshold).astype(int)
    n_known = int(per_glyph_known.sum())

    left, right = st.columns([1, 1.2])

    with left:
        top_label = labels[int(top3_idx[0])] if is_known_global else "n/a"
        render_confidence_gauge(mean_max_sim, threshold, is_known_global, top_label)
        with st.container(border=True):
            c1, c2 = st.columns(2)
            c1.metric(
                "Similarite moyenne",
                f"{mean_max_sim:.3f}",
                delta=f"{mean_max_sim - threshold:+.3f} vs seuil",
            )
            c2.metric("Glyphes 'Connu'", f"{n_known}/{len(images)}")

    with right:
        st.markdown("**Top-3 polices les plus proches**")
        top_df = pd.DataFrame(
            {
                "Police": [labels[i] for i in top3_idx],
                "Score": [float(mean_softmax[i]) for i in top3_idx],
            }
        )
        fig_top = px.bar(
            top_df,
            x="Score",
            y="Police",
            orientation="h",
            text=top_df["Score"].map(lambda v: f"{v:.1%}"),
            color_discrete_sequence=[PRIMARY],
        )
        fig_top.update_traces(textposition="outside")
        fig_top.update_layout(
            yaxis=dict(autorange="reversed"),
            height=260,
            **PLOTLY_LAYOUT,
        )
        st.plotly_chart(fig_top, width="stretch")

    # Comparaison cote a cote : police uploadee vs top-3
    top_labels_ordered = [labels[int(i)] for i in top3_idx]
    render_glyph_comparison(images, chars_ok, top_labels_ordered, uploaded.name)

    # Grad-CAM : visualisation de ce que le modele regarde
    gradcam_overlays = render_gradcam_section(classifier, batch, images, chars_ok)

    # Bouton de telechargement du rapport PDF
    render_pdf_download_button(
        uploaded_font_name=uploaded.name,
        model_name=MODELS[model_key]["name"],
        is_known=is_known_global,
        mean_max_sim=mean_max_sim,
        threshold=threshold,
        top_labels_ordered=top_labels_ordered,
        top_scores=[float(mean_softmax[int(i)]) for i in top3_idx],
        images=images,
        chars_ok=chars_ok,
        gradcam_overlays=gradcam_overlays,
    )

    with st.expander("Voir tous les glyphes rendus de la police uploadee"):
        n_cols = 8
        rows = [chars_ok[i : i + n_cols] for i in range(0, len(chars_ok), n_cols)]
        for row_chars in rows:
            cols = st.columns(n_cols)
            for col, c in zip(cols, row_chars):
                col.image(Image.fromarray(images[chars_ok.index(c)]), caption=c, width=60)

    st.session_state["uploaded_embeddings"] = classifier.extract_embeddings(batch)
    st.session_state["uploaded_font_name"] = uploaded.name


def render_glyph_comparison(
    uploaded_images: list[np.ndarray],
    chars_ok: list[str],
    top_labels: list[str],
    uploaded_font_name: str,
) -> None:
    """Tableau de comparaison : police uploadee vs top-3 polices, sur 6 caracteres iconiques."""
    iconic_chars = ["a", "e", "g", "A", "M", "R"]
    chars_to_show = [c for c in iconic_chars if c in chars_ok]
    if not chars_to_show or not top_labels:
        return

    st.markdown("#### Comparaison cote a cote avec le top-3")
    st.caption(
        f"Glyphes de **{uploaded_font_name}** compares aux memes caracteres dans les 3 polices "
        "les plus ressemblantes. C'est ici qu'on voit visuellement si le modele a vu juste."
    )

    col_widths = [0.4] + [1] * (1 + len(top_labels))

    # Ligne d'en-tete : noms de polices
    header_cols = st.columns(col_widths)
    header_cols[0].markdown(" ")
    header_cols[1].markdown(
        f"<div style='text-align:center;font-weight:700;color:{PRIMARY};"
        f"background:rgba(255,255,255,0.95);border-radius:8px;padding:0.5rem 0.25rem;"
        f"box-shadow:0 2px 8px rgba(249,115,22,0.2)'>"
        f"Votre police</div>",
        unsafe_allow_html=True,
    )
    for i, label in enumerate(top_labels):
        rank_color = [PRIMARY, "#FB923C", "#FDBA74"][i] if i < 3 else TEXT_MUTED
        header_cols[i + 2].markdown(
            f"<div style='text-align:center;font-weight:600;color:{TEXT_DARK};"
            f"background:rgba(255,255,255,0.95);border-radius:8px;padding:0.5rem 0.25rem;"
            f"border-left:3px solid {rank_color};box-shadow:0 2px 8px rgba(0,0,0,0.05)'>"
            f"#{i+1} {label}</div>",
            unsafe_allow_html=True,
        )

    # Une ligne par caractere
    for char in chars_to_show:
        cols = st.columns(col_widths)
        cols[0].markdown(
            f"<div style='text-align:center;font-size:1.8rem;font-weight:800;"
            f"color:#FFFFFF;text-shadow:0 2px 4px rgba(0,0,0,0.25);padding-top:1.2rem'>"
            f"{char}</div>",
            unsafe_allow_html=True,
        )

        idx = chars_ok.index(char)
        cols[1].image(Image.fromarray(uploaded_images[idx]), width="stretch")

        for i, font_slug in enumerate(top_labels):
            filename = char_filename(char)
            ref_path = PROJECT_ROOT / "data" / "processed" / font_slug / filename
            if ref_path.exists():
                cols[i + 2].image(Image.open(ref_path), width="stretch")
            else:
                cols[i + 2].markdown(
                    "<div style='text-align:center;color:#999;padding-top:1.5rem'>—</div>",
                    unsafe_allow_html=True,
                )


def render_gradcam_section(
    classifier,
    batch_tensor: torch.Tensor,
    images: list[np.ndarray],
    chars_ok: list[str],
) -> list[dict]:
    """Affiche les heatmaps Grad-CAM et retourne les overlays calcules (pour PDF).

    Returns: liste de dicts {"char": str, "overlay": PIL.Image, "target_font": str}.
    """
    fc_out_features = getattr(classifier.resnet.fc, "out_features", None)
    n_ref = len(classifier.reference_labels)
    is_finetuned = fc_out_features == n_ref

    st.markdown("#### Ce que le modele regarde (Grad-CAM)")

    if not is_finetuned:
        st.info(
            "Grad-CAM n'est calcule que pour le modele fine-tune (sa derniere couche est "
            "adaptee aux polices de la base). Le baseline ResNet18 ImageNet a 1000 classes "
            "sans rapport avec les polices, donc le resultat ne serait pas interpretable."
        )
        return []

    st.caption(
        "Pour chaque glyphe, la heatmap **jet** montre les regions sur lesquelles le ResNet18 "
        "fine-tune se base pour reconnaitre la police. Rouge = forte importance, bleu = peu importante."
    )

    iconic_chars = ["a", "e", "g", "A", "M", "R"]
    available = [c for c in iconic_chars if c in chars_ok]
    if not available:
        st.warning("Aucun caractere iconique disponible pour Grad-CAM.")
        return []

    overlays_for_pdf: list[dict] = []
    cols = st.columns(len(available))
    for col, char in zip(cols, available):
        idx = chars_ok.index(char)
        sample_tensor = batch_tensor[idx : idx + 1]
        heatmap, target = compute_grad_cam(classifier.resnet, sample_tensor)
        original_pil = Image.fromarray(images[idx], mode="L")
        overlay = make_gradcam_overlay(original_pil, heatmap, alpha=0.45)

        target_font = (
            classifier.reference_labels[target]
            if 0 <= target < len(classifier.reference_labels)
            else "?"
        )
        col.image(overlay, width="stretch")
        col.markdown(
            f"<div style='text-align:center;font-size:0.8rem;color:{TEXT_DARK};"
            f"background:rgba(255,255,255,0.95);border-radius:6px;padding:0.3rem;"
            f"margin-top:0.25rem'>"
            f"<strong>{char}</strong> -> <span style='color:{PRIMARY}'>{target_font}</span>"
            f"</div>",
            unsafe_allow_html=True,
        )
        overlays_for_pdf.append({"char": char, "overlay": overlay, "target_font": target_font})

    return overlays_for_pdf


def _build_side_by_side_for_pdf(
    images: list[np.ndarray],
    chars_ok: list[str],
    top_labels_ordered: list[str],
) -> list[dict]:
    """Construit la liste side-by-side (3 caracteres iconiques) pour le PDF."""
    iconic = ["a", "A", "g"]
    result = []
    for char in iconic:
        if char not in chars_ok:
            continue
        uploaded_pil = Image.fromarray(images[chars_ok.index(char)], mode="L")
        refs = []
        for slug in top_labels_ordered:
            ref_path = PROJECT_ROOT / "data" / "processed" / slug / char_filename(char)
            refs.append(Image.open(ref_path) if ref_path.exists() else None)
        result.append({"char": char, "uploaded": uploaded_pil, "refs": refs})
    return result


def render_pdf_download_button(
    uploaded_font_name: str,
    model_name: str,
    is_known: bool,
    mean_max_sim: float,
    threshold: float,
    top_labels_ordered: list[str],
    top_scores: list[float],
    images: list[np.ndarray],
    chars_ok: list[str],
    gradcam_overlays: list[dict],
) -> None:
    """Genere le PDF a la volee et expose un bouton de telechargement."""
    st.markdown("#### Rapport d'analyse")
    st.caption(
        "Telecharge un rapport PDF complet : decision, top-3 polices, comparaison "
        "cote a cote, et visualisations Grad-CAM."
    )

    side_by_side = _build_side_by_side_for_pdf(images, chars_ok, top_labels_ordered)
    try:
        pdf_bytes = generate_pdf_report(
            uploaded_font_name=uploaded_font_name,
            model_name=model_name,
            is_known=is_known,
            mean_max_sim=float(mean_max_sim),
            threshold=float(threshold),
            top_labels=top_labels_ordered,
            top_scores=[float(s) for s in top_scores],
            side_by_side=side_by_side,
            gradcam_overlays=gradcam_overlays,
        )
    except Exception as exc:
        st.error(f"Echec generation du PDF : {exc}")
        return

    safe_name = Path(uploaded_font_name).stem
    st.download_button(
        label="Telecharger le rapport PDF",
        data=pdf_bytes,
        file_name=f"rapport_{safe_name}.pdf",
        mime="application/pdf",
        type="primary",
    )


def render_pca_viz(model_key: str) -> None:
    st.subheader("Espace 3D des polices (PCA)")
    viz = compute_visualization_data(model_key)
    points = viz["points"]
    explained = viz["explained_variance"]

    fig = px.scatter_3d(
        points,
        x="x",
        y="y",
        z="z",
        color="partition",
        hover_data=["char", "font_slug", "font_file"],
        color_discrete_map={"in_d": PRIMARY, "ood": ACCENT_BLUE},
        opacity=0.6,
    )
    fig.update_traces(marker=dict(size=3.5))

    centroids = viz["centroids"]
    for partition, sym, color in [("in_d", "diamond", PRIMARY), ("ood", "diamond-open", ACCENT_BLUE)]:
        sub = centroids[centroids["partition"] == partition]
        fig.add_trace(
            go.Scatter3d(
                x=sub["x"],
                y=sub["y"],
                z=sub["z"],
                mode="markers+text",
                marker=dict(symbol=sym, size=6, color=color,
                            line=dict(color="white", width=1.5)),
                text=sub["font_slug"],
                textposition="top center",
                textfont=dict(size=11, color=TEXT_DARK),
                name=f"Centroides {partition}",
                hovertemplate="<b>%{text}</b><extra></extra>",
            )
        )

    if "uploaded_embeddings" in st.session_state:
        emb = st.session_state["uploaded_embeddings"]
        coords = viz["pca_viz"].transform(emb)
        font_name = st.session_state.get("uploaded_font_name", "uploaded")
        fig.add_trace(
            go.Scatter3d(
                x=coords[:, 0],
                y=coords[:, 1],
                z=coords[:, 2],
                mode="markers",
                marker=dict(
                    symbol="cross",
                    size=6,
                    color=COLOR_UPLOAD,
                    line=dict(color="white", width=1.5),
                ),
                name=f"Upload : {font_name}",
            )
        )

    fig.update_layout(
        height=640,
        legend=dict(orientation="h", y=-0.05),
        scene=dict(
            xaxis=dict(
                title=f"PC1 ({explained[0]:.1%})",
                backgroundcolor="rgba(255,255,255,0.85)",
                gridcolor="#E5E7EB",
                zerolinecolor="#D1D5DB",
            ),
            yaxis=dict(
                title=f"PC2 ({explained[1]:.1%})",
                backgroundcolor="rgba(255,255,255,0.85)",
                gridcolor="#E5E7EB",
                zerolinecolor="#D1D5DB",
            ),
            zaxis=dict(
                title=f"PC3 ({explained[2]:.1%})",
                backgroundcolor="rgba(255,255,255,0.85)",
                gridcolor="#E5E7EB",
                zerolinecolor="#D1D5DB",
            ),
            camera=dict(eye=dict(x=1.6, y=1.6, z=1.0)),
            aspectmode="cube",
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="sans serif", color=TEXT_DARK),
        margin=dict(l=10, r=10, t=10, b=10),
    )
    st.plotly_chart(fig, width="stretch")
    st.caption(
        f"Variance totale capturee : **{explained.sum():.1%}**. "
        "**Orange** = polices in-D (connues), **bleu** = polices OOD. "
        "Les losanges indiquent la position moyenne de chaque police. "
        "Une police uploadee apparait en **violet**. "
        "Clique-glisse pour faire tourner le nuage, scroll pour zoomer."
    )


def render_tab_demo(model_key: str, threshold: float) -> None:
    render_demo_hero()
    render_demo(model_key, threshold)


@st.cache_data(show_spinner="Calcul de la courbe ROC...")
def compute_roc_data(model_key: str) -> dict:
    """Calcule la courbe ROC pour la detection in-D vs OOD (classe positive = in-D).

    Score = max_similarity, plus eleve = in-D plus probable.
    """
    classifier = load_classifier(model_key)
    dataset = GlyphDataset(partition="all", augment=False)
    raw = classifier.predict(dataset)
    max_sim = np.asarray(raw["max_similarity"])

    # Labels alignes avec l'ordre du Dataset
    df = dataset.df.reset_index(drop=True)
    is_known = (df["partition"] == "in_d").to_numpy().astype(np.int32)

    fpr, tpr, thresholds = roc_curve(is_known, max_sim)
    return {
        "fpr": fpr,
        "tpr": tpr,
        "thresholds": thresholds,
        "auroc": auc(fpr, tpr),
        "max_sim": max_sim,
    }


def render_roc_curve(model_key: str, threshold: float) -> None:
    """Courbe ROC interactive avec un marqueur qui suit le seuil OOD courant."""
    data = compute_roc_data(model_key)
    fpr = data["fpr"]
    tpr = data["tpr"]
    thresholds = data["thresholds"]
    auroc = data["auroc"]

    # Trouver le point de la courbe le plus proche du seuil courant
    idx = int(np.argmin(np.abs(thresholds - threshold)))
    cur_fpr = float(fpr[idx])
    cur_tpr = float(tpr[idx])
    cur_thr = float(thresholds[idx])

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[0, 1], y=[0, 1],
            mode="lines",
            line=dict(color="#9CA3AF", width=1.5, dash="dash"),
            name="Random (AUC=0.5)",
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=fpr, y=tpr,
            mode="lines",
            line=dict(color=PRIMARY, width=3),
            name=f"ROC (AUC={auroc:.3f})",
            hovertemplate="FPR=%{x:.3f}<br>TPR=%{y:.3f}<extra></extra>",
            fill="tozeroy",
            fillcolor="rgba(249,115,22,0.10)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[cur_fpr], y=[cur_tpr],
            mode="markers",
            marker=dict(
                size=18,
                color=ACCENT_BLUE,
                symbol="circle",
                line=dict(color="white", width=3),
            ),
            name=f"Seuil = {cur_thr:.3f}",
            hovertemplate=(
                f"<b>Seuil actuel</b><br>Seuil={cur_thr:.3f}<br>"
                f"TPR={cur_tpr:.3f}<br>FPR={cur_fpr:.3f}<extra></extra>"
            ),
        )
    )

    fig.update_layout(
        height=460,
        xaxis=dict(
            title="False Positive Rate (FPR)",
            range=[-0.02, 1.02],
            gridcolor="#E5E7EB",
            zeroline=False,
        ),
        yaxis=dict(
            title="True Positive Rate (TPR)",
            range=[-0.02, 1.02],
            gridcolor="#E5E7EB",
            zeroline=False,
        ),
        legend=dict(orientation="h", y=-0.15, x=0.5, xanchor="center"),
        **PLOTLY_LAYOUT,
    )
    st.plotly_chart(fig, width="stretch")

    # Indicateurs sous la courbe
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("AUROC", f"{auroc:.3f}")
    c2.metric("Seuil courant", f"{cur_thr:.3f}")
    c3.metric("TPR (in-D detectes)", f"{cur_tpr:.1%}")
    c4.metric("FPR (OOD mal classes)", f"{cur_fpr:.1%}")

    st.caption(
        "**Lecture** : a chaque valeur du seuil correspond un point sur la courbe. "
        "Deplace le slider **Seuil OOD** dans la sidebar : le point bleu suit en temps reel. "
        "Tu vois directement le trade-off entre detecter les polices connues (TPR) "
        "et eviter les faux positifs (FPR)."
    )


def render_tab_comparison(model_key: str, threshold: float) -> None:
    st.markdown(
        f"<h2 style='color:{TEXT_DARK};margin-top:0.5rem'>Comparaison des modeles</h2>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<p style='color:{TEXT_MUTED};margin-bottom:1.5rem'>"
        "Cette page rassemble les <strong>chiffres techniques</strong> derriere la POC : "
        "metriques d'evaluation des deux modeles, courbe ROC interactive et visualisation 3D "
        "des polices dans l'espace latent du modele selectionne."
        "</p>",
        unsafe_allow_html=True,
    )
    render_metrics_overview()
    st.divider()
    st.subheader("Courbe ROC interactive (modele selectionne)")
    render_roc_curve(model_key, threshold)
    st.divider()
    render_pca_viz(model_key)


# ----------------------------- Tab 2 : Methodologie -----------------------------


METHODOLOGY_STEPS = [
    {
        "num": "1",
        "title": "Cadrage du probleme",
        "summary": "Similarity learning + detection out-of-distribution sur des glyphes individuels.",
        "details": (
            "Au lieu de simplement classifier les polices, on a choisi un cadrage **similarity learning** "
            "(top-k polices ressemblantes) couple a une detection **out-of-distribution (OOD)** : "
            "le modele doit savoir dire 'Inconnu' si la police uploadee ne fait pas partie de la base. "
            "\n\n**Granularite** : chaque glyphe individuel (52 caracteres a-z + A-Z par police). "
            "**Split** : au niveau police, pas glyphe. 16 polices in-D, 6 OOD (seed=42)."
        ),
    },
    {
        "num": "2",
        "title": "Generation du dataset",
        "summary": "Rendu de 1144 images 50x50 a partir de 22 fichiers .ttf/.otf via freetype-py.",
        "details": (
            "**Pipeline** : pour chaque police × 52 caracteres, on rend une image 50x50 en niveaux de gris "
            "(fond noir, glyphe blanc) avec **freetype-py** pour un rendu vectoriel precis. "
            "\n\n**Auto-fit** : chaque glyphe est rendu en haute resolution (200pt) puis downsample "
            "en Lanczos pour remplir la fenetre 50x50 avec une marge de 2 pixels. "
            "Cela garantit que les caracteres etroits (`i`, `l`) et larges (`M`, `W`) occupent "
            "l'image de maniere comparable."
            "\n\n**Decisions** : 2 polices PERSONAL USE filtrees pour des raisons de licence."
        ),
    },
    {
        "num": "3",
        "title": "Modele ResNet18 fine-tune",
        "summary": "Transfer learning depuis ImageNet, gel des couches basses, fine-tune des couches profondes.",
        "details": (
            "**Architecture** : ResNet18 pre-entraine sur ImageNet. "
            "**Gel** : `conv1`, `bn1`, `layer1`, `layer2` (features bas-niveau universelles). "
            "**Fine-tune** : `layer3`, `layer4`, `fc` (adaptation aux glyphes). "
            "**Adaptation input** : upscale 50x50 -> 224x224 + duplication 1ch -> 3ch + normalisation ImageNet."
            "\n\n**Tache d'entrainement** : classification des 16 polices in-D avec CrossEntropyLoss. "
            "L'embedding utilise pour la similarity est extrait avant la `fc` (vecteur 512-dim)."
        ),
    },
    {
        "num": "4",
        "title": "Ameliorations cles",
        "summary": "Data augmentation, PCA 64-dim, calibration du seuil OOD par Youden's J.",
        "details": (
            "**Data augmentation** : translation ±5%, scale 95-105%, blur leger, jitter brightness. "
            "Pas de rotation/flip (un `b` rotated devient un `p`, un `b` flip devient un `d`)."
            "\n\n**PCA** : reduction 512 -> 64 dim, capture ~92% de la variance, debruite l'embedding."
            "\n\n**Seuil OOD** : calibre via **Youden's J** (max TPR - FPR) sur l'ensemble du dataset. "
            "Resultat : seuil 0.81 pour le fine-tune, 0.66 pour le baseline."
            "\n\n**Baseline** : ResNet18 ImageNet brut (sans fine-tune) pour mesurer l'apport reel "
            "du fine-tuning. Difference : +52 points en top1_inD."
        ),
    },
    {
        "num": "5",
        "title": "Application Streamlit",
        "summary": "Interface interactive : upload, slider seuil, top-3, visualisation 2D PCA.",
        "details": (
            "Sur cette page : "
            "**(1)** charge un fichier .ttf/.otf, rend les 52 glyphes a la volee, fait l'inference. "
            "**(2)** Le slider seuil OOD permet de jouer en live avec le trade-off "
            "`Connu` vs `Inconnu`. "
            "**(3)** La visualisation PCA 2D montre la separation des polices dans l'espace latent, "
            "avec la police uploadee projetee en violet."
        ),
    },
]


# ----------------------------- Tab : Galerie polices -----------------------------


@st.cache_data
def _load_gallery_fonts() -> pd.DataFrame:
    """Une ligne par police (font_slug, partition, font_file)."""
    manifest_df = pd.read_csv(MANIFEST_PATH)
    fonts = (
        manifest_df.groupby(["font_slug", "partition", "font_file"])
        .size()
        .reset_index(name="n_glyphs")
    )
    return fonts.sort_values(["partition", "font_slug"], ascending=[False, True]).reset_index(drop=True)


def _render_font_card(font_row: pd.Series) -> None:
    """Card preview d'une police : badge partition + nom + 3 lettres (A, a, g)."""
    slug = font_row["font_slug"]
    partition = font_row["partition"]
    badge_color = PRIMARY if partition == "in_d" else ACCENT_BLUE
    badge_text = "in-D" if partition == "in_d" else "OOD"

    with st.container(border=True):
        st.markdown(
            f"<div style='display:flex;align-items:center;gap:0.5rem;margin-bottom:0.6rem'>"
            f"<span style='background:{badge_color};color:white;padding:0.18rem 0.55rem;"
            f"border-radius:6px;font-size:0.72rem;font-weight:700;letter-spacing:0.02em'>"
            f"{badge_text}</span>"
            f"<span style='font-weight:600;font-size:0.85rem;color:{TEXT_DARK};"
            f"white-space:nowrap;overflow:hidden;text-overflow:ellipsis'>{slug}</span>"
            f"</div>",
            unsafe_allow_html=True,
        )
        preview_chars = ["A", "a", "g"]
        cols = st.columns(3)
        for col, char in zip(cols, preview_chars):
            path = PROJECT_ROOT / "data" / "processed" / slug / char_filename(char)
            if path.exists():
                col.image(Image.open(path), width="stretch")


def _render_font_grid(fonts_df: pd.DataFrame, cols_per_row: int = 4) -> None:
    fonts = fonts_df.to_dict("records")
    for i in range(0, len(fonts), cols_per_row):
        row_cols = st.columns(cols_per_row)
        for col, font in zip(row_cols, fonts[i : i + cols_per_row]):
            with col:
                _render_font_card(pd.Series(font))


def _render_font_detail(font_slug: str) -> None:
    """Affiche les 52 glyphes d'une police, en grille 13 colonnes (a-z puis A-Z)."""
    n_cols = 13
    for label, chars in [("Minuscules", CHARS[:26]), ("Majuscules", CHARS[26:])]:
        st.markdown(
            f"<div style='font-weight:600;color:{TEXT_DARK};margin:1rem 0 0.5rem 0;"
            f"background:rgba(255,255,255,0.95);padding:0.4rem 0.75rem;border-radius:6px;"
            f"display:inline-block'>{label}</div>",
            unsafe_allow_html=True,
        )
        for row_start in range(0, len(chars), n_cols):
            row_chars = chars[row_start : row_start + n_cols]
            cols = st.columns(n_cols)
            for col, char in zip(cols, row_chars):
                path = PROJECT_ROOT / "data" / "processed" / font_slug / char_filename(char)
                if path.exists():
                    col.image(Image.open(path), caption=char, width="stretch")


def render_tab_gallery() -> None:
    st.markdown(
        f"<h2 style='color:{TEXT_DARK};margin-top:0.5rem'>Notre base de polices de reference</h2>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<p style='color:{TEXT_MUTED};margin-bottom:1.5rem'>"
        "<strong>22 polices au total</strong> : 16 servent a entrainer le modele (in-D) "
        "et 6 sont reservees comme test 'Inconnu' (OOD). "
        "Survole une police pour voir trois caracteres caracteristiques, ou explore-en une en detail "
        "ci-dessous pour voir ses 52 glyphes."
        "</p>",
        unsafe_allow_html=True,
    )

    fonts_df = _load_gallery_fonts()
    in_d_fonts = fonts_df[fonts_df["partition"] == "in_d"]
    ood_fonts = fonts_df[fonts_df["partition"] == "ood"]

    st.markdown(
        f"<h3 style='color:{TEXT_DARK};margin-top:0.5rem'>"
        f"Polices in-distribution ({len(in_d_fonts)})</h3>"
        f"<p style='color:{TEXT_MUTED};font-size:0.9rem;margin-bottom:1rem'>"
        "Connues du modele : il a appris a les reconnaitre et les ranger dans son espace d'embedding."
        "</p>",
        unsafe_allow_html=True,
    )
    _render_font_grid(in_d_fonts)

    st.markdown(
        f"<h3 style='color:{TEXT_DARK};margin-top:2rem'>"
        f"Polices out-of-distribution ({len(ood_fonts)})</h3>"
        f"<p style='color:{TEXT_MUTED};font-size:0.9rem;margin-bottom:1rem'>"
        "Inconnues du modele : reservees pour tester sa capacite a dire 'Je ne sais pas'."
        "</p>",
        unsafe_allow_html=True,
    )
    _render_font_grid(ood_fonts)

    st.divider()
    st.markdown(
        f"<h3 style='color:{TEXT_DARK};margin-top:0.5rem'>Explorer une police en detail</h3>",
        unsafe_allow_html=True,
    )
    all_fonts = fonts_df["font_slug"].tolist()
    selected = st.selectbox(
        "Choisis une police pour voir tous ses 52 glyphes",
        all_fonts,
        index=0,
    )
    if selected:
        _render_font_detail(selected)


def render_tab_methodology() -> None:
    st.markdown(
        f"<h2 style='color:{TEXT_DARK};margin-top:0.5rem'>Methodologie du projet</h2>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<p style='color:{TEXT_MUTED};margin-bottom:2rem'>"
        "5 phases successives, du cadrage au livrable POC interactif. "
        "Chaque etape a fait l'objet de choix techniques motives, depliables ci-dessous."
        "</p>",
        unsafe_allow_html=True,
    )

    for step in METHODOLOGY_STEPS:
        col_num, col_content = st.columns([1, 12])
        with col_num:
            st.markdown(
                f"<div style='background:{PRIMARY};color:white;width:48px;height:48px;"
                f"border-radius:50%;display:flex;align-items:center;justify-content:center;"
                f"font-size:1.4rem;font-weight:700;'>{step['num']}</div>",
                unsafe_allow_html=True,
            )
        with col_content:
            st.markdown(
                f"<div class='step-card'>"
                f"<h3>{step['title']}</h3>"
                f"<p>{step['summary']}</p>"
                f"</div>",
                unsafe_allow_html=True,
            )
            with st.expander("Voir les details techniques"):
                st.markdown(step["details"])


# ----------------------------- Tab 3 : Sous le capot (schema mathematique) -----------------------------


def pipeline_step_by_step(classifier, pil_image: Image.Image) -> dict:
    """Reproduit le pipeline d'inference en exposant les sorties intermediaires."""
    transform = build_eval_transform()
    x = transform(pil_image).unsqueeze(0)

    with torch.no_grad():
        emb_512 = extract_embedding(classifier.resnet, x).cpu().numpy()[0]

    if classifier.pca is not None:
        emb_pca = classifier.pca.transform(emb_512[None, :])[0]
    else:
        emb_pca = emb_512

    norm = np.linalg.norm(emb_pca)
    emb_norm = emb_pca / (norm if norm > 0 else 1.0)

    sim = emb_norm @ classifier.reference_embeddings.T

    logits = classifier.temperature * sim
    logits = logits - logits.max()
    softmax = np.exp(logits) / np.exp(logits).sum()

    return {
        "input_image": pil_image,
        "emb_512": emb_512,
        "emb_pca": emb_pca,
        "emb_norm": emb_norm,
        "similarities": sim,
        "softmax": softmax,
    }


def render_tab_math() -> None:
    st.markdown(
        f"<h2 style='color:{TEXT_DARK};margin-top:0.5rem'>Sous le capot : le pipeline mathematique</h2>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<p style='color:{TEXT_MUTED};margin-bottom:1.5rem'>"
        "Decomposition du calcul fait par le modele sur **un glyphe d'exemple**. "
        "Selectionne une police et un caractere a gauche pour explorer le pipeline."
        "</p>",
        unsafe_allow_html=True,
    )

    # Selection du glyphe
    dataset = GlyphDataset(partition="all", augment=False)
    available_fonts = sorted(dataset.df["font_slug"].unique())
    classifier = load_classifier(list(MODELS.keys())[0])
    labels = classifier.reference_labels

    col_sel1, col_sel2, _ = st.columns([1, 1, 2])
    with col_sel1:
        sel_font = st.selectbox("Police", available_fonts,
                                index=available_fonts.index("roboto_regular") if "roboto_regular" in available_fonts else 0)
    with col_sel2:
        chars_for_font = sorted(dataset.df[dataset.df["font_slug"] == sel_font]["char"].unique())
        sel_char = st.selectbox("Caractere", chars_for_font, index=chars_for_font.index("a") if "a" in chars_for_font else 0)

    # Charger l'image
    row = dataset.df[(dataset.df["font_slug"] == sel_font) & (dataset.df["char"] == sel_char)].iloc[0]
    image_path = PROJECT_ROOT / row["image_path"]
    pil_image = Image.open(image_path).convert("L")

    # Pipeline
    result = pipeline_step_by_step(classifier, pil_image)

    # --- Etape 1 : image originale ---
    st.markdown(
        f"<div class='pipeline-step'>"
        f"<h4>1. Image d'entree (50x50, niveaux de gris)</h4>"
        f"<div class='desc'>Glyphe rendu par freetype-py. Fond noir, glyphe blanc. "
        f"Police : <strong>{sel_font}</strong>, caractere : <strong>{sel_char}</strong>.</div>"
        f"</div>",
        unsafe_allow_html=True,
    )
    col_img1, col_img2 = st.columns([1, 3])
    with col_img1:
        st.image(pil_image, width=200, caption="50x50 (entree)")
    with col_img2:
        st.markdown(
            "<div style='padding-top:1rem;color:#6B7280'>"
            "L'image est un tableau numpy <code>(50, 50)</code> de valeurs <code>uint8</code> entre 0 (noir) et 255 (blanc)."
            "</div>",
            unsafe_allow_html=True,
        )

    st.markdown("<div class='arrow'>↓</div>", unsafe_allow_html=True)

    # --- Etape 2 : preprocess ---
    st.markdown(
        f"<div class='pipeline-step'>"
        f"<h4>2. Preprocess pour ResNet18</h4>"
        f"<div class='desc'>Grayscale -> 3 canaux (duplication), Resize 50x50 -> 224x224 (bilineaire), "
        f"normalisation ImageNet (mean/std).</div>"
        f"</div>",
        unsafe_allow_html=True,
    )
    st.markdown("<div class='arrow'>↓</div>", unsafe_allow_html=True)

    # --- Etape 3 : embedding ResNet 512-dim ---
    st.markdown(
        f"<div class='pipeline-step'>"
        f"<h4>3. ResNet18 -> embedding 512-dim</h4>"
        f"<div class='desc'>Forward jusqu'a l'<code>avgpool</code> (avant la couche <code>fc</code>). "
        f"Sortie : vecteur dense de 512 nombres flottants.</div>"
        f"</div>",
        unsafe_allow_html=True,
    )
    fig_512 = go.Figure()
    fig_512.add_trace(go.Bar(y=result["emb_512"], marker_color=PRIMARY, opacity=0.8))
    fig_512.update_layout(
        height=180,
        title=f"Embedding 512-dim (min={result['emb_512'].min():.2f}, max={result['emb_512'].max():.2f})",
        xaxis_title="Dimension",
        yaxis_title="Activation",
        **PLOTLY_LAYOUT,
    )
    st.plotly_chart(fig_512, width="stretch")

    st.markdown("<div class='arrow'>↓</div>", unsafe_allow_html=True)

    # --- Etape 4 : PCA 64-dim ---
    pca_n = classifier.pca.n_components_ if classifier.pca is not None else len(result["emb_pca"])
    st.markdown(
        f"<div class='pipeline-step'>"
        f"<h4>4. Projection PCA -> {pca_n}-dim</h4>"
        f"<div class='desc'>Reduction de dimension lineaire pre-entrainee sur les embeddings in-D. "
        f"Capture la variance la plus informative et debruite le signal.</div>"
        f"</div>",
        unsafe_allow_html=True,
    )
    fig_pca = go.Figure()
    fig_pca.add_trace(go.Bar(y=result["emb_pca"], marker_color=ACCENT_BLUE, opacity=0.85))
    fig_pca.update_layout(
        height=200,
        title=f"Embedding {pca_n}-dim (avant L2-normalisation)",
        xaxis_title="Composante",
        yaxis_title="Valeur",
        **PLOTLY_LAYOUT,
    )
    st.plotly_chart(fig_pca, width="stretch")

    st.markdown("<div class='arrow'>↓</div>", unsafe_allow_html=True)

    # --- Etape 5 : L2 normalize ---
    st.markdown(
        f"<div class='pipeline-step'>"
        f"<h4>5. L2 normalisation</h4>"
        f"<div class='desc'>On divise le vecteur par sa norme L2 -> norme finale = 1.0. "
        f"Avec des vecteurs unitaires, le <strong>produit scalaire equivaut a la similarite cosinus</strong>.</div>"
        f"</div>",
        unsafe_allow_html=True,
    )
    st.latex(r"\hat{e} = \frac{e}{\|e\|_2}")
    st.markdown(
        f"<div style='color:{TEXT_MUTED};font-size:0.9rem'>"
        f"Norme avant : <strong>{np.linalg.norm(result['emb_pca']):.4f}</strong>, "
        f"norme apres : <strong>{np.linalg.norm(result['emb_norm']):.4f}</strong>"
        f"</div>",
        unsafe_allow_html=True,
    )

    st.markdown("<div class='arrow'>↓</div>", unsafe_allow_html=True)

    # --- Etape 6 : Cosine similarity ---
    st.markdown(
        f"<div class='pipeline-step'>"
        f"<h4>6. Cosine similarity vs les 16 polices in-D</h4>"
        f"<div class='desc'>Produit scalaire entre l'embedding du glyphe et chaque embedding de reference. "
        f"Resultat dans [-1, 1] : 1 = identique, 0 = orthogonal, -1 = oppose.</div>"
        f"</div>",
        unsafe_allow_html=True,
    )
    st.latex(r"\text{sim}_i = \hat{e} \cdot \hat{r}_i")
    sim_df = pd.DataFrame({"Police": labels, "Similarite": result["similarities"]})
    sim_df = sim_df.sort_values("Similarite", ascending=True)
    fig_sim = px.bar(
        sim_df,
        x="Similarite",
        y="Police",
        orientation="h",
        color="Similarite",
        color_continuous_scale=[[0, ACCENT_BLUE], [1, PRIMARY]],
    )
    fig_sim.update_layout(height=480, coloraxis_showscale=False, **PLOTLY_LAYOUT)
    st.plotly_chart(fig_sim, width="stretch")

    st.markdown("<div class='arrow'>↓</div>", unsafe_allow_html=True)

    # --- Etape 7 : Softmax ---
    st.markdown(
        f"<div class='pipeline-step'>"
        f"<h4>7. Softmax temperature -> distribution de probabilites</h4>"
        f"<div class='desc'>Conversion des similarites en distribution de probabilites (somme = 1). "
        f"La temperature controle la nettete : plus elle est elevee, plus la distribution est piquee.</div>"
        f"</div>",
        unsafe_allow_html=True,
    )
    st.latex(r"p_i = \frac{\exp(\tau \cdot \text{sim}_i)}{\sum_j \exp(\tau \cdot \text{sim}_j)}")
    soft_df = pd.DataFrame({"Police": labels, "Probabilite": result["softmax"]})
    soft_df = soft_df.sort_values("Probabilite", ascending=True)
    fig_soft = px.bar(
        soft_df,
        x="Probabilite",
        y="Police",
        orientation="h",
        color_discrete_sequence=[PRIMARY],
    )
    fig_soft.update_traces(text=soft_df["Probabilite"].map(lambda v: f"{v:.1%}"), textposition="outside")
    fig_soft.update_layout(height=480, **PLOTLY_LAYOUT)
    st.plotly_chart(fig_soft, width="stretch")

    st.markdown("<div class='arrow'>↓</div>", unsafe_allow_html=True)

    # --- Etape 8 : decision ---
    max_sim_value = float(result["similarities"].max())
    argmax_idx = int(result["similarities"].argmax())
    is_known = max_sim_value >= classifier.threshold
    decision_text = (
        f"<span style='color:{COLOR_KNOWN}'><strong>Connu</strong> -> {labels[argmax_idx]}</span>"
        if is_known else
        f"<span style='color:{COLOR_UNKNOWN}'><strong>Inconnu</strong></span>"
    )
    st.markdown(
        f"<div class='pipeline-step'>"
        f"<h4>8. Decision finale</h4>"
        f"<div class='desc'>Si <code>max(sim) ≥ seuil</code>, on retourne la police argmax. Sinon, 'Inconnu'.</div>"
        f"<div style='font-size:1.1rem;margin-top:0.5rem'>"
        f"max(sim) = <strong>{max_sim_value:.4f}</strong> vs seuil <strong>{classifier.threshold:.4f}</strong> &rarr; {decision_text}"
        f"</div>"
        f"</div>",
        unsafe_allow_html=True,
    )


# ----------------------------- Streamlit entry point -----------------------------


def build_app() -> None:
    st.set_page_config(
        page_title="Font Similarity POC",
        layout="wide",
    )
    inject_custom_css()
    render_hero()

    model_key, threshold = render_sidebar()

    tab_demo, tab_compare, tab_gallery, tab_methodo, tab_math = st.tabs(
        ["Demo", "Comparaison modeles", "Galerie", "Methodologie", "Sous le capot"]
    )

    with tab_demo:
        render_tab_demo(model_key, threshold)

    with tab_compare:
        render_tab_comparison(model_key, threshold)

    with tab_gallery:
        render_tab_gallery()

    with tab_methodo:
        render_tab_methodology()

    with tab_math:
        render_tab_math()


if __name__ == "__main__":
    build_app()
