from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
SRC_DIR = PROJECT_ROOT / "src"
DATA_DIR = PROJECT_ROOT / "data"
LOGS_DIR = PROJECT_ROOT / "logs"
MODELS_DIR = PROJECT_ROOT / "models"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
PLOTS_DIR = PROJECT_ROOT / "plots"
RESULTS_DIR = PROJECT_ROOT / "results"
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
TESTS_DIR = PROJECT_ROOT / "tests"

for dir in [
    DATA_DIR,
    LOGS_DIR,
    MODELS_DIR,
    NOTEBOOKS_DIR,
    PLOTS_DIR,
    RESULTS_DIR,
    SCRIPTS_DIR,
    TESTS_DIR,
]:
    dir.mkdir(exist_ok=True)

ENV_FILE = PROJECT_ROOT / ".env"
APP_ENTRYPOINT = PROJECT_ROOT / "src" / "app.py"
MODEL_METRICS_FILE = RESULTS_DIR / "model_metrics.csv"

STREAMLIT_HOST = "localhost"
STREAMLIT_PORT = 8501

MODELS = {
    "resnet18_finetuned": {
        "name": "ResNet18 fine-tuned",
        "description": (
            "ResNet18 pre-entraine ImageNet, fine-tune sur les 16 polices in-D "
            "(gel conv1+bn1+layer1+layer2, fine-tune layer3+layer4+fc). "
            "Embedding 512-dim -> PCA 64 -> cosine similarity + softmax. "
            "Data augmentation au training, seuil OOD calibre via Youden's J."
        ),
        "path": MODELS_DIR / "font_similarity_resnet18.joblib",
    },
    "resnet18_baseline": {
        "name": "ResNet18 baseline (no fine-tune)",
        "description": (
            "ResNet18 pre-entraine ImageNet utilise tel quel pour extraction de "
            "features. Meme pipeline d'inference que le fine-tuned (PCA 64 + cosine "
            "sim + Youden) mais aucun entrainement sur les polices. Sert de baseline "
            "pour mesurer l'apport du fine-tuning."
        ),
        "path": MODELS_DIR / "baseline_resnet18.joblib",
    },
}
