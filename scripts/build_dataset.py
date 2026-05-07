from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

import pandas as pd
from PIL import Image

# --- Setup chemins ---
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from glyph_renderer import CHARS, char_filename, render_glyph  # noqa: E402

RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MANIFEST_PATH = PROCESSED_DIR / "manifest.csv"
SPLIT_PATH = PROCESSED_DIR / "split.json"

OOD_RATIO = 0.25
RANDOM_SEED = 42

EXCLUDED_FONTS = {
    "Valentine Heart PERSONAL USE ONLY!.ttf",
    "Valentine Rose PERSONAL USE ONLY!.ttf",
}


def font_slug(font_path: Path) -> str:
    """'IBMPlexSerif-Regular.ttf' -> 'ibmplexserif_regular'."""
    stem = font_path.stem.lower()
    return re.sub(r"[^a-z0-9]+", "_", stem).strip("_")


def split_fonts(font_paths: list[Path]) -> dict[str, list[str]]:
    """Split deterministe in-D / OOD via seed."""
    rng = random.Random(RANDOM_SEED)
    fonts_sorted = sorted(font_paths, key=lambda p: p.name)
    shuffled = fonts_sorted.copy()
    rng.shuffle(shuffled)

    n_ood = max(1, round(len(shuffled) * OOD_RATIO))
    ood = sorted(p.name for p in shuffled[:n_ood])
    in_d = sorted(p.name for p in shuffled[n_ood:])
    return {"in_d": in_d, "ood": ood}


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    font_paths = sorted(
        p for p in (list(RAW_DIR.glob("*.ttf")) + list(RAW_DIR.glob("*.otf")))
        if p.name not in EXCLUDED_FONTS
    )
    if not font_paths:
        raise FileNotFoundError(f"Aucune police trouvee dans {RAW_DIR}")

    split = split_fonts(font_paths)
    SPLIT_PATH.write_text(
        json.dumps(split, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Split fige : {len(split['in_d'])} in-D, {len(split['ood'])} OOD")
    print(f"  OOD = {split['ood']}")

    ood_set = set(split["ood"])
    rows = []

    for font_path in font_paths:
        slug = font_slug(font_path)
        font_dir = PROCESSED_DIR / slug
        font_dir.mkdir(exist_ok=True)
        partition = "ood" if font_path.name in ood_set else "in_d"

        print(f"  -> {font_path.name} [{partition}]")
        for char in CHARS:
            try:
                img = render_glyph(font_path, char)
            except Exception as exc:
                print(f"    ! Echec rendu {char!r}: {exc}")
                continue

            filename = char_filename(char)
            out_path = font_dir / filename
            Image.fromarray(img).save(out_path)

            rows.append(
                {
                    "font_file": font_path.name,
                    "font_slug": slug,
                    "char": char,
                    "image_path": str(out_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                    "partition": partition,
                }
            )

    manifest = pd.DataFrame(rows)
    manifest.to_csv(MANIFEST_PATH, index=False)
    print(f"\nManifest : {len(manifest)} lignes -> {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
