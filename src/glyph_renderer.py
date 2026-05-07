from __future__ import annotations

from pathlib import Path

import freetype
import numpy as np
from PIL import Image

OUTPUT_SIZE = 100
MARGIN = 2
RENDER_SIZE_PT = 200

CHARS_LOWER = [chr(c) for c in range(ord("a"), ord("z") + 1)]
CHARS_UPPER = [chr(c) for c in range(ord("A"), ord("Z") + 1)]
CHARS = CHARS_LOWER + CHARS_UPPER


def char_filename(char: str) -> str:
    """Nom de fichier safe pour Windows : 'a' -> 'lower_a.png', 'A' -> 'upper_A.png'."""
    if char.islower():
        return f"lower_{char}.png"
    return f"upper_{char}.png"


def render_glyph(font_path: Path, char: str) -> np.ndarray:
    """Rend un caractere en image 100x100 (uint8, fond noir, glyphe blanc).

    Strategie auto-fit : rendu FreeType haute resolution puis Lanczos vers
    la taille cible (OUTPUT_SIZE - 2*MARGIN), centre dans une image noire.
    """
    face = freetype.Face(str(font_path))
    face.set_char_size(RENDER_SIZE_PT * 64)
    face.load_char(char, freetype.FT_LOAD_RENDER)

    bitmap = face.glyph.bitmap
    if bitmap.rows == 0 or bitmap.width == 0:
        return np.zeros((OUTPUT_SIZE, OUTPUT_SIZE), dtype=np.uint8)

    glyph = np.array(bitmap.buffer, dtype=np.uint8).reshape(
        (bitmap.rows, bitmap.width)
    )

    target = OUTPUT_SIZE - 2 * MARGIN
    h, w = glyph.shape
    scale = min(target / h, target / w)
    new_h = max(1, int(round(h * scale)))
    new_w = max(1, int(round(w * scale)))

    resized = np.array(
        Image.fromarray(glyph).resize((new_w, new_h), Image.LANCZOS)
    )

    canvas = np.zeros((OUTPUT_SIZE, OUTPUT_SIZE), dtype=np.uint8)
    y_off = (OUTPUT_SIZE - new_h) // 2
    x_off = (OUTPUT_SIZE - new_w) // 2
    canvas[y_off : y_off + new_h, x_off : x_off + new_w] = resized

    return canvas