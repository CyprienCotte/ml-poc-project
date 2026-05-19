"""Pipeline de reproductibilite : enchaine dataset + training + baseline.

Sert de test de reproductibilite : un clone propre du repo doit pouvoir relancer
toute la chaine via `python scripts/run_pipeline.py`. Ne lance pas Streamlit
(qui bloquerait) ; il faut le lancer manuellement apres :
    `python scripts/main.py`  ou  `python -m streamlit run src/app.py`

Usage :
    python scripts/run_pipeline.py            # skip les etapes deja faites
    python scripts/run_pipeline.py --force    # regenere tout from scratch
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

STEPS = [
    {
        "name": "1. Generation du dataset",
        "script": "build_dataset.py",
        "output": PROJECT_ROOT / "data" / "processed" / "manifest.csv",
        "description": "Rend 22 polices x 52 glyphes en images 50x50 (~1-2 min)",
    },
    {
        "name": "2. Training ResNet18 fine-tune",
        "script": "train.py",
        "output": PROJECT_ROOT / "models" / "font_similarity_resnet18.joblib",
        "description": "Fine-tuning sur 16 polices in-D + PCA + Youden (~15-25 min sur CPU)",
    },
    {
        "name": "3. Construction du baseline",
        "script": "build_baseline.py",
        "output": PROJECT_ROOT / "models" / "baseline_resnet18.joblib",
        "description": "ResNet18 ImageNet sans fine-tuning (~30s-1 min)",
    },
]


def run_step(step: dict, python_exe: str) -> tuple[bool, float]:
    """Lance une etape du pipeline. Retourne (succes, secondes_ecoulees)."""
    print()
    print("=" * 70)
    print(f"  {step['name']}")
    print(f"  {step['description']}")
    print("=" * 70)

    start = time.time()
    result = subprocess.run(
        [python_exe, "-u", str(SCRIPT_DIR / step["script"])],
        cwd=PROJECT_ROOT,
        check=False,
    )
    elapsed = time.time() - start

    success = result.returncode == 0
    status = "OK" if success else "FAIL"
    print()
    print(f"  [{status}] {step['name']} ({elapsed:.1f}s)")
    return success, elapsed


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pipeline reproductibilite : dataset + training + baseline.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force la regeneration meme si les outputs existent deja.",
    )
    args = parser.parse_args()

    print("\n" + "=" * 70)
    print("  Font Similarity POC - Pipeline complet")
    print("=" * 70)
    print(f"  Repo   : {PROJECT_ROOT}")
    print(f"  Python : {sys.executable}")
    print(
        f"  Mode   : {'FORCE (regenere tout)' if args.force else 'SKIP (saute les etapes faites)'}"
    )

    total_start = time.time()
    timings: list[tuple[str, float, bool]] = []
    skipped = 0
    failed: str | None = None

    for step in STEPS:
        if not args.force and step["output"].exists():
            print(
                f"\n[SKIP] {step['name']} (output existe deja : "
                f"{step['output'].relative_to(PROJECT_ROOT)})"
            )
            skipped += 1
            timings.append((step["name"], 0.0, True))
            continue

        success, elapsed = run_step(step, sys.executable)
        timings.append((step["name"], elapsed, success))
        if not success:
            failed = step["name"]
            break

    total_elapsed = time.time() - total_start

    # ----- Resume -----
    print("\n" + "=" * 70)
    print("  Resume du pipeline")
    print("=" * 70)
    for name, elapsed, ok in timings:
        status = "OK  " if ok else "FAIL"
        time_str = "skipped" if elapsed == 0.0 else f"{elapsed:.1f}s"
        print(f"  [{status}] {name:48s} {time_str}")
    print(f"\n  Total : {total_elapsed:.1f}s ({skipped} etape(s) skipee(s))")

    if failed:
        print(f"\n  Pipeline interrompu a : {failed}")
        sys.exit(1)

    # ----- Validation des outputs -----
    print("\n  Validation des fichiers de sortie :")
    all_valid = True
    for step in STEPS:
        exists = step["output"].exists()
        marker = "OK     " if exists else "MANQUE "
        print(f"    [{marker}] {step['output'].relative_to(PROJECT_ROOT)}")
        all_valid = all_valid and exists

    if not all_valid:
        print("\n  Certains outputs sont manquants. Verifie les logs ci-dessus.")
        sys.exit(1)

    print("\n" + "=" * 70)
    print("  Pipeline complet - SUCCES")
    print("=" * 70)
    print("\n  Etape suivante : lancer l'app Streamlit pour explorer la POC :")
    print(f"    {Path(sys.executable).name} -m streamlit run src/app.py")
    print()


if __name__ == "__main__":
    main()
