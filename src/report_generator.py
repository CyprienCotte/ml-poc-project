"""Generation du rapport PDF d'analyse d'une police uploadee.

Contenu :
- Header oranger avec titre + metadonnees (date, fichier, modele).
- Decision globale (Connu / Inconnu) + similarite moyenne + seuil.
- Top-3 polices ressemblantes avec scores softmax.
- Comparaison cote a cote (3 caracteres x 4 polices : uploadee + top-3).
- Grad-CAM : 4 glyphes avec heatmap d'attention superposee.

Utilise reportlab (cross-platform, pas de dependance systeme).
"""

from __future__ import annotations

from datetime import datetime
from io import BytesIO

from PIL import Image
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image as RLImage,
)
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ORANGE = colors.HexColor("#F97316")
ORANGE_LIGHT = colors.HexColor("#FED7AA")
TEXT_DARK = colors.HexColor("#1F2937")
TEXT_MUTED = colors.HexColor("#6B7280")
GREEN = colors.HexColor("#16A34A")
RED = colors.HexColor("#DC2626")
SOFT_BLUE = colors.HexColor("#E0F2FE")


def _pil_to_flowable(pil_image: Image.Image, width_cm: float) -> RLImage:
    """Convertit une PIL.Image en RLImage flowable avec largeur fixee."""
    buf = BytesIO()
    pil_image.convert("RGB").save(buf, format="PNG")
    buf.seek(0)
    w, h = pil_image.size
    aspect = h / w
    target_w = width_cm * cm
    return RLImage(buf, width=target_w, height=target_w * aspect)


def _make_header_table(title: str, subtitle: str) -> Table:
    """Bandeau oranger sur toute la largeur."""
    data = [[Paragraph(
        f"<font color='white' size='22'><b>{title}</b></font><br/>"
        f"<font color='#FED7AA' size='11'>{subtitle}</font>",
        ParagraphStyle("hero", alignment=TA_LEFT),
    )]]
    tbl = Table(data, colWidths=[17 * cm])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), ORANGE),
                ("LEFTPADDING", (0, 0), (-1, -1), 20),
                ("RIGHTPADDING", (0, 0), (-1, -1), 20),
                ("TOPPADDING", (0, 0), (-1, -1), 18),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 18),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]
        )
    )
    return tbl


def generate_pdf_report(
    uploaded_font_name: str,
    model_name: str,
    is_known: bool,
    mean_max_sim: float,
    threshold: float,
    top_labels: list[str],
    top_scores: list[float],
    side_by_side: list[dict],
    gradcam_overlays: list[dict],
) -> bytes:
    """Genere le PDF en memoire et retourne les bytes.

    Args:
        uploaded_font_name: nom du fichier upload (ex: "Roboto-Regular.ttf").
        model_name: nom lisible du modele (ex: "ResNet18 fine-tuned").
        is_known: True si la police est classee "Connu", False sinon.
        mean_max_sim: similarite moyenne (0-1).
        threshold: seuil OOD courant (0-1).
        top_labels: 3 noms de polices top-3.
        top_scores: 3 scores softmax associes.
        side_by_side: liste de dicts {"char": "a", "uploaded": PIL.Image,
            "refs": [PIL, PIL, PIL]}.
        gradcam_overlays: liste de dicts {"char": "a", "overlay": PIL.Image,
            "target_font": "roboto"}.
    """
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=2 * cm,
        rightMargin=2 * cm,
        topMargin=1.5 * cm,
        bottomMargin=2 * cm,
        title=f"Rapport - {uploaded_font_name}",
        author="Font Similarity POC",
    )

    styles = getSampleStyleSheet()
    h2 = ParagraphStyle(
        "h2", parent=styles["Heading2"], textColor=TEXT_DARK,
        fontSize=14, spaceBefore=14, spaceAfter=8,
    )
    body = ParagraphStyle(
        "body", parent=styles["BodyText"], textColor=TEXT_DARK,
        fontSize=10, leading=14,
    )
    muted = ParagraphStyle(
        "muted", parent=body, textColor=TEXT_MUTED, fontSize=9,
    )

    story = []
    now = datetime.now().strftime("%Y-%m-%d %H:%M")

    # ---- Header ----
    story.append(_make_header_table(
        "Rapport d'analyse de police",
        f"Font Similarity POC | Genere le {now}",
    ))
    story.append(Spacer(1, 0.7 * cm))

    # ---- Metadonnees ----
    meta = [
        ["Fichier analyse", uploaded_font_name],
        ["Modele utilise", model_name],
        ["Date de l'analyse", now],
    ]
    meta_tbl = Table(meta, colWidths=[5 * cm, 12 * cm])
    meta_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), SOFT_BLUE),
        ("TEXTCOLOR", (0, 0), (0, -1), TEXT_DARK),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTNAME", (1, 0), (1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E5E7EB")),
    ]))
    story.append(meta_tbl)
    story.append(Spacer(1, 0.5 * cm))

    # ---- Decision ----
    story.append(Paragraph("Decision globale", h2))
    decision_color = GREEN if is_known else RED
    decision_text = "Police connue" if is_known else "Police inconnue"
    detail = (
        f"Ressemble le plus a <b>{top_labels[0]}</b>"
        if is_known else
        "Aucune police de la base ne ressemble suffisamment a la police uploadee"
    )
    decision_tbl = Table([[
        Paragraph(
            f"<font color='{decision_color.hexval()}' size='16'><b>{decision_text}</b></font><br/>"
            f"<font color='#6B7280' size='10'>{detail}</font>",
            ParagraphStyle("decision", alignment=TA_LEFT),
        ),
        Paragraph(
            f"<font size='10' color='#6B7280'>Similarite moyenne</font><br/>"
            f"<font size='22' color='{decision_color.hexval()}'><b>{mean_max_sim*100:.1f}%</b></font><br/>"
            f"<font size='8' color='#6B7280'>vs seuil {threshold*100:.1f}%</font>",
            ParagraphStyle("sim", alignment=TA_CENTER),
        ),
    ]], colWidths=[11 * cm, 6 * cm])
    decision_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FFFFFF")),
        ("BOX", (0, 0), (-1, -1), 1.5, decision_color),
        ("LEFTPADDING", (0, 0), (-1, -1), 14),
        ("RIGHTPADDING", (0, 0), (-1, -1), 14),
        ("TOPPADDING", (0, 0), (-1, -1), 12),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 12),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story.append(decision_tbl)
    story.append(Spacer(1, 0.5 * cm))

    # ---- Top-3 ----
    story.append(Paragraph("Top-3 polices les plus proches", h2))
    top_rows = [["Rang", "Police", "Score softmax"]]
    for i, (label, score) in enumerate(zip(top_labels, top_scores)):
        top_rows.append([f"#{i+1}", label, f"{score*100:.1f}%"])
    top_tbl = Table(top_rows, colWidths=[2 * cm, 9 * cm, 6 * cm])
    top_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), ORANGE),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("ALIGN", (0, 1), (0, -1), "CENTER"),
        ("ALIGN", (2, 1), (2, -1), "RIGHT"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, ORANGE_LIGHT]),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E5E7EB")),
    ]))
    story.append(top_tbl)
    story.append(Spacer(1, 0.5 * cm))

    # ---- Side-by-side ----
    if side_by_side:
        story.append(Paragraph("Comparaison cote a cote", h2))
        header = ["", "Votre police"] + [f"#{i+1} {l}" for i, l in enumerate(top_labels)]
        rows = [header]
        for entry in side_by_side:
            char = entry["char"]
            uploaded_img = _pil_to_flowable(entry["uploaded"], width_cm=2.2)
            refs = [_pil_to_flowable(r, width_cm=2.2) if r else "—" for r in entry["refs"]]
            rows.append([f"<b>{char}</b>"] + [uploaded_img] + refs)

        # Premiere colonne text-only (caracteres)
        rendered_rows = [rows[0]]
        for r in rows[1:]:
            char_para = Paragraph(
                f"<font size='16' color='#1F2937'><b>{r[0]}</b></font>",
                ParagraphStyle("char", alignment=TA_CENTER),
            )
            rendered_rows.append([char_para] + r[1:])

        sbs_tbl = Table(
            rendered_rows,
            colWidths=[1.5 * cm, 2.5 * cm, 2.5 * cm, 2.5 * cm, 2.5 * cm],
        )
        sbs_tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), ORANGE_LIGHT),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, 0), 9),
            ("TEXTCOLOR", (0, 0), (-1, 0), TEXT_DARK),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 4),
            ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E5E7EB")),
        ]))
        story.append(sbs_tbl)
        story.append(Spacer(1, 0.5 * cm))

    # ---- Grad-CAM ----
    if gradcam_overlays:
        story.append(Paragraph("Grad-CAM : ce que le modele regarde", h2))
        story.append(Paragraph(
            "Pour chaque glyphe ci-dessous, la heatmap (rouge = forte importance) "
            "indique les regions du caractere sur lesquelles le ResNet18 fine-tune "
            "se base pour identifier la police.",
            muted,
        ))
        story.append(Spacer(1, 0.2 * cm))

        # Grille 2x2 ou 1x4 selon le nombre
        n = len(gradcam_overlays)
        per_row = min(4, n)
        rows = []
        for i in range(0, n, per_row):
            batch = gradcam_overlays[i : i + per_row]
            row_imgs = [_pil_to_flowable(e["overlay"], width_cm=3.2) for e in batch]
            row_caps = [
                Paragraph(
                    f"<font size='9'><b>{e['char']}</b><br/>"
                    f"<font color='#F97316'>-> {e['target_font']}</font></font>",
                    ParagraphStyle("cap", alignment=TA_CENTER),
                )
                for e in batch
            ]
            rows.append(row_imgs)
            rows.append(row_caps)

        col_w = 17 / per_row
        gc_tbl = Table(rows, colWidths=[col_w * cm] * per_row)
        gc_tbl.setStyle(TableStyle([
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))
        story.append(gc_tbl)

    # ---- Footer ----
    story.append(Spacer(1, 1 * cm))
    story.append(Paragraph(
        "<font size='8' color='#9CA3AF'>"
        "Generated by Font Similarity POC | Albert School BA-MS 2526 | "
        "ResNet18 fine-tune + PCA-64 + cosine similarity</font>",
        ParagraphStyle("footer", alignment=TA_CENTER),
    ))

    doc.build(story)
    return buffer.getvalue()
