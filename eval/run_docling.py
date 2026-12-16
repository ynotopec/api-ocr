#!/usr/bin/env python3
"""docling (docling-project) sur le dataset « OCR-TO SEND » — même protocole
que LightOnOCR, GLM-OCR, Unlimited-OCR-2 et les modèles gateway.

docling n'est pas un VLM à prompt mais une bibliothèque de pipeline :
détection layout (RT-DETR) + structure de tableaux (TableFormer) + OCR
(EasyOCR fr+en). Adaptation du protocole :
1. Parsing — conversion des 16 items (13 images + 3 pages PDF) en markdown
   via `full_export()` (export_to_markdown traverse_pictures=True + items
   doc.texts filtrés par l'export : pieds de page, textes nicheurs dans les
   images), scoré tel quel : le normalize du scoreur ignore la syntaxe
   markdown (#, |, -) → seuls les mots comptent.
   → results/raw_docling_run{N}/
2. Probe cases : N/A — docling n'a pas de chemin prompt libre (pas de VLM) ;
   les états de cases à cocher ne sont pas rendus (transcription OCR seule).

PDF : conversion native via page_range (1-based inclusif) — chemin hybride
docling (couche texte native + OCR de repli), sa proposition de valeur sur
PDF numériques. Images : OCR pur (EasyOCR fr+en) + TableFormer pour tableaux.

Environnement : ~/work/docling-test/.venv (docling 2.159.1, torch 2.11.0+cu130,
GPU cuda). Pipeline déterministe (pas d'échantillonnage) → runs identiques.

Usage :  ~/work/docling-test/.venv/bin/python run_docling.py [--runs 3]
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import docling
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import EasyOcrOptions, PdfPipelineOptions
from docling.document_converter import (DocumentConverter, ImageFormatOption,
                                        PdfFormatOption)

MODEL = f"docling {docling.__version__} (RT-DETR layout + TableFormer + EasyOCR fr/en)"
EVAL = Path(__file__).resolve().parent
DATASET = EVAL / "dataset"
RESULTS = EVAL / "results"

IMAGE_ITEMS = [
    ("table", "table/tableau.png"),
    ("form", "form/W431000181-LDC-4.png"),
    ("form", "form/W442007385-LDC-1.png"),
    ("checked_box", "checked_box/1.png"),
    ("checked_box", "checked_box/2.png"),
    ("checked_box", "checked_box/3.png"),
    ("checked_box", "checked_box/4.png"),
    ("checked_box", "checked_box/5.png"),
    ("layout_analysis", "layout_analysis/requete/1.png"),
    ("layout_analysis", "layout_analysis/requete/2.png"),
    ("layout_analysis", "layout_analysis/requete/3.png"),
    ("layout_analysis", "layout_analysis/requete/4.png"),
    ("board", "board/PaperBoard.jpg"),
]
PDF_PATH = DATASET / "layout_analysis" / "250613_PGTA11-A87_Part1_organisation_sans_annuaire_v3.pdf"
PDF_SAMPLE_PAGES = [0, 12, 24]  # 0-based ; page_range docling est 1-based inclusif


def build_converter() -> DocumentConverter:
    po = PdfPipelineOptions(do_ocr=True, do_table_structure=True,
                            ocr_options=EasyOcrOptions(lang=["fr", "en"]))
    po.accelerator_options.device = "cuda"
    # Même pipeline OCR (EasyOCR fr+en) pour PDF et images : sans la clé IMAGE,
    # les images tombaient sur OcrAutoOptions → RapidOCR (mélange d'engins).
    return DocumentConverter(format_options={
        InputFormat.PDF: PdfFormatOption(pipeline_options=po),
        InputFormat.IMAGE: ImageFormatOption(pipeline_options=po),
    })


def full_export(doc) -> str:
    """Export markdown maximal et honnête pour le benchmark OCR :
    export_to_markdown(traverse_pictures=True) (tables + textes nicheurs dans
    les images) + ajout des items doc.texts que l'export a quand même filtrés
    (pieds de page, numéros de page…). Dédoublonnage par sous-chaîne normalisée.
    Le export par défaut sous-comptait : ex. page 24 du PDF → '<!-- image -->'
    seul alors que 6 items texte existaient dans le document."""
    md = doc.export_to_markdown(traverse_pictures=True)

    def norm(s: str) -> str:
        return re.sub(r"\s+", " ", s).strip().lower()

    md_norm = norm(md)
    extra = [it.text.strip() for it in doc.texts
             if it.text.strip() and norm(it.text) not in md_norm]
    if extra:
        md += "\n\n" + "\n".join(extra)
    return md


def save(out_path: Path, md: str, meta: dict) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(md, encoding="utf-8")
    (out_path.parent / (out_path.stem + ".meta.json")).write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=3)
    args = ap.parse_args()

    print(f"[load] docling converter (cuda, EasyOCR fr+en) ...", flush=True)
    t0 = time.perf_counter()
    conv = build_converter()
    print(f"[load] converter prêt en {time.perf_counter() - t0:.1f}s", flush=True)

    for run_idx in range(1, args.runs + 1):
        run_dir = RESULTS / f"raw_docling_run{run_idx}"
        print(f"\n[run {run_idx}/{args.runs}] début", flush=True)
        t_run = time.perf_counter()
        for cat, rel in IMAGE_ITEMS:
            stem = Path(rel).stem
            try:
                t1 = time.perf_counter()
                res = conv.convert(DATASET / rel)
                dt = time.perf_counter() - t1
                md = full_export(res.document)
                save(run_dir / cat / f"{stem}.md", md, {
                    "category": cat, "stem": stem, "source": rel,
                    "mode": "docling_pipeline_markdown", "run": run_idx,
                    "chars": len(md), "seconds": round(dt, 2), "model": MODEL})
                print(f"[run {run_idx}] {cat}/{stem}: {len(md)} car in {dt:.1f}s",
                      flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"[run {run_idx}] {cat}/{stem} ÉCHEC : {e}", flush=True)
        for p in PDF_SAMPLE_PAGES:
            stem = f"pdf_p{p + 1:02d}"
            try:
                t1 = time.perf_counter()
                res = conv.convert(PDF_PATH, page_range=(p + 1, p + 1))
                dt = time.perf_counter() - t1
                md = full_export(res.document)
                save(run_dir / "layout_analysis_pdf" / f"{stem}.md", md, {
                    "category": "layout_analysis_pdf", "stem": stem, "run": run_idx,
                    "mode": "docling_native_pdf_page_range", "chars": len(md),
                    "seconds": round(dt, 2), "model": MODEL})
                print(f"[run {run_idx}] layout_analysis_pdf/{stem}: {len(md)} car "
                      f"in {dt:.1f}s", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"[run {run_idx}] layout_analysis_pdf/{stem} ÉCHEC : {e}",
                      flush=True)
        print(f"[run {run_idx}] terminé en {time.perf_counter() - t_run:.0f}s", flush=True)

    print("\n[all] docling terminé", flush=True)


if __name__ == "__main__":
    main()