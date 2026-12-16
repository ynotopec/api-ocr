#!/usr/bin/env python3
"""RapidOCR (RapidAI) sur le dataset « OCR-TO SEND » — même protocole que
LightOnOCR, GLM-OCR, Unlimited-OCR-2, docling et les modèles gateway.

RapidOCR = moteur OCR pur (modèles PP-OCRv6 multi ONNX, Apache-2.0) : pas de
layout, pas de structure de tableaux, pas de chemin prompt. Adaptation :
1. Parsing — OCR des 16 items (13 images en direct + 3 pages PDF RENDUES en
   PNG 200 dpi — RapidOCR n'a pas accès à une couche texte native), lignes
   texte jointes par \\n, scorées tel quel.
   → results/raw_rapidocr_run{N}/
2. Probe cases : N/A — pas de chemin prompt (OCR pur) ; les états de cases
   ne sont pas rendus (seuls les glyphes présents sur la page le sont).

Moteur par défaut (rapidocr 3.10.1) : PP-OCRv6 small multi (inclut le fr),
détection + classification + reconnaissance, ONNX Runtime CPU — décodage
glouton → déterministe (runs identiques attendus).

Environnement : ~/work/rapidocr-test/.venv (rapidocr 3.10.1, onnxruntime,
pypdfium2). Modèle bundled dans le wheel (pas de téléchargement à l'usage).

Usage :  ~/work/rapidocr-test/.venv/bin/python run_rapidocr.py [--runs 3]
"""
from __future__ import annotations

import argparse
import json
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium
from rapidocr import RapidOCR

MODEL = f"rapidocr {version('rapidocr')} (PP-OCRv6 multi small, ONNX Runtime CPU)"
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
PDF_SAMPLE_PAGES = [0, 12, 24]  # 0-based
RENDER_SCALE = 200 / 72  # 200 dpi


def save(out_path: Path, text: str, meta: dict) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text, encoding="utf-8")
    (out_path.parent / (out_path.stem + ".meta.json")).write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=3)
    args = ap.parse_args()

    print("[load] RapidOCR (PP-OCRv6 multi small, CPU) ...", flush=True)
    t0 = time.perf_counter()
    eng = RapidOCR()
    print(f"[load] engine prêt en {time.perf_counter() - t0:.1f}s", flush=True)

    pdf_doc = pdfium.PdfDocument(str(PDF_PATH))

    for run_idx in range(1, args.runs + 1):
        run_dir = RESULTS / f"raw_rapidocr_run{run_idx}"
        print(f"\n[run {run_idx}/{args.runs}] début", flush=True)
        t_run = time.perf_counter()
        for cat, rel in IMAGE_ITEMS:
            stem = Path(rel).stem
            try:
                t1 = time.perf_counter()
                res = eng(str(DATASET / rel))
                dt = time.perf_counter() - t1
                text = "\n".join(str(t) for t in res.txts if str(t).strip())
                save(run_dir / cat / f"{stem}.md", text, {
                    "category": cat, "stem": stem, "source": rel,
                    "mode": "rapidocr_onnxruntime_cpu", "run": run_idx,
                    "chars": len(text), "seconds": round(dt, 2), "model": MODEL})
                print(f"[run {run_idx}] {cat}/{stem}: {len(text)} car in {dt:.1f}s",
                      flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"[run {run_idx}] {cat}/{stem} ÉCHEC : {e}", flush=True)
        for p in PDF_SAMPLE_PAGES:
            stem = f"pdf_p{p + 1:02d}"
            try:
                t1 = time.perf_counter()
                page = pdf_doc[p]
                pil = page.render(scale=RENDER_SCALE).to_pil()
                res = eng(np.asarray(pil))
                dt = time.perf_counter() - t1
                text = "\n".join(str(t) for t in res.txts if str(t).strip())
                save(run_dir / "layout_analysis_pdf" / f"{stem}.md", text, {
                    "category": "layout_analysis_pdf", "stem": stem, "run": run_idx,
                    "mode": "rapidocr_rendered_pdf_200dpi", "chars": len(text),
                    "seconds": round(dt, 2), "model": MODEL})
                print(f"[run {run_idx}] layout_analysis_pdf/{stem}: {len(text)} car "
                      f"in {dt:.1f}s", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"[run {run_idx}] layout_analysis_pdf/{stem} ÉCHEC : {e}",
                      flush=True)
        print(f"[run {run_idx}] terminé en {time.perf_counter() - t_run:.0f}s", flush=True)

    print("\n[all] RapidOCR terminé", flush=True)


if __name__ == "__main__":
    main()