#!/usr/bin/env python3
"""Parité LightOnOCR-3-4B vs modèles gateway — deux manques comblés :

1. PROBE CASES CIBLÉES (adaptée) : la carte modèle LightOnOCR n'accepte que
   prompt vide (transcription) ou `grounding` ; le prompt libre du gateway est
   hors distribution. On teste donc le mode `grounding` sur les 5 images
   checked_box — le seul mode structuré disponible — et on le score avec
   checkbox_state() de score.py (même protocole que le probe gateway).

2. SÉRIE DE VARIANCE : 3 runs complets en mode transcription (mêmes réglages
   que le run canonique : sampling t=0.2 / top_p=0.9 / repetition_penalty=1.1,
   resize 2048, cuda:0) sur les 16 items du dataset (12 images + 3 pages PDF
   + board), pour mesurer la stabilité inter-runs de LightOnOCR.

Le modèle est chargé UNE seule fois. Sorties écrites incrémentalement
(chaque item sauvé dès sa génération) pour survivre à un timeout partiel.

Usage :  .venv/bin/python run_lightonocr_parity.py [--runs 3]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

MODEL_ID = "lightonai/LightOnOCR-3-4B"
EVAL = Path(__file__).resolve().parent
DATASET = EVAL / "dataset"
RESULTS = EVAL / "results"

# Items de la série de variance (16 : 12 images + board ; les 3 pages PDF sont ajoutées à part)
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
PDF_SAMPLE_PAGES = [0, 12, 24]


def load_image(path: Path) -> Image.Image:
    im = Image.open(path)
    if im.mode != "RGB":
        im = im.convert("RGB")
    im.thumbnail((2048, 2048))
    return im


def generate(model, processor, image: Image.Image, prompt: str, dev) -> tuple[str, int, float]:
    content = [{"type": "image", "image": image}]
    if prompt:
        content.append({"type": "text", "text": prompt})
    conversation = [{"role": "user", "content": content}]
    inputs = processor.apply_chat_template(
        conversation, add_generation_prompt=True, tokenize=True,
        return_dict=True, return_tensors="pt", enable_thinking=False,
    ).to(dev)
    t1 = time.perf_counter()
    with torch.inference_mode():
        output_ids = model.generate(
            **inputs, max_new_tokens=4096, do_sample=True,
            temperature=0.2, top_p=0.9, repetition_penalty=1.1,
        )
    dt = time.perf_counter() - t1
    text = processor.decode(output_ids[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    n_out = int(output_ids.shape[1] - inputs["input_ids"].shape[1])
    return text, n_out, dt


def save(out_path: Path, text: str, meta: dict) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text, encoding="utf-8")
    (out_path.with_suffix("").parent / (out_path.stem + ".meta.json")).write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=3, help="nb de runs transcription (variance)")
    args = ap.parse_args()

    print(f"[load] {MODEL_ID} ...", flush=True)
    t0 = time.perf_counter()
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, device_map="cuda:0")
    model.eval()
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    dev = next(model.parameters()).device
    print(f"[load] done in {time.perf_counter() - t0:.1f}s device={dev}", flush=True)

    # --- 1. Probe cases ciblées (mode grounding) — fait en premier (rapide, haute valeur) ---
    cb_dir = RESULTS / "raw_lo_cb_grounding"
    print("\n[probe] cases ciblées — mode grounding (5 images)", flush=True)
    for n in range(1, 6):
        img = load_image(DATASET / "checked_box" / f"{n}.png")
        try:
            text, ntok, dt = generate(model, processor, img, "grounding", dev)
            save(cb_dir / f"{n}.md", text, {
                "category": "checked_box", "stem": str(n), "mode": "grounding",
                "output_tokens": ntok, "gen_seconds": round(dt, 2), "model": MODEL_ID})
            print(f"[probe] image {n}: {ntok} tok in {dt:.1f}s", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[probe] image {n} ÉCHEC : {e}", flush=True)

    # --- 2. Série de variance : runs transcription complets ---
    # Pré-rend le PDF une fois (réutilisé entre runs)
    pdf_pages = {}
    try:
        import pypdfium2 as pdfium
        pdf = pdfium.PdfDocument(PDF_PATH)
        for p in PDF_SAMPLE_PAGES:
            im = pdf[p].render(scale=200 / 72).to_pil()
            if im.mode != "RGB":
                im = im.convert("RGB")
            im.thumbnail((2048, 2048))
            pdf_pages[p] = im
    except Exception as e:  # noqa: BLE001
        print(f"[warn] PDF non rendu : {e}", flush=True)

    for run_idx in range(1, args.runs + 1):
        run_dir = RESULTS / f"raw_lo_run{run_idx}"
        print(f"\n[run {run_idx}/{args.runs}] début", flush=True)
        t_run = time.perf_counter()
        # images
        for cat, rel in IMAGE_ITEMS:
            stem = Path(rel).stem
            img = load_image(DATASET / rel)
            try:
                text, ntok, dt = generate(model, processor, img, "", dev)
                save(run_dir / cat / f"{stem}.md", text, {
                    "category": cat, "stem": stem, "source": rel, "mode": "transcription",
                    "run": run_idx, "output_tokens": ntok, "gen_seconds": round(dt, 2),
                    "model": MODEL_ID,
                    "decoding": "sample t=0.2 top_p=0.9 repetition_penalty=1.1, thinking=False"})
                print(f"[run {run_idx}] {cat}/{stem}: {ntok} tok in {dt:.1f}s", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"[run {run_idx}] {cat}/{stem} ÉCHEC : {e}", flush=True)
        # pages PDF
        for p, img in pdf_pages.items():
            stem = f"pdf_p{p + 1:02d}"
            try:
                text, ntok, dt = generate(model, processor, img, "", dev)
                save(run_dir / "layout_analysis_pdf" / f"{stem}.md", text, {
                    "category": "layout_analysis_pdf", "stem": stem, "run": run_idx,
                    "mode": "transcription", "output_tokens": ntok, "gen_seconds": round(dt, 2),
                    "model": MODEL_ID})
                print(f"[run {run_idx}] layout_analysis_pdf/{stem}: {ntok} tok in {dt:.1f}s", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"[run {run_idx}] layout_analysis_pdf/{stem} ÉCHEC : {e}", flush=True)
        print(f"[run {run_idx}] terminé en {time.perf_counter() - t_run:.0f}s", flush=True)

    print("\n[all] parité LightOnOCR terminée", flush=True)


if __name__ == "__main__":
    main()