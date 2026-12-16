#!/usr/bin/env python3
"""GLM-OCR (zai-org, 0.9B) sur le dataset « OCR-TO SEND » — même protocole que
LightOnOCR et les modèles gateway.

Deux modes (carte modèle) :
1. Document parsing — prompt fixe `Text Recognition:` sur les 16 items
   (12 images + board + 3 pages PDF) → results/raw_glm_run{N}/
2. Information extraction — schéma JSON strict (mode documenté) sur les 5
   images checked_box, en deux variantes de consigne (format chinois documenté
   et français) → results/raw_glm_cb_zh/ et results/raw_glm_cb_fr/

Décodage glouton (équivalent gateway temperature=0), max_new_tokens=4096.
Modèle chargé une seule fois ; sorties écrites incrémentalement.

Usage :  .venv/bin/python run_glm_ocr.py [--runs 3]
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, GlmOcrForConditionalGeneration

MODEL_ID = "zai-org/GLM-OCR"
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
PDF_SAMPLE_PAGES = [0, 12, 24]

PARSING_PROMPT = "Text Recognition:"


def load_image(path: Path) -> Image.Image:
    im = Image.open(path)
    if im.mode != "RGB":
        im = im.convert("RGB")
    im.thumbnail((2048, 2048))
    return im


def load_gt_labels(n: int) -> dict:
    raw = (DATASET / "checked_box" / f"{n}.json").read_text(encoding="utf-8")
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return json.loads(re.sub(r",\s*([}\]])", r"\1", raw))


def build_probe_prompts(gt: dict) -> tuple[str, str]:
    """Deux variantes de consigne JSON (schéma identique, labels GT en clés)."""
    labels = list(gt.keys())
    schema = "{\n" + ",\n".join(f'  "{l}": ""' for l in labels) + "\n}"
    zh = "请按下列JSON格式输出图中信息:\n" + schema
    fr = ("Pour chaque case à cocher de l'image, indique son état en JSON "
          "(true si la case est cochée, false sinon) :\n" + schema)
    return zh, fr


def generate(model, processor, image: Image.Image, prompt: str, dev) -> tuple[str, int, float]:
    messages = [{"role": "user", "content": [
        {"type": "image", "image": image},
        {"type": "text", "text": prompt},
    ]}]
    inputs = processor.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True,
        return_dict=True, return_tensors="pt",
    ).to(dev)
    t1 = time.perf_counter()
    with torch.inference_mode():
        output_ids = model.generate(**inputs, max_new_tokens=4096, do_sample=False)
    dt = time.perf_counter() - t1
    # encoder-decoder : generate ne rend que les tokens du décodeur
    text = processor.decode(output_ids[0], skip_special_tokens=True)
    n_out = int(output_ids.shape[1])
    return text, n_out, dt


def save(out_path: Path, text: str, meta: dict) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text, encoding="utf-8")
    (out_path.parent / (out_path.stem + ".meta.json")).write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=3)
    args = ap.parse_args()

    print(f"[load] {MODEL_ID} ...", flush=True)
    t0 = time.perf_counter()
    model = GlmOcrForConditionalGeneration.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, device_map="cuda:0")
    model.eval()
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    dev = next(model.parameters()).device
    print(f"[load] done in {time.perf_counter() - t0:.1f}s device={dev}", flush=True)

    # --- Probe cases : information extraction JSON (2 variantes) ---
    for variant in ("zh", "fr"):
        d = RESULTS / f"raw_glm_cb_{variant}"
        print(f"\n[probe] cases JSON — variante {variant}", flush=True)
        for n in range(1, 6):
            gt = load_gt_labels(n)
            zh, fr = build_probe_prompts(gt)
            prompt = zh if variant == "zh" else fr
            img = load_image(DATASET / "checked_box" / f"{n}.png")
            try:
                text, ntok, dt = generate(model, processor, img, prompt, dev)
                save(d / f"{n}.md", text, {
                    "category": "checked_box", "stem": str(n), "mode": f"json_extraction_{variant}",
                    "prompt": prompt, "output_tokens": ntok, "gen_seconds": round(dt, 2),
                    "model": MODEL_ID})
                print(f"[probe-{variant}] image {n}: {ntok} tok in {dt:.1f}s", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"[probe-{variant}] image {n} ÉCHEC : {e}", flush=True)

    # --- Pages PDF (rendu une fois) ---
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

    # --- Runs parsing ---
    for run_idx in range(1, args.runs + 1):
        run_dir = RESULTS / f"raw_glm_run{run_idx}"
        print(f"\n[run {run_idx}/{args.runs}] début", flush=True)
        t_run = time.perf_counter()
        for cat, rel in IMAGE_ITEMS:
            stem = Path(rel).stem
            img = load_image(DATASET / rel)
            try:
                text, ntok, dt = generate(model, processor, img, PARSING_PROMPT, dev)
                save(run_dir / cat / f"{stem}.md", text, {
                    "category": cat, "stem": stem, "source": rel,
                    "mode": "parsing", "run": run_idx, "output_tokens": ntok,
                    "gen_seconds": round(dt, 2), "model": MODEL_ID,
                    "decoding": "greedy (do_sample=False), max_new_tokens=4096"})
                print(f"[run {run_idx}] {cat}/{stem}: {ntok} tok in {dt:.1f}s", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"[run {run_idx}] {cat}/{stem} ÉCHEC : {e}", flush=True)
        for p, img in pdf_pages.items():
            stem = f"pdf_p{p + 1:02d}"
            try:
                text, ntok, dt = generate(model, processor, img, PARSING_PROMPT, dev)
                save(run_dir / "layout_analysis_pdf" / f"{stem}.md", text, {
                    "category": "layout_analysis_pdf", "stem": stem, "run": run_idx,
                    "mode": "parsing", "output_tokens": ntok, "gen_seconds": round(dt, 2),
                    "model": MODEL_ID})
                print(f"[run {run_idx}] layout_analysis_pdf/{stem}: {ntok} tok in {dt:.1f}s", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"[run {run_idx}] layout_analysis_pdf/{stem} ÉCHEC : {e}", flush=True)
        print(f"[run {run_idx}] terminé en {time.perf_counter() - t_run:.0f}s", flush=True)

    print("\n[all] GLM-OCR terminé", flush=True)


if __name__ == "__main__":
    main()