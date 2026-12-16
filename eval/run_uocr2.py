#!/usr/bin/env python3
"""Unlimited-OCR-2 (baidu, 3.3B) sur le dataset « OCR-TO SEND » — même protocole
que LightOnOCR, GLM-OCR et les modèles gateway.

Deux modes (API `infer()` du modèle, trust_remote_code) :
1. Parsing — prompt par défaut (« Multi page parsing. », layout entraîné
   `<PAGE><image>` + consigne) sur les 16 items (12 images + board + 3 pages PDF)
   → results/raw_uocr2_run{N}/
2. Probe cases — consigne JSON true/false personnalisée (2 variantes fr/zh) sur
   les 5 images checked_box → results/raw_uocr2_cb_{fr,zh}/

Décodage glouton (temperature=0.0, défaut de infer()), max_new_tokens=4096,
PageCountGuard actif. Modèle chargé une seule fois ; sorties incrémentales.
Environnement : ~/work/uocr2-test/.venv (torch 2.11.0+cu130, transformers 4.52.1).

Usage :  ~/work/uocr2-test/.venv/bin/python run_uocr2.py [--runs 3]
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModel, AutoTokenizer

MODEL_ID = "baidu/Unlimited-OCR-2"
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

MAX_NEW_TOKENS = 4096


def load_image(path: Path) -> Image.Image:
    im = Image.open(path)
    if im.mode != "RGB":
        im = im.convert("RGB")
    return im


def load_gt_labels(n: int) -> dict:
    raw = (DATASET / "checked_box" / f"{n}.json").read_text(encoding="utf-8")
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return json.loads(re.sub(r",\s*([}\]])", r"\1", raw))


def build_probe_prompts(gt: dict) -> tuple[str, str]:
    """Deux variantes de consigne JSON true/false (schéma identique, labels GT).
    Le layout entraîné `<PAGE><image>` est préservé (prompt sans <image> →
    infer() construit "<PAGE><image>" + consigne)."""
    labels = list(gt.keys())
    schema = "{\n" + ",\n".join(f'  "{l}": ""' for l in labels) + "\n}"
    fr = ("Observe les cases à cocher de l'image. Pour chaque motif, la valeur JSON "
          "est true si sa case est cochée (un X ou une croix est visible dans la case), "
          "false si la case est vide. Réponds UNIQUEMENT avec ce JSON, "
          "valeurs true ou false uniquement:\n" + schema)
    zh = ("请按下列JSON格式输出图中信息。对于每个勾选框（case à cocher），"
          "如果已勾选（contient X ou croix）填 true，未勾选（vide）填 false。"
          "只填 true 或 false，不要填其他内容:\n" + schema)
    return fr, zh


def generate(model, tokenizer, image: Image.Image, prompt: str) -> tuple[str, int, float]:
    t1 = time.perf_counter()
    # no_repeat_ngram guard = défaut du serving SGLang officiel du modèle ;
    # sans lui, le décodage glouton boucle (« de la date » ×1300 → 4096 tok).
    res = model.infer(tokenizer, image_file=image, prompt=prompt,
                      return_dict=True, eval_mode=True, max_new_tokens=MAX_NEW_TOKENS,
                      no_repeat_ngram_size=35, ngram_window=128)
    dt = time.perf_counter() - t1
    return res["text"], len(res["token_ids"]), dt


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
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    model = AutoModel.from_pretrained(MODEL_ID, trust_remote_code=True,
                                      use_safetensors=True, torch_dtype=torch.bfloat16)
    model = model.eval().cuda()
    print(f"[load] done in {time.perf_counter() - t0:.1f}s device={next(model.parameters()).device}",
          flush=True)

    # --- Probe cases : consigne JSON true/false personnalisée (2 variantes) ---
    for variant in ("fr", "zh"):
        d = RESULTS / f"raw_uocr2_cb_{variant}"
        print(f"\n[probe] cases JSON — variante {variant}", flush=True)
        for n in range(1, 6):
            gt = load_gt_labels(n)
            fr, zh = build_probe_prompts(gt)
            prompt = fr if variant == "fr" else zh
            img = load_image(DATASET / "checked_box" / f"{n}.png")
            try:
                text, ntok, dt = generate(model, tokenizer, img, prompt)
                save(d / f"{n}.md", text, {
                    "category": "checked_box", "stem": str(n),
                    "mode": f"json_probe_{variant}", "prompt": prompt,
                    "output_tokens": ntok, "gen_seconds": round(dt, 2),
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
            pdf_pages[p] = im
    except Exception as e:  # noqa: BLE001
        print(f"[warn] PDF non rendu : {e}", flush=True)

    # --- Runs parsing (prompt par défaut) ---
    for run_idx in range(1, args.runs + 1):
        run_dir = RESULTS / f"raw_uocr2_run{run_idx}"
        print(f"\n[run {run_idx}/{args.runs}] début", flush=True)
        t_run = time.perf_counter()
        for cat, rel in IMAGE_ITEMS:
            stem = Path(rel).stem
            img = load_image(DATASET / rel)
            try:
                text, ntok, dt = generate(model, tokenizer, img, "")
                save(run_dir / cat / f"{stem}.md", text, {
                    "category": cat, "stem": stem, "source": rel,
                    "mode": "parsing_default_prompt", "run": run_idx,
                    "output_tokens": ntok, "gen_seconds": round(dt, 2),
                    "model": MODEL_ID,
                    "decoding": (f"greedy (temperature=0.0), max_new_tokens={MAX_NEW_TOKENS}, "
                                 "NoRepeatNGram ngram_size=35 window=128 (défaut serving officiel)")})
                print(f"[run {run_idx}] {cat}/{stem}: {ntok} tok in {dt:.1f}s", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"[run {run_idx}] {cat}/{stem} ÉCHEC : {e}", flush=True)
        for p, img in pdf_pages.items():
            stem = f"pdf_p{p + 1:02d}"
            try:
                text, ntok, dt = generate(model, tokenizer, img, "")
                save(run_dir / "layout_analysis_pdf" / f"{stem}.md", text, {
                    "category": "layout_analysis_pdf", "stem": stem, "run": run_idx,
                    "mode": "parsing_default_prompt", "output_tokens": ntok,
                    "gen_seconds": round(dt, 2), "model": MODEL_ID})
                print(f"[run {run_idx}] layout_analysis_pdf/{stem}: {ntok} tok in {dt:.1f}s",
                      flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"[run {run_idx}] layout_analysis_pdf/{stem} ÉCHEC : {e}", flush=True)
        print(f"[run {run_idx}] terminé en {time.perf_counter() - t_run:.0f}s", flush=True)

    print("\n[all] Unlimited-OCR-2 terminé", flush=True)


if __name__ == "__main__":
    main()