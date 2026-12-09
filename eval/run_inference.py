#!/usr/bin/env python3
"""Inférence LightOnOCR-3-4B sur le dataset eval/dataset (items avec GT).

Board/PaperBoard.jpg étant un doublon exact de la photo Kanban testée le 2026-12-09,
son inférence n'est pas rejouée ici (score.py réutilise la sortie du 09/12).

Paramètres validés (cf. skill lightonocr-ocr) : device cuda:0 explicite,
sampling t=0.2 / top_p=0.9 / repetition_penalty=1.1, redimensionnement 2048 px.
Le GT est lu directement dans dataset/ par score.py — pas de copie ici.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

MODEL_ID = "lightonai/LightOnOCR-3-4B"
EVAL = Path(__file__).resolve().parent
DATASET = EVAL / "dataset"
RAW = EVAL / "results" / "raw"

# (category, relative image path) — items à inférer
ITEMS = [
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
]

PDF_PATH = DATASET / "layout_analysis" / "250613_PGTA11-A87_Part1_organisation_sans_annuaire_v3.pdf"
PDF_SAMPLE_PAGES = [0, 12, 24]  # 3 pages sur 25 (couche texte = GT implicite)


def load_image(path: Path) -> Image.Image:
    im = Image.open(path)
    if im.mode != "RGB":
        im = im.convert("RGB")
    im.thumbnail((2048, 2048))
    return im


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    print(f"[load] {MODEL_ID} ...", flush=True)
    t0 = time.perf_counter()
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, device_map="cuda:0"
    )
    model.eval()
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    dev = next(model.parameters()).device
    print(f"[load] done in {time.perf_counter() - t0:.1f}s device={dev}", flush=True)

    jobs: list[tuple[str, str, Image.Image, str]] = []
    for cat, rel in ITEMS:
        path = DATASET / rel
        jobs.append((cat, Path(path).stem, load_image(path), str(path)))
    try:
        import pypdfium2 as pdfium
        pdf = pdfium.PdfDocument(PDF_PATH)
        for p in PDF_SAMPLE_PAGES:
            img = pdf[p].render(scale=200 / 72).to_pil()
            if img.mode != "RGB":
                img = img.convert("RGB")
            img.thumbnail((2048, 2048))
            jobs.append(("layout_analysis_pdf", f"pdf_p{p + 1:02d}", img, f"{PDF_PATH.name}#page={p + 1}"))
    except Exception as e:  # noqa: BLE001
        print(f"[warn] PDF non rendu : {e}", flush=True)

    for cat, stem, image, source in jobs:
        out_dir = RAW / cat
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n[item] {cat}/{stem} size={image.size}", flush=True)

        conversation = [{"role": "user", "content": [{"type": "image", "image": image}]}]
        inputs = processor.apply_chat_template(
            conversation,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            enable_thinking=False,
        ).to(dev)
        t1 = time.perf_counter()
        with torch.inference_mode():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=4096,
                do_sample=True,
                temperature=0.2,
                top_p=0.9,
                repetition_penalty=1.1,
            )
        dt = time.perf_counter() - t1
        text = processor.decode(output_ids[0, inputs["input_ids"].shape[1]:],
                                skip_special_tokens=True)
        n_out = int(output_ids.shape[1] - inputs["input_ids"].shape[1])

        (out_dir / f"{stem}.md").write_text(text, encoding="utf-8")
        (out_dir / f"{stem}.meta.json").write_text(json.dumps({
            "category": cat,
            "stem": stem,
            "source": source,
            "image_size": list(image.size),
            "output_tokens": n_out,
            "gen_seconds": round(dt, 2),
            "tokens_per_second": round(n_out / dt, 2),
            "model": MODEL_ID,
            "decoding": "sample t=0.2 top_p=0.9 repetition_penalty=1.1, thinking=False",
        }, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[done] {n_out} tokens in {dt:.1f}s ({n_out / dt:.2f} tok/s)", flush=True)

    print("\n[all] inférence terminée", flush=True)


if __name__ == "__main__":
    main()