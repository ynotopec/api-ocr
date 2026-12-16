#!/usr/bin/env python3
"""GLM-OCR probe cases — variante booléenne explicite (zh2 + fr2).

Constate que la variante fr standard ne force pas les booléens : le modèle ne
rend du true/false que sur 1 image sur 5 (et alors 3/4 justes). Cette sonde
réitère avec des consignes qui imposent explicitement true/false.

Réutilise les helpers de run_glm_ocr.py. Sorties : results/raw_glm_cb_zh2/ et
results/raw_glm_cb_fr2/.

Usage :  .venv/bin/python probe_glm_bool.py
"""
from __future__ import annotations

import time
from pathlib import Path

import torch
from transformers import AutoProcessor, GlmOcrForConditionalGeneration

import run_glm_ocr as R

MODEL_ID = R.MODEL_ID


def main() -> None:
    print(f"[load] {MODEL_ID} ...", flush=True)
    t0 = time.perf_counter()
    model = GlmOcrForConditionalGeneration.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, device_map="cuda:0")
    model.eval()
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    dev = next(model.parameters()).device
    print(f"[load] done in {time.perf_counter() - t0:.1f}s device={dev}", flush=True)

    variants = {}
    for n in range(1, 6):
        gt = R.load_gt_labels(n)
        labels = list(gt.keys())
        schema = "{\n" + ",\n".join(f'  "{l}": ""' for l in labels) + "\n}"
        variants.setdefault("zh2", []).append(
            "请按下列JSON格式输出图中信息。对于每个勾选框（case à cocher），"
            "如果已勾选（contient X ou croix）填 true，未勾选（vide）填 false。"
            "只填 true 或 false，不要填其他内容:\n" + schema)
        variants.setdefault("fr2", []).append(
            "Observe les cases à cocher de l'image. Pour chaque motif, la valeur JSON "
            "est true si sa case est cochée (un X ou une croix est visible dans la case), "
            "false si la case est vide. Réponds UNIQUEMENT avec ce JSON, "
            "valeurs true ou false uniquement:\n" + schema)

    for variant, prompts in variants.items():
        d = R.RESULTS / f"raw_glm_cb_{variant}"
        print(f"\n[probe-{variant}]", flush=True)
        for n, prompt in enumerate(prompts, start=1):
            img = R.load_image(R.DATASET / "checked_box" / f"{n}.png")
            try:
                text, ntok, dt = R.generate(model, processor, img, prompt, dev)
                R.save(d / f"{n}.md", text, {
                    "category": "checked_box", "stem": str(n),
                    "mode": f"json_extraction_{variant}", "prompt": prompt,
                    "output_tokens": ntok, "gen_seconds": round(dt, 2),
                    "model": MODEL_ID})
                print(f"[probe-{variant}] image {n}: {ntok} tok in {dt:.1f}s", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"[probe-{variant}] image {n} ÉCHEC : {e}", flush=True)

    print("\n[all] probe booléenne terminée", flush=True)


if __name__ == "__main__":
    main()