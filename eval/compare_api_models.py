#!/usr/bin/env python3
"""Comparaison OCR 3 modèles sur le dataset eval/dataset :
  1. lightonai/LightOnOCR-3-4B (local, sorties déjà dans results/raw/)
  2. ai-vision   (gateway api-llm-custom, inférence fraîche ici)
  3. ai-thinking (gateway api-llm-custom, inférence fraîche ici)

Phase 1 : inférence API des deux modèles gateway sur les mêmes items que
run_inference.py (12 images + 3 pages PDF rendues + board/PaperBoard.jpg).
Prompt générique identique pour les deux, temperature=0, max_tokens=8192.
Phase 2 : scoring des 3 modèles avec les fonctions de score.py (même GT).

Sorties : results/raw_ai_vision/, results/raw_ai_thinking/ (+ .meta.json),
          results/comparison.json, table markdown sur stdout.
"""
from __future__ import annotations

import base64
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

EVAL = Path(__file__).resolve().parent
DATASET = EVAL / "dataset"
RESULTS = EVAL / "results"

# même liste d'items que run_inference.py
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
    ("board", "board/PaperBoard.jpg"),
]
PDF_PATH = DATASET / "layout_analysis" / "250613_PGTA11-A87_Part1_organisation_sans_annuaire_v3.pdf"
PDF_SAMPLE_PAGES = [0, 12, 24]

OCR_PROMPT = ("Transcris intégralement le texte visible dans cette image. "
              "Réponds uniquement par la transcription, sans commentaire.")

MODELS = ["ai-vision", "ai-thinking"]

TAG = ""
if "--tag" in sys.argv:
    TAG = sys.argv[sys.argv.index("--tag") + 1]
SUF = f"_{TAG}" if TAG else ""


def gateway_config() -> tuple[str, str]:
    import os
    text = (Path.home() / ".hermes" / "config.yaml").read_text(encoding="utf-8")
    key = re.search(r"api_key:\s*(\S+)", text).group(1).strip("'\"")
    base = re.search(r"base_url:\s*(\S+)", text).group(1).strip("'\"").rstrip("/")
    return base, key


def call_gateway(model: str, img_bytes: bytes, mime: str,
                 base: str, key: str) -> dict:
    body = {
        "model": model,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": OCR_PROMPT},
                {"type": "image_url",
                 "image_url": {"url": f"data:{mime};base64,{base64.b64encode(img_bytes).decode()}"}},
            ],
        }],
        "max_tokens": 8192,
    }
    if "--no-temp" not in sys.argv:
        body["temperature"] = 0
    last_err = None
    for attempt in range(2):
        req = urllib.request.Request(
            f"{base}/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                d = json.load(r)
            dt = time.perf_counter() - t0
            msg = d["choices"][0]["message"]
            content = msg.get("content") or ""
            if isinstance(content, list):
                content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
            usage = d.get("usage", {}) or {}
            return {"text": content, "seconds": round(dt, 1),
                    "completion_tokens": usage.get("completion_tokens"),
                    "prompt_tokens": usage.get("prompt_tokens"), "error": None}
        except Exception as e:  # noqa: BLE001
            last_err = f"{type(e).__name__}: {e}"
            if attempt == 0:
                time.sleep(3)
    return {"text": "", "seconds": None, "completion_tokens": None,
            "prompt_tokens": None, "error": last_err}


def run_phase1() -> None:
    base, key = gateway_config()
    # rendu des pages PDF échantillonnées (même rendu que run_inference.py)
    import pypdfium2 as pdfium
    pdf = pdfium.PdfDocument(PDF_PATH)
    pdf_jobs = []
    for p in PDF_SAMPLE_PAGES:
        img = pdf[p].render(scale=200 / 72).to_pil()
        tmp = RESULTS / f"_tmp_pdf_p{p + 1:02d}.png"
        img.save(tmp)
        pdf_jobs.append(("layout_analysis_pdf", f"pdf_p{p + 1:02d}", tmp, "image/png"))

    for model in MODELS:
        out_root = RESULTS / f"raw_{model.replace('-', '_')}{SUF}"
        total_t = 0.0
        n_ok = n_err = 0
        jobs = [(cat, Path(DATASET / rel).stem, DATASET / rel) for cat, rel in ITEMS]
        all_jobs = [(c, s, p, "image/png" if p.suffix == ".png" else "image/jpeg")
                    for c, s, p in jobs] + pdf_jobs
        for cat, stem, path, mime in all_jobs:
            out_dir = out_root / cat
            out_dir.mkdir(parents=True, exist_ok=True)
            if (out_dir / f"{stem}.md").exists() and "--resume" in sys.argv:
                print(f"[{model}] {cat}/{stem}: déjà fait (resume)", flush=True)
                continue
            r = call_gateway(model, path.read_bytes(), mime, base, key)
            (out_dir / f"{stem}.md").write_text(r["text"], encoding="utf-8")
            (out_dir / f"{stem}.meta.json").write_text(json.dumps({
                "category": cat, "stem": stem, "model": model,
                "source": str(path), "seconds": r["seconds"],
                "completion_tokens": r["completion_tokens"],
                "prompt_tokens": r["prompt_tokens"],
                "decoding": "temperature=0, max_tokens=8192",
                "error": r["error"],
            }, indent=2, ensure_ascii=False), encoding="utf-8")
            status = f"{r['seconds']}s, {r['completion_tokens']} tok" if r["error"] is None else f"ERREUR {r['error']}"
            if r["error"] is None:
                total_t += r["seconds"] or 0
                n_ok += 1
            else:
                n_err += 1
            print(f"[{model}] {cat}/{stem}: {status}", flush=True)
        print(f"[{model}] phase1 terminée : {n_ok} ok, {n_err} erreur, "
              f"temps total {total_t:.0f}s", flush=True)
    # nettoyage des rendus PDF temporaires (après TOUS les modèles)
    for _, _, tmp, _ in pdf_jobs:
        tmp.unlink(missing_ok=True)


def score_all(raw_dir: Path, board_provenance: str) -> dict:
    sys.path.insert(0, str(EVAL))
    import score as S
    S.RAW = raw_dir
    res = {
        "checked_box": S.score_checked_box(),
        "form": S.score_form(),
        "table": S.score_table(),
        "board": S.score_board(),
        "layout_analysis_requete": S.score_text_items("layout_analysis/requete", ".md", "layout_analysis"),
        "layout_analysis_pdf": S.score_pdf_sample(),
    }
    res["board"]["provenance"] = board_provenance
    return res


def run_phase2() -> None:
    results = {
        "lightonocr-3-4b": score_all(RESULTS / "raw",
                                     "doublon exact du test du 09/12 — sortie réutilisée (échantillonnée)"),
        "ai-vision": score_all(RESULTS / f"raw_ai_vision{SUF}", "inférence API fraîche 2026-12-09"),
        "ai-thinking": score_all(RESULTS / f"raw_ai_thinking{SUF}", "inférence API fraîche 2026-12-09"),
    }
    (RESULTS / f"comparison{SUF}.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    # table markdown console
    def fmt(v):
        return "—" if v is None else f"{v:.0%}" if isinstance(v, float) and v <= 1 else str(v)
    rows = [
        ("checked_box (exactitude booléennes)", lambda r: f"{fmt(r['checked_box']['accuracy'])} "
                                                          f"({r['checked_box']['correct']}/{r['checked_box']['total']}, "
                                                          f"{r['checked_box']['unparsed']} non rendus)"),
        ("checked_box (états rendus seulement)", lambda r: fmt(r["checked_box"].get("accuracy_parsed"))),
        ("form (rappel membres GT)", lambda r: f"{fmt(r['form']['recall'])} "
                                               f"({r['form']['found']}/{r['form']['total']})"),
        ("table (rappel références)", lambda r: fmt(r["table"]["refs_recall"])),
        ("table (rappel montants)", lambda r: fmt(r["table"]["amounts_recall"])),
        ("board (couverture post-its)", lambda r: fmt(r["board"]["coverage"])),
        ("board (F1 tokens)", lambda r: fmt(r["board"]["token_f1"])),
        ("requête (F1 moyen)", lambda r: fmt(r["layout_analysis_requete"]["mean_f1"])),
        ("PDF natif (F1 moyen, 3 pages)", lambda r: fmt(r["layout_analysis_pdf"]["mean_f1"])),
    ]
    print("\n| Catégorie | LightOnOCR-3-4B | ai-vision | ai-thinking |")
    print("|---|---|---|---|")
    for label, fn in rows:
        cells = []
        for m in ("lightonocr-3-4b", "ai-vision", "ai-thinking"):
            try:
                cells.append(fn(results[m]))
            except Exception as e:  # noqa: BLE001
                cells.append(f"err: {e}")
        print(f"| {label} | {' | '.join(cells)} |")
    print(f"\n[written] {RESULTS / 'comparison.json'}")


if __name__ == "__main__":
    if "--phase2-only" in sys.argv:
        run_phase2()
    else:
        run_phase1()
        run_phase2()