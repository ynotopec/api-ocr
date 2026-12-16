#!/usr/bin/env python3
"""Scoring CPU de RapidOCR : variance inter-runs (parsing).

Relit les sorties de run_rapidocr.py : results/raw_rapidocr_run{1..K}/.

Pas de nettoyage nécessaire : la sortie est du texte brut (lignes OCR), le
`normalize` du scoreur fait le reste. Pas de probe cases : RapidOCR est un
OCR pur sans chemin prompt → les états de cases ne sont pas rendus.

Sorties : results/rapidocr_report.json + results/rapidocr_report.md
Usage :  ~/work/rapidocr-test/.venv/bin/python score_rapidocr.py [--runs 3]
"""
from __future__ import annotations

import argparse
import json
import statistics
from importlib.metadata import version
from pathlib import Path

EVAL = Path(__file__).resolve().parent
RESULTS = EVAL / "results"

import score as S  # noqa: E402


def score_run(run_dir: Path) -> dict:
    S.RAW = run_dir
    cb = S.score_checked_box()
    fm = S.score_form()
    tb = S.score_table()
    bd = S.score_board()
    rq = S.score_text_items("layout_analysis/requete", ".md", "layout_analysis")
    pf = S.score_pdf_sample()
    return {
        "checked_box_accuracy": cb["accuracy"],
        "checked_box_correct": cb["correct"],
        "checked_box_parsed": cb["parsed"],
        "form_recall": fm["recall"],
        "table_refs_recall": tb["refs_recall"],
        "table_amounts_recall": tb["amounts_recall"],
        "board_coverage": bd["coverage"],
        "board_token_f1": bd["token_f1"],
        "requete_mean_f1": rq["mean_f1"],
        "pdf_mean_f1": pf["mean_f1"],
    }


def variance_stats(values: list) -> dict:
    vals = [v for v in values if v is not None]
    if not vals:
        return {"mean": None, "pstdev": None, "min": None, "max": None, "n": 0}
    return {
        "mean": round(statistics.fmean(vals), 4),
        "pstdev": round(statistics.pstdev(vals), 4) if len(vals) > 1 else 0.0,
        "min": min(vals), "max": max(vals), "n": len(vals),
    }


METRIC_LABELS = {
    "checked_box_accuracy": "Cases — exactitude (parsing OCR)",
    "form_recall": "Form — rappel membres",
    "table_refs_recall": "Table — rappel références",
    "table_amounts_recall": "Table — rappel montants",
    "board_coverage": "Board — couverture post-its",
    "board_token_f1": "Board — F1 tokens",
    "requete_mean_f1": "Requête — F1 moyen",
    "pdf_mean_f1": "PDF rendu 200 dpi — F1 moyen",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=3)
    args = ap.parse_args()

    run_dirs = [RESULTS / f"raw_rapidocr_run{r}" for r in range(1, args.runs + 1)]
    run_dirs = [d for d in run_dirs if d.exists()]
    if not run_dirs:
        print("Aucun run trouvé (raw_rapidocr_run*) — lance d'abord run_rapidocr.py")
        return

    per_run = []
    for d in run_dirs:
        tag = d.name.replace("raw_rapidocr_", "")
        print(f"[score] {tag} ...", flush=True)
        per_run.append((tag, score_run(d)))

    variance = {}
    for key, label in METRIC_LABELS.items():
        vals = [r.get(key) for _, r in per_run]
        variance[key] = {"label": label, **variance_stats(vals),
                         "per_run": {t: r.get(key) for t, r in per_run}}

    out = {"variance_runs": [t for t, _ in per_run],
           "variance": variance, "per_run_raw": {t: r for t, r in per_run},
           "note": ("RapidOCR = moteur OCR pur (PP-OCRv6 multi small ONNX, CPU), "
                    "pas de layout/tableaux/prompt libre → probe cases N/A ; "
                    "PDF = pages rendues en PNG 200 dpi puis OCR (pas de couche "
                    "texte native) ; décodage glouton → déterministe")}
    (RESULTS / "rapidocr_report.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [f"# RapidOCR ({version('rapidocr')}) — parsing ×{len(per_run)} runs", ""]
    lines.append("Probe cases : N/A (OCR pur sans prompt libre).")
    lines.append("")
    lines.append("## Variance inter-runs (pipeline déterministe)")
    lines.append("")
    lines.append("| Métrique | " + " | ".join(t for t, _ in per_run) + " | Moy | σ | Min–Max |")
    lines.append("|---" * (len(per_run) + 4) + "|")
    for key, label in METRIC_LABELS.items():
        v = variance[key]
        cells = []
        for t, _ in per_run:
            val = v["per_run"].get(t)
            cells.append("—" if val is None else f"{val:.3f}")
        mean = "—" if v["mean"] is None else f"{v['mean']:.3f}"
        sd = "—" if v["pstdev"] is None else f"{v['pstdev']:.3f}"
        mm = "—" if v["min"] is None else f"{v['min']:.3f}–{v['max']:.3f}"
        lines.append(f"| {label} | " + " | ".join(cells) + f" | {mean} | {sd} | {mm} |")
    lines.append("")
    (RESULTS / "rapidocr_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\n[written] {RESULTS / 'rapidocr_report.json'} et {RESULTS / 'rapidocr_report.md'}")


if __name__ == "__main__":
    main()