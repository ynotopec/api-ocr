#!/usr/bin/env python3
"""Scoring CPU de la parité LightOnOCR : variance inter-runs + probe grounding.

Relit les sorties produites par run_lightonocr_parity.py :
- results/raw_lo_run{1..K}/  → variance (re-score via score.py, RAW rebindé)
- results/raw_lo_cb_grounding/ → probe cases ciblées en mode grounding

Sorties : results/lo_parity.json + results/lo_parity_report.md
Usage :  .venv/bin/python score_lightonocr_parity.py [--runs 3]
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

EVAL = Path(__file__).resolve().parent
RESULTS = EVAL / "results"
DATASET = EVAL / "dataset"

import score as S  # noqa: E402  (module du même dossier)


def load_gt_checkbox(n: int) -> dict:
    raw = (DATASET / "checked_box" / f"{n}.json").read_text(encoding="utf-8")
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return json.loads(re.sub(r",\s*([}\]])", r"\1", raw))


def score_grounding_probe() -> dict:
    """Score des sorties mode grounding avec checkbox_state (même heuristique que le gateway)."""
    total = correct = parsed = 0
    per_image = []
    d = RESULTS / "raw_lo_cb_grounding"
    for n in range(1, 6):
        f = d / f"{n}.md"
        ocr = f.read_text(encoding="utf-8") if f.exists() else ""
        gt = load_gt_checkbox(n)
        row = {}
        for label, expected in gt.items():
            state = S.checkbox_state(ocr, label)
            total += 1
            if state is None:
                row[label] = {"expected": expected, "found": None}
            else:
                parsed += 1
                if state == expected:
                    correct += 1
                row[label] = {"expected": expected, "found": state}
        per_image.append({"image": n, "checkboxes": row})
    return {
        "mode": "grounding",
        "accuracy": round(correct / total, 4) if total else None,
        "correct": correct, "total": total, "parsed": parsed, "unparsed": total - parsed,
        "per_image": per_image,
    }


def score_run(run_dir: Path) -> dict:
    """Re-score un run complet via score.py (RAW rebindé)."""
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


def variance_stats(values: list[float]) -> dict:
    vals = [v for v in values if v is not None]
    if not vals:
        return {"mean": None, "pstdev": None, "min": None, "max": None, "n": 0}
    return {
        "mean": round(statistics.fmean(vals), 4),
        "pstdev": round(statistics.pstdev(vals), 4) if len(vals) > 1 else 0.0,
        "min": min(vals), "max": max(vals), "n": len(vals),
    }


METRIC_LABELS = {
    "checked_box_accuracy": "Cases à cocher — exactitude (transcription)",
    "form_recall": "Form — rappel membres",
    "table_refs_recall": "Table — rappel références",
    "table_amounts_recall": "Table — rappel montants",
    "board_coverage": "Board — couverture post-its",
    "board_token_f1": "Board — F1 tokens",
    "requete_mean_f1": "Requête — F1 moyen",
    "pdf_mean_f1": "PDF natif — F1 moyen",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=3)
    args = ap.parse_args()

    run_dirs = [RESULTS / f"raw_lo_run{r}" for r in range(1, args.runs + 1)]
    run_dirs = [d for d in run_dirs if d.exists()]
    if not run_dirs:
        print("Aucun run trouvé (raw_lo_run*) — lance d'abord run_lightonocr_parity.py")
        return

    per_run = []
    for d in run_dirs:
        tag = d.name.replace("raw_lo_", "")
        print(f"[score] {tag} ...", flush=True)
        per_run.append((tag, score_run(d)))

    grounding = score_grounding_probe()

    # variance par métrique
    variance = {}
    for key, label in METRIC_LABELS.items():
        vals = [r.get(key) for _, r in per_run]
        variance[key] = {"label": label, **variance_stats(vals),
                         "per_run": {t: r.get(key) for t, r in per_run}}

    out = {
        "grounding_probe": grounding,
        "variance_runs": [t for t, _ in per_run],
        "variance": variance,
        "per_run_raw": {t: r for t, r in per_run},
    }
    (RESULTS / "lo_parity.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    # rapport markdown
    lines = ["# Parité LightOnOCR-3-4B — probe grounding + variance inter-runs", ""]
    lines.append(f"**Runs de variance :** {', '.join(t for t, _ in per_run)} "
                 f"(sampling t=0.2/top_p=0.9/repetition_penalty=1.1, cuda:0)")
    lines.append("")
    lines.append("## Probe cases ciblées — mode `grounding`")
    lines.append(f"- Exactitude : **{grounding['accuracy']:.0%}** "
                 f"({grounding['correct']}/{grounding['total']}), "
                 f"{grounding['parsed']} états rendus, {grounding['unparsed']} non rendus")
    lines.append("- Référence transcription (run canonique) : 30 % (6/20), 6 rendus. "
                 "Modèles gateway prompt ciblé : ai-vision 55 %, ai-thinking 80 % (temp=0).")
    lines.append("")
    lines.append("## Variance inter-runs (mode transcription)")
    lines.append("")
    hdr = "| Métrique | " + " | ".join(t for t, _ in per_run) + " | Moy | σ | Min–Max |"
    lines.append(hdr)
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
    (RESULTS / "lo_parity_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\n[written] {RESULTS / 'lo_parity.json'} et {RESULTS / 'lo_parity_report.md'}")


if __name__ == "__main__":
    main()