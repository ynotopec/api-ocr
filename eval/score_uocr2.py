#!/usr/bin/env python3
"""Scoring CPU d'Unlimited-OCR-2 : variance inter-runs (parsing) + probe JSON cases.

Relit les sorties de run_uocr2.py :
- results/raw_uocr2_run{1..K}/  → variance (re-score via score.py, RAW rebindé)
- results/raw_uocr2_cb_fr|zh/   → probe cases en extraction JSON (2 variantes)

Nettoyage spécifique UOCR : la sortie est un layout structuré
`<BLOCK>type[x1, y1, x2, y2]<FORK>contenu` — on extrait le contenu, on
dédoublonne les blocs consécutifs identiques (résidus de boucle type « Z4 »),
on jette les blocs vides (ex. <BLOCK>image).

Sorties : results/uocr2_report.json + results/uocr2_report.md
Usage :  ~/work/uocr2-test/.venv/bin/python score_uocr2.py [--runs 3]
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

import score as S  # noqa: E402
from score_glm_ocr import (TRUE_WORDS, FALSE_WORDS, load_gt_labels, parse_bool,
                           _try_load_obj)


def clean_uocr_output(text: str) -> str:
    """Extrait le contenu texte de la sortie layout <BLOCK>...<FORK>... ;
    dédoublonne les blocs consécutifs identiques ; ignore les blocs vides."""
    chunks = re.split(r"(?=<BLOCK>)", text)
    contents = []
    for ch in chunks:
        if "<FORK>" not in ch:
            continue
        content = ch.split("<FORK>", 1)[1].strip()
        if not content:
            continue
        if contents and contents[-1] == content:
            continue  # résidu de boucle : bloc répété consécutivement
        contents.append(content)
    return "\n".join(contents).strip()


def write_clean_copies(run_dir: Path) -> Path:
    """Copie nettoyée d'un run dans raw_uocr2_runN_clean/ (origins préservés)."""
    clean_dir = run_dir.parent / (run_dir.name + "_clean")
    if clean_dir.exists():
        return clean_dir
    for src in run_dir.rglob("*.md"):
        rel = src.relative_to(run_dir)
        dst = clean_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(clean_uocr_output(src.read_text(encoding="utf-8")), encoding="utf-8")
    return clean_dir


def extract_json(text: str) -> dict | None:
    """Bloc délimité (fence) d'abord, puis dernier bloc {...} plat parseable."""
    text_clean = clean_uocr_output(text) if "<BLOCK>" in text else text.strip()
    for m in re.finditer(r"```\s*(?:json)?\s*(\{.*?\})\s*```", text_clean, re.DOTALL):
        obj = _try_load_obj(m.group(1))
        if obj is not None:
            return obj
    blocks = re.findall(r"\{[^{}]*\}", text_clean, re.DOTALL)
    for block in reversed(blocks):
        obj = _try_load_obj(block)
        if obj is not None:
            return obj
    return None


def score_json_probe(variant: str) -> dict:
    total = correct = parsed = 0
    per_image = []
    d = RESULTS / f"raw_uocr2_cb_{variant}"
    for n in range(1, 6):
        f = d / f"{n}.md"
        out = f.read_text(encoding="utf-8") if f.exists() else ""
        gt = load_gt_labels(n)
        obj = extract_json(out)
        row = {}
        for label, expected in gt.items():
            state = None
            if obj is not None:
                for k, v in obj.items():
                    kn = k.strip().lower().replace("é", "e").replace("è", "e")
                    ln = label.strip().lower().replace("é", "e").replace("è", "e")
                    if kn == ln:
                        state = parse_bool(v)
                        break
            if state is None:
                state = S.checkbox_state(out, label)
            total += 1
            if state is None:
                row[label] = {"expected": expected, "found": None}
            else:
                parsed += 1
                if state == expected:
                    correct += 1
                row[label] = {"expected": expected, "found": state}
        per_image.append({"image": n, "json_parsed": obj is not None, "checkboxes": row})
    return {
        "variant": variant,
        "accuracy": round(correct / total, 4) if total else None,
        "correct": correct, "total": total, "parsed": parsed, "unparsed": total - parsed,
        "json_parsed_images": sum(1 for r in per_image if r["json_parsed"]),
        "per_image": per_image,
    }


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
    "checked_box_accuracy": "Cases — exactitude (parsing)",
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

    run_dirs = [RESULTS / f"raw_uocr2_run{r}" for r in range(1, args.runs + 1)]
    run_dirs = [d for d in run_dirs if d.exists()]
    if not run_dirs:
        print("Aucun run trouvé (raw_uocr2_run*) — lance d'abord run_uocr2.py")
        return

    per_run = []
    for d in run_dirs:
        tag = d.name.replace("raw_uocr2_", "")
        clean_d = write_clean_copies(d)
        print(f"[score] {tag} (sortie nettoyée) ...", flush=True)
        per_run.append((tag, score_run(clean_d)))

    probes = {}
    for variant in ("fr", "zh"):
        d = RESULTS / f"raw_uocr2_cb_{variant}"
        if d.exists():
            probes[variant] = score_json_probe(variant)

    variance = {}
    for key, label in METRIC_LABELS.items():
        vals = [r.get(key) for _, r in per_run]
        variance[key] = {"label": label, **variance_stats(vals),
                         "per_run": {t: r.get(key) for t, r in per_run}}

    out = {"probes": probes, "variance_runs": [t for t, _ in per_run],
           "variance": variance, "per_run_raw": {t: r for t, r in per_run}}
    (RESULTS / "uocr2_report.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = ["# Unlimited-OCR-2 (baidu, 3.3B) — parsing ×{0} runs + probe JSON cases".format(len(per_run)), ""]
    for variant, p in probes.items():
        acc = p["accuracy"]
        lines.append(f"## Probe cases — extraction JSON (variante {variant})")
        lines.append(f"- Exactitude : **{acc:.0%}** ({p['correct']}/{p['total']}), "
                     f"{p['parsed']} états rendus, {p['unparsed']} non rendus, "
                     f"JSON parsé sur {p['json_parsed_images']}/5 images")
        lines.append("")
    lines.append("## Variance inter-runs (mode parsing, décodage glouton + NoRepeatNGram)")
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
    (RESULTS / "uocr2_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\n[written] {RESULTS / 'uocr2_report.json'} et {RESULTS / 'uocr2_report.md'}")


if __name__ == "__main__":
    main()