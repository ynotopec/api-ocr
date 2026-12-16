#!/usr/bin/env python3
"""Scoring CPU de GLM-OCR : variance inter-runs (parsing) + probe JSON cases.

Relit les sorties de run_glm_ocr.py :
- results/raw_glm_run{1..K}/  → variance (re-score via score.py, RAW rebindé)
- results/raw_glm_cb_zh|fr/   → probe cases en extraction JSON (2 variantes)

Sorties : results/glm_report.json + results/glm_report.md
Usage :  .venv/bin/python score_glm_ocr.py [--runs 3]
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

TRUE_WORDS = {"true", "vrai", "oui", "coche", "cochée", "checked", "x", "✓", "✔", "1", "yes"}
FALSE_WORDS = {"false", "non", "non coche", "non cochée", "unchecked", "vide", "0", "no"}


def load_gt_labels(n: int) -> dict:
    raw = (DATASET / "checked_box" / f"{n}.json").read_text(encoding="utf-8")
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return json.loads(re.sub(r",\s*([}\]])", r"\1", raw))


def parse_bool(v) -> bool | None:
    """Mappe une valeur JSON/texte vers un booléen, tolérant."""
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return bool(v)
    if isinstance(v, str):
        s = v.strip().lower().strip('"\'')
        s_norm = s.replace("é", "e").replace("è", "e")
        if s_norm in TRUE_WORDS or s in TRUE_WORDS:
            return True
        if s_norm in FALSE_WORDS or s in FALSE_WORDS:
            return False
    return None


def clean_glm_output(text: str) -> str:
    """Nettoie l'artéfact de décodage GLM-OCR : dérive de tokens <|image|> au
    début de la sortie, suivie de l'écho du prompt. Le contenu réel vient après.
    (Artefact vérifié : 1 seule vague, 0 contenu entre vagues, sur les 4 fichiers
    audités — structure vague → écho prompt → contenu.)"""
    t = re.sub(r"(?:<\|image\|>\s*)+", "", text)
    t = re.sub(r"^\s*Text Recognition:\s*\n?", "", t)
    return t.strip()


def write_clean_copies(run_dir: Path) -> Path:
    """Copie nettoyée d'un run dans raw_glm_runN_clean/ (origins préservés)."""
    clean_dir = run_dir.parent / (run_dir.name + "_clean")
    if clean_dir.exists():
        return clean_dir
    for src in run_dir.rglob("*.md"):
        rel = src.relative_to(run_dir)
        dst = clean_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(clean_glm_output(src.read_text(encoding="utf-8")), encoding="utf-8")
    return clean_dir


def extract_json(text: str) -> dict | None:
    """Extrait le JSON de réponse du modèle : bloc délimité (fence) d'abord,
    puis dernier bloc {...} plat parseable (l'écho du prompt contient aussi un
    schema vide, la réponse du modèle vient après → on prend la DERNIÈRE)."""
    text_clean = clean_glm_output(text)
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


def _try_load_obj(block: str):
    for candidate in (block, re.sub(r",\s*([}\]])", r"\1", block)):
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    return None


def score_json_probe(variant: str) -> dict:
    total = correct = parsed = 0
    per_image = []
    d = RESULTS / f"raw_glm_cb_{variant}"
    for n in range(1, 6):
        f = d / f"{n}.md"
        out = clean_glm_output(f.read_text(encoding="utf-8")) if f.exists() else ""
        gt = load_gt_labels(n)
        obj = extract_json(out)
        row = {}
        for label, expected in gt.items():
            state = None
            if obj is not None:
                # correspondance clé exacte puis normalisée
                for k, v in obj.items():
                    kn = k.strip().lower().replace("é", "e").replace("è", "e")
                    ln = label.strip().lower().replace("é", "e").replace("è", "e")
                    if kn == ln:
                        state = parse_bool(v)
                        break
            if state is None:
                # repli : heuristique texte (mêmes marqueurs que le gateway)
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

    run_dirs = [RESULTS / f"raw_glm_run{r}" for r in range(1, args.runs + 1)]
    run_dirs = [d for d in run_dirs if d.exists()]
    if not run_dirs:
        print("Aucun run trouvé (raw_glm_run*) — lance d'abord run_glm_ocr.py")
        return

    per_run = []
    for d in run_dirs:
        tag = d.name.replace("raw_glm_", "")
        clean_d = write_clean_copies(d)
        print(f"[score] {tag} (sortie nettoyée) ...", flush=True)
        per_run.append((tag, score_run(clean_d)))

    probes = {}
    for variant in ("zh", "fr", "zh2", "fr2"):
        d = RESULTS / f"raw_glm_cb_{variant}"
        if d.exists():
            probes[variant] = score_json_probe(variant)

    variance = {}
    for key, label in METRIC_LABELS.items():
        vals = [r.get(key) for _, r in per_run]
        variance[key] = {"label": label, **variance_stats(vals),
                         "per_run": {t: r.get(key) for t, r in per_run}}

    out = {"probes": probes, "variance_runs": [t for t, _ in per_run],
           "variance": variance, "per_run_raw": {t: r for t, r in per_run}}
    (RESULTS / "glm_report.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = ["# GLM-OCR (zai-org, 0.9B) — parsing ×{0} runs + probe JSON cases".format(len(per_run)), ""]
    for variant, p in probes.items():
        lines.append(f"## Probe cases — extraction JSON (variante {variant})")
        acc = p["accuracy"]
        lines.append(f"- Exactitude : **{acc:.0%}** ({p['correct']}/{p['total']}), "
                     f"{p['parsed']} états rendus, {p['unparsed']} non rendus, "
                     f"JSON parsé sur {p['json_parsed_images']}/5 images")
        lines.append("")
    lines.append("## Variance inter-runs (mode parsing, décodage glouton)")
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
    (RESULTS / "glm_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\n[written] {RESULTS / 'glm_report.json'} et {RESULTS / 'glm_report.md'}")


if __name__ == "__main__":
    main()