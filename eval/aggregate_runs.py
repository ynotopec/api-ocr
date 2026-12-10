#!/usr/bin/env python3
"""Agrège des runs de retest gateway : statistiques par métrique (moyenne,
écart-type, min-max), stabilité inter-runs, et position de références optionnelles.

Usage :
  aggregate_runs.py [--runs run2,run3,run4,run5] [--out series]
                    [--baseline-temp0] [--with-run1]

Mapping run -> fichiers : run2 utilise les noms sans suffixe (comparison.json,
checkbox_targeted.json, raw_ai_<m>) ; runN utilise le suffixe _runN.
--baseline-temp0 : ajoute les colonnes de référence des runs temp=0 (run2-run5).
--with-run1 : positionne run1 (pré-changement, sauvegardes scratch) dans l'intervalle.
Sorties : results/<out>.json + results/<out>_report.md + résumé stdout.
"""
from __future__ import annotations

import argparse
import difflib
import json
import statistics
import sys
from pathlib import Path

EVAL = Path(__file__).resolve().parent
RESULTS = EVAL / "results"
SCRATCH = Path.home() / ".hermes" / "cache" / "scratch"

MODELS = ["ai-vision", "ai-thinking"]


def files_for(tag: str) -> tuple[str, str, str]:
    """(fichier comparison, fichier checkbox_targeted, suffixe dirs raw)."""
    if tag == "run2":
        return "comparison.json", "checkbox_targeted.json", ""
    return f"comparison_{tag}.json", f"checkbox_targeted_{tag}.json", f"_{tag}"


METRICS = [
    ("checked_box générique (accuracy)", "comp", lambda c, m: c[m]["checked_box"]["accuracy"]),
    ("checked_box générique (corrects)", "comp", lambda c, m: c[m]["checked_box"]["correct"]),
    ("checked_box ciblé (accuracy)", "cb", lambda c, m: c["checkboxes"][m]["accuracy"] if "checkboxes" in c else c[m]["accuracy"], "accuracy"),
    ("checked_box ciblé (corrects)", "cb", lambda c, m: c["checkboxes"][m]["correct"] if "checkboxes" in c else c[m]["correct"], "correct"),
    ("form (rappel)", "comp", lambda c, m: c[m]["form"]["recall"]),
    ("table (refs)", "comp", lambda c, m: c[m]["table"]["refs_found"]),
    ("table (montants)", "comp", lambda c, m: c[m]["table"]["amounts_found"]),
    ("board (couverture)", "comp", lambda c, m: c[m]["board"]["coverage"]),
    ("board (F1)", "comp", lambda c, m: c[m]["board"]["token_f1"]),
    ("requête (F1 moyen)", "comp", lambda c, m: c[m]["layout_analysis_requete"]["mean_f1"]),
    ("PDF natif (F1 moyen)", "comp", lambda c, m: c[m]["layout_analysis_pdf"]["mean_f1"]),
]


def load_json(p: Path):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def collect(tags: list[str]) -> tuple[dict, dict]:
    comp, cbs = {}, {}
    for tag in tags:
        cf, cbf, _ = files_for(tag)
        d = load_json(RESULTS / cf)
        if d:
            comp[tag] = d
        cb = load_json(RESULTS / cbf)
        if cb:
            cbs[tag] = {"checkboxes": cb}
    return comp, cbs


def metric_value(src: dict, model: str, fn) -> float | None:
    try:
        v = fn(src, model)
        return float(v) if v is not None else None
    except Exception:  # noqa: BLE001
        return None


def latency_stats(raw_root: Path) -> tuple[float, int]:
    ts = []
    for f in raw_root.glob("*/*.meta.json"):
        m = load_json(f)
        if m and m.get("seconds"):
            ts.append(m["seconds"])
    return (sum(ts) / len(ts), len(ts)) if ts else (0.0, 0)


def stability(dirs: list[Path]) -> float | None:
    """Similarité moyenne entre runs consécutifs sur les items communs."""
    if len(dirs) < 2:
        return None
    ratios = []
    for a, b in zip(dirs, dirs[1:]):
        if not a.exists():
            continue
        fa = {p.name: p.read_text(encoding="utf-8", errors="replace") for p in a.rglob("*.md")}
        fb = {p.name: p.read_text(encoding="utf-8", errors="replace") for p in b.rglob("*.md")}
        for k in sorted(set(fa) & set(fb)):
            ratios.append(difflib.SequenceMatcher(None, fa[k], fb[k]).ratio())
    return sum(ratios) / len(ratios) if ratios else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="run2,run3,run4,run5")
    ap.add_argument("--out", default="series")
    ap.add_argument("--baseline-temp0", action="store_true",
                    help="ajoute la référence temp=0 (runs 2-5) si présente")
    ap.add_argument("--with-run1", action="store_true",
                    help="positionne run1 (pré-changement) dans l'intervalle")
    args = ap.parse_args()
    tags = [t.strip() for t in args.runs.split(",") if t.strip()]
    comp, cbs = collect(tags)
    if not comp:
        print(f"Aucun fichier comparison pour {tags} — abort")
        sys.exit(1)
    runs = [t for t in tags if t in comp]

    temp0_comp, temp0_cbs = ({}, {})
    if args.baseline_temp0:
        temp0_comp, temp0_cbs = collect(["run2", "run3", "run4", "run5"])
    run1_comp = (load_json(SCRATCH / "comparison_run1.json") or {}) if args.with_run1 else {}
    run1_cbs = (load_json(SCRATCH / "checkbox_run1.json") or {}) if args.with_run1 else {}

    report: dict = {"runs": runs, "modeles": {}}
    lines = [f"# Série gateway `{args.out}` — runs analysés : {', '.join(runs)}", ""]
    if args.baseline_temp0 and temp0_comp:
        lines += ["Référence : moyenne temp=0 sur run2-run5 (« t=0 moy ») et son intervalle "
                  "[min–max] (« t=0 min–max »).", ""]

    for model in MODELS:
        slug = model.replace("-", "_")
        stats_rows = []
        for label, kind, fn, *rest in METRICS:
            pairs = []
            for tag in runs:
                src = cbs.get(tag) if kind == "cb" else comp.get(tag)
                if src is None:
                    continue
                v = metric_value(src, model, fn)
                if v is not None:
                    pairs.append((tag, v))
            vals = [v for _, v in pairs]
            if not vals:
                continue
            row = {"metric": label, "values": dict(pairs),
                   "mean": round(statistics.fmean(vals), 4),
                   "pstdev": round(statistics.pstdev(vals), 4) if len(vals) > 1 else 0.0,
                   "min": min(vals), "max": max(vals)}
            if args.baseline_temp0:
                tvals = []
                for ttag in ("run2", "run3", "run4", "run5"):
                    src = temp0_cbs.get(ttag) if kind == "cb" else temp0_comp.get(ttag)
                    if src is None:
                        continue
                    if kind == "cb":
                        per = src.get("checkboxes", {}).get(model)
                        if per:
                            tvals.append(float(per[rest[0]]))
                    else:
                        v = metric_value(src, model, fn)
                        if v is not None:
                            tvals.append(v)
                if tvals:
                    row["t0_mean"] = round(statistics.fmean(tvals), 4)
                    row["t0_min"], row["t0_max"] = min(tvals), max(tvals)
                    row["mean_in_t0_range"] = (min(tvals) - 1e-9 <= row["mean"] <= max(tvals) + 1e-9)
            if args.with_run1:
                r1val = None
                if kind == "cb":
                    r1cb = run1_cbs.get(model)
                    r1val = r1cb.get(rest[0]) if r1cb else None
                elif run1_comp:
                    r1val = metric_value(run1_comp, model, fn)
                row["run1"] = r1val
                if r1val is not None:
                    row["run1_in_range"] = row["min"] - 1e-9 <= r1val <= row["max"] + 1e-9
            stats_rows.append(row)

        lats = {}
        for tag in tags:
            root = RESULTS / f"raw_{slug}{files_for(tag)[2]}"
            if root.exists():
                avg, n = latency_stats(root)
                if n:
                    lats[tag] = {"avg_s": round(avg, 1), "items": n}
        raw_dirs = []
        for tag in runs:
            d = RESULTS / f"raw_{slug}{files_for(tag)[2]}"
            if d.exists():
                raw_dirs.append(d)
        stab = stability(raw_dirs)
        cb_dirs = []
        for tag in runs:
            d = RESULTS / f"raw_{slug}_cb{files_for(tag)[2]}"
            if d.exists():
                cb_dirs.append(d)
        stab_cb = stability(cb_dirs)
        report["modeles"][model] = {"metrics": stats_rows, "latences": lats,
                                    "stabilite_inter_runs": stab, "stabilite_cb": stab_cb}

        lines.append(f"## {model}")
        lines.append("")
        hdr = "| Métrique | " + " | ".join(runs) + " | Moy | σ | Min–Max |"
        sep = "|---" * (len(runs) + 4) + "|"
        if args.baseline_temp0 and temp0_comp:
            hdr += " t=0 moy | t=0 min–max | Moy. dans l'intervalle t=0 ? |"
            sep += "|---|---|---|"
        if args.with_run1:
            hdr += " Run1 | Run1 dans l'intervalle ? |"
            sep += "|---|---|"
        lines.append(hdr)
        lines.append(sep)
        for row in stats_rows:
            cells = [str(row["values"].get(t, "—")) for t in runs]
            line = (f"| {row['metric']} | " + " | ".join(cells)
                    + f" | {row['mean']:.3f} | {row['pstdev']:.3f} | {row['min']:.3f}–{row['max']:.3f} |")
            if args.baseline_temp0 and "t0_mean" in row:
                w = row.get("mean_in_t0_range")
                wtxt = "—" if w is None else ("oui" if w else "**non**")
                line += f" {row['t0_mean']:.3f} | {row['t0_min']:.3f}–{row['t0_max']:.3f} | {wtxt} |"
            if args.with_run1:
                r1 = "—" if row.get("run1") is None else f"{row['run1']:.3f}"
                w = row.get("run1_in_range")
                wtxt = "—" if w is None else ("oui" if w else "**non**")
                line += f" {r1} | {wtxt} |"
            lines.append(line)
        lines.append("")
        lat_txt = ", ".join(f"{t} : {v['avg_s']} s/item" for t, v in lats.items())
        lines.append(f"Latences : {lat_txt}")
        if stab is not None:
            s = f"Stabilité inter-runs (similarité texte, 16 items) : **{stab:.1%}**"
            if stab_cb is not None:
                s += f" — cases ciblées : {stab_cb:.1%}"
            lines.append(s)
        lines.append("")

    (RESULTS / f"{args.out}.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (RESULTS / f"{args.out}_report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\n[written] {RESULTS / (args.out + '.json')} et {RESULTS / (args.out + '_report.md')}")


if __name__ == "__main__":
    main()