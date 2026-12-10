#!/usr/bin/env python3
"""Agrège les runs de retest gateway (run2..run5, post-changement) :
- statistiques par métrique (moyenne, écart-type, min-max) et position du run1 (pré-changement)
- latences par run (depuis les .meta.json)
- stabilité inter-runs des sorties (similarité texte moyenne, items communs)
Sorties : results/series.json + results/series_report.md + résumé stdout.
Run1 (pré-changement) lu depuis les sauvegardes scratch (comparison_run1.json, checkbox_run1.json).
"""
from __future__ import annotations

import difflib
import json
import statistics
import sys
from pathlib import Path

EVAL = Path(__file__).resolve().parent
RESULTS = EVAL / "results"
SCRATCH = Path.home() / ".hermes" / "cache" / "scratch"

MODELS = ["ai-vision", "ai-thinking"]
# run -> (fichier comparison, suffixe dirs raw)
POST_RUNS = [
    ("run2", "comparison.json", ""),
    ("run3", "comparison_run3.json", "_run3"),
    ("run4", "comparison_run4.json", "_run4"),
    ("run5", "comparison_run5.json", "_run5"),
]
CHECKBOX_FILES = {"run2": "checkbox_targeted.json"}
for r in ("run3", "run4", "run5"):
    CHECKBOX_FILES[r] = f"checkbox_targeted_{r}.json"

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


def run1_checkbox(model: str):
    d = load_json(SCRATCH / "checkbox_run1.json")
    return d.get(model) if d else None


def latency_stats(raw_root: Path) -> tuple[float, float, int]:
    ts = []
    for f in raw_root.glob("*/*.meta.json"):
        m = load_json(f)
        if m and m.get("seconds"):
            ts.append(m["seconds"])
    if not ts:
        return 0.0, 0.0, 0
    return sum(ts) / len(ts), sum(ts), len(ts)


def stability(model_slug: str, dirs: list[Path]) -> float | None:
    """Similarité moyenne entre runs consécutifs sur les items communs."""
    if len(dirs) < 2:
        return None
    ratios = []
    for a, b in zip(dirs, dirs[1:]):
        if not a.exists() or not b.exists():
            continue
        fa = {p.name: p.read_text(encoding="utf-8", errors="replace") for p in a.rglob("*.md")}
        fb = {p.name: p.read_text(encoding="utf-8", errors="replace") for p in b.rglob("*.md")}
        common = sorted(set(fa) & set(fb))
        for k in common:
            ratios.append(difflib.SequenceMatcher(None, fa[k], fb[k]).ratio())
    return sum(ratios) / len(ratios) if ratios else None


def main() -> None:
    run1_comp = load_json(SCRATCH / "comparison_run1.json") or {}
    comp = {}   # run -> json
    cbs = {}    # run -> json
    for rname, fname, _ in POST_RUNS:
        d = load_json(RESULTS / fname)
        if d:
            comp[rname] = d
        cb = load_json(RESULTS / CHECKBOX_FILES[rname])
        if cb:
            cbs[rname] = {"checkboxes": cb}
    if not comp:
        print("Aucun run post-changement trouvé — abort")
        sys.exit(1)
    runs = [r for r, _, _ in POST_RUNS if r in comp]

    report: dict = {"runs_post_changement": runs, "modeles": {}}
    lines = [f"# Série de runs gateway — variance et position du run1 (pré-changement)",
             "", f"Runs post-changement analysés : {', '.join(runs)}"
             + (f" (+ n={len(runs)})" if len(runs) >= 3 else " (n insuffisant si <3)"), ""]

    for model in MODELS:
        slug = model.replace("-", "_")
        stats_rows = []
        for label, kind, fn, *rest in METRICS:
            pairs, r1val = [], None
            for rname in runs:
                src = cbs.get(rname) if kind == "cb" else comp.get(rname)
                if src is None:
                    continue
                try:
                    v = fn(src, model)
                    if v is not None:
                        pairs.append((rname, float(v)))
                except Exception:  # noqa: BLE001
                    pass
            vals = [v for _, v in pairs]
            if kind == "cb":
                r1cb = run1_checkbox(model)
                r1val = r1cb.get(rest[0]) if r1cb else None
            elif run1_comp:
                try:
                    r1val = float(fn(run1_comp, model))
                except Exception:  # noqa: BLE001
                    r1val = None
            if not vals:
                continue
            mean = statistics.fmean(vals)
            sd = statistics.pstdev(vals) if len(vals) > 1 else 0.0
            lo, hi = min(vals), max(vals)
            within = None
            if r1val is not None:
                within = lo - 1e-9 <= r1val <= hi + 1e-9
            stats_rows.append({"metric": label, "values": dict(pairs),
                               "mean": round(mean, 4), "pstdev": round(sd, 4),
                               "min": lo, "max": hi, "run1": r1val,
                               "run1_in_range": within})
        # latences
        lats = {}
        for rname, _, suf in POST_RUNS:
            root = RESULTS / f"raw_{slug}{suf}"
            if root.exists():
                avg, total, n = latency_stats(root)
                if n:
                    lats[rname] = {"avg_s": round(avg, 1), "total_s": round(total), "items": n}
        # stabilité inter-runs
        raw_dirs = [RESULTS / f"raw_{slug}{suf}" for _, _, suf in POST_RUNS]
        raw_dirs = [d for _, _, d in zip(runs, [1]*len(runs), raw_dirs) if d.exists()]
        raw_dirs = []
        for rname, _, suf in POST_RUNS:
            if rname in runs:
                d = RESULTS / f"raw_{slug}{suf}"
                if d.exists():
                    raw_dirs.append(d)
        stab = stability(slug, raw_dirs)
        cb_dirs = []
        for rname in runs:
            d = RESULTS / f"raw_{slug}_cb{'' if rname == 'run2' else '_' + rname}"
            if d.exists():
                cb_dirs.append(d)
        stab_cb = stability(slug + "_cb", cb_dirs)
        report["modeles"][model] = {"metrics": stats_rows, "latences": lats,
                                    "stabilite_inter_runs": stab, "stabilite_cb": stab_cb}
        # markdown
        lines.append(f"## {model}")
        lines.append("")
        lines.append("| Métrique | " + " | ".join(runs) + " | Moyenne | σ | Min–Max | Run1 (pré-chg.) | Run1 dans l'intervalle ? |")
        lines.append("|---" * (len(runs) + 7) + "|")
        for row in stats_rows:
            cells = [f"{row['values'].get(rn, '—')}" for rn in runs]
            r1 = "—" if row["run1"] is None else f"{row['run1']:.3f}"
            w = row["run1_in_range"]
            wtxt = "—" if w is None else ("oui" if w else "**non**")
            lines.append(f"| {row['metric']} | " + " | ".join(str(c) for c in cells)
                         + f" | {row['mean']:.3f} | {row['pstdev']:.3f} | {row['min']:.3f}–{row['max']:.3f} | {r1} | {wtxt} |")
        lines.append("")
        lat_txt = ", ".join(f"{rn} : {v['avg_s']} s/item ({v['items']} items)" for rn, v in lats.items())
        lines.append(f"Latences : {lat_txt}")
        if stab is not None:
            lines.append(f"Stabilité inter-runs (similarité texte moyenne, 16 items) : **{stab:.1%}**"
                         + (f" — cases à cocher ciblées : {stab_cb:.1%}" if stab_cb is not None else ""))
        lines.append("")

    (RESULTS / "series.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (RESULTS / "series_report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\n[written] {RESULTS/'series.json'} et {RESULTS/'series_report.md'}")


if __name__ == "__main__":
    main()