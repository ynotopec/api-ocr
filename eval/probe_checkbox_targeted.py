#!/usr/bin/env python3
"""Retest checked_box avec prompt ciblé (état des cases demandé explicitement)
pour ai-vision et ai-thinking, puis scoring avec la fonction checkbox_state de score.py.
LightOnOCR est exclu : sa carte modèle n'accepte que prompt vide ou 'grounding'."""
import base64
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

EVAL = Path(__file__).resolve().parent
RESULTS = EVAL / "results"

TAG = ""
if "--tag" in sys.argv:
    TAG = sys.argv[sys.argv.index("--tag") + 1]
SUF = f"_{TAG}" if TAG else ""

cfg = Path.home() / ".hermes" / "config.yaml"
text = cfg.read_text(encoding="utf-8")
key = re.search(r"api_key:\s*(\S+)", text).group(1).strip("'\"")
base = re.search(r"base_url:\s*(\S+)", text).group(1).strip("'\"").rstrip("/")

PROMPT = ("Dans la section « Restitution de l'information à l'expéditeur », liste les 4 motifs "
          "de non-distribution avec leur état : [x] si la case est cochée, [ ] si elle ne l'est pas. "
          "Réponds uniquement par les 4 lignes.")

sys.path.insert(0, str(EVAL))
import score as S  # noqa: E402

summary = {}
for model in ("ai-vision", "ai-thinking"):
    total = correct = parsed = 0
    per_image = []
    for n in range(1, 6):
        p = EVAL / "dataset" / "checked_box" / f"{n}.png"
        gt_obj = json.loads(re.sub(r",\s*([}\]])", r"\1",
                                   (EVAL / "dataset" / "checked_box" / f"{n}.json").read_text()))
        body = {"model": model, "messages": [{"role": "user", "content": [
            {"type": "text", "text": PROMPT},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{base64.b64encode(p.read_bytes()).decode()}"}},
        ]}], "max_tokens": 400}
        if "--no-temp" not in sys.argv:
            body["temperature"] = 0
        req = urllib.request.Request(f"{base}/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=180) as r:
            d = json.load(r)
        dt = time.perf_counter() - t0
        content = d["choices"][0]["message"].get("content") or ""
        if isinstance(content, list):
            content = "".join(x.get("text", "") for x in content if isinstance(x, dict))
        out_dir = RESULTS / f"raw_{model.replace('-', '_')}_cb{SUF}"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"{n}.md").write_text(content, encoding="utf-8")
        row = {}
        for label, expected in gt_obj.items():
            state = S.checkbox_state(content, label)
            total += 1
            if state is None:
                row[label] = {"expected": expected, "found": None}
            else:
                parsed += 1
                if state == expected:
                    correct += 1
                row[label] = {"expected": expected, "found": state}
        per_image.append({"image": n, "seconds": round(dt, 1), "checkboxes": row})
        print(f"[{model}] image {n}: {round(dt,1)}s — "
              f"{sum(1 for v in row.values() if v['found'] == v['expected'])}/4 correct, "
              f"{sum(1 for v in row.values() if v['found'] is None)} non rendus", flush=True)
    summary[model] = {
        "accuracy": round(correct / total, 4), "correct": correct, "total": total,
        "parsed": parsed, "unparsed": total - parsed, "per_image": per_image,
    }

(RESULTS / f"checkbox_targeted{SUF}.json").write_text(
    json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
print("\n=== résumé prompt ciblé ===")
for m, s in summary.items():
    print(f"{m}: {s['accuracy']:.0%} ({s['correct']}/{s['total']}), "
          f"{s['unparsed']} états non rendus")