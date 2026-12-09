#!/usr/bin/env python3
"""Scoring des sorties OCR (eval/results/raw/) contre les GT du dataset.

Métriques par catégorie :
- checked_box : exactitude des 4 booléens par image (heuristique de parsing des cases cochées)
- form        : rappel des membres GT (nom normalisé présent dans la sortie OCR)
- table       : rappel des références GT + présence des montants
- board       : couverture des post-its GT (recette de recouvrement de tokens, doublon du 09/12 réutilisé)
- layout_analysis / layout_analysis_pdf : similarité de tokens (F1) OCR vs GT texte

Sorties : eval/results/results.json + eval/results/report.md
"""
from __future__ import annotations

import difflib
import json
import re
import unicodedata
from pathlib import Path

EVAL = Path(__file__).resolve().parent
DATASET = EVAL / "dataset"
RAW = EVAL / "results" / "raw"
RESULTS = EVAL / "results"


def normalize(text: str) -> str:
    """NFKD, minuscules, sans accents, ponctuation réduite, espaces collapsés."""
    t = unicodedata.normalize("NFKD", text)
    t = "".join(c for c in t if not unicodedata.combining(c))
    t = t.lower()
    t = re.sub(r"[«»“”\"'‘’]", " ", t)
    t = re.sub(r"[^a-z0-9,.%]+", " ", t)
    t = re.sub(r"\s+", " ", t)
    return t.strip()


def tokens(text: str) -> list[str]:
    return normalize(text).split()


def token_f1(a: str, b: str) -> tuple[float, float, float]:
    """F1 de recouvrement de tokens (précision, rappel, F1) entre deux textes."""
    ta, tb = tokens(a), tokens(b)
    if not ta or not tb:
        return 0.0, 0.0, 0.0
    set_a, set_b = set(ta), set(tb)
    common = set_a & set_b
    # pondération par frequency pour être un peu plus strict
    from collections import Counter
    ca, cb = Counter(ta), Counter(tb)
    common_w = sum(min(ca[t], cb[t]) for t in common)
    p = common_w / len(ta)
    r = common_w / len(tb)
    f = 2 * p * r / (p + r) if (p + r) else 0.0
    return round(p, 4), round(r, 4), round(f, 4)


CHECKED_PAT = re.compile(r"(☑|☒|✓|✔|\[x\]|\(x\)|\bx\b)", re.IGNORECASE)
UNCHECKED_PAT = re.compile(r"(☐|\[ \]|\( \)|\bo\b)", re.IGNORECASE)


def checkbox_state(text: str, label: str) -> bool | None:
    """Devine si une case est cochée : marqueur cherché SUR LA LINE du label
    uniquement (fenêtre trop large = risque de capter le marqueur de l'item
    suivant). Retourne None si aucun marqueur sur la ligne (état non rendu)."""
    words = [re.escape(w) for w in re.split(r"\s+", label.strip()) if w]
    if not words:
        return None
    pattern = re.compile(r"\s+".join(words), re.IGNORECASE)
    for line in text.splitlines():
        m = pattern.search(line)
        if not m:
            # essai avec les 3 premiers mots significatifs
            short = re.compile(r"\s+".join(words[:3]), re.IGNORECASE)
            m = short.search(line)
            if not m:
                continue
        # marqueur sur la même ligne, avant ou après le label
        line_window = line
        has_checked = bool(CHECKED_PAT.search(line_window))
        has_unchecked = bool(UNCHECKED_PAT.search(line_window))
        if has_checked and not has_unchecked:
            return True
        if has_unchecked and not has_checked:
            return False
        if has_checked and has_unchecked:
            # les deux symboles sur la ligne : celui le plus proche du label gagne
            before = line_window[:m.start()]
            after = line_window[m.end():]
            checked_before = bool(CHECKED_PAT.search(before))
            unchecked_before = bool(UNCHECKED_PAT.search(before))
            if unchecked_before or (checked_before and not CHECKED_PAT.search(after)):
                return False
            return True
        return None  # label trouvé, aucun marqueur sur la ligne → état non rendu
    return None


def score_checked_box() -> dict:
    per_image = []
    total = correct = unknown = parsed = 0
    for n in range(1, 6):
        raw_gt = (DATASET / "checked_box" / f"{n}.json").read_text(encoding="utf-8")
        # GT avec virgule trailing (JSON invalide strict) → nettoyage tolérant
        try:
            gt_obj = json.loads(raw_gt)
        except json.JSONDecodeError:
            gt_obj = json.loads(re.sub(r",\s*([}\]])", r"\1", raw_gt))
        out = (RAW / "checked_box" / f"{n}.md")
        ocr = out.read_text(encoding="utf-8") if out.exists() else ""
        row = {}
        for label, expected in gt_obj.items():
            state = checkbox_state(ocr, label)
            total += 1
            if state is None:
                unknown += 1
                row[label] = {"expected": expected, "found": None}
            else:
                parsed += 1
                if state == expected:
                    correct += 1
                row[label] = {"expected": expected, "found": state}
        per_image.append({"image": n, "checkboxes": row})
    return {
        "metric": "exactitude booléennes (4 par image × 5)",
        "accuracy": round(correct / total, 4) if total else None,
        "accuracy_parsed": round(correct / parsed, 4) if parsed else None,
        "correct": correct, "total": total, "parsed": parsed, "unparsed": unknown,
        "per_image": per_image,
    }


def load_form_gt(path: Path) -> dict:
    """GT form : deux formats observés — liste d'un dictionnaire, ou dictionnaire
    avec clé 'association'. Virgules trailing tolérées."""
    raw = path.read_text(encoding="utf-8")
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        obj = json.loads(re.sub(r",\s*([}\]])", r"\1", raw))
    if isinstance(obj, list):
        obj = obj[0] if obj else {}
    if isinstance(obj, dict) and isinstance(obj.get("association"), dict):
        obj = obj["association"]
    return obj if isinstance(obj, dict) else {}


def score_form() -> dict:
    per_file = []
    total_members = found_members = 0
    for jpath in sorted((DATASET / "form").glob("*.json")):
        gt = load_form_gt(jpath)
        stem = jpath.stem
        out = RAW / "form" / f"{stem}.md"
        ocr = out.read_text(encoding="utf-8") if out.exists() else ""
        norm_ocr = normalize(ocr)
        members = gt.get("membres", []) if isinstance(gt.get("membres"), list) else []
        rows = []
        for m in members:
            nom = (m.get("nom") or "").strip()
            if not nom or nom.isspace():
                continue
            total_members += 1
            # vérifier nom (tokens) + fonction + extrait d'adresse
            nom_tokens = [t for t in normalize(nom).split() if len(t) > 2]
            nom_hit = all(t in norm_ocr for t in nom_tokens) if nom_tokens else False
            fonction = normalize(m.get("fonction") or "")
            fon_hit = (fonction.split()[0] in norm_ocr) if fonction else True
            addr = normalize(m.get("adresse") or "")
            addr_tokens = [t for t in addr.split() if len(t) > 3][:3]
            addr_hit = (not addr_tokens) or all(t in norm_ocr for t in addr_tokens)
            if nom_hit:
                found_members += 1
            rows.append({"nom": nom, "nom_trouvé": nom_hit, "fonction_trouvée": fon_hit,
                         "adresse_trouvée": addr_hit})
        per_file.append({"file": stem, "membres": rows})
    return {
        "metric": "rappel des membres GT (nom complet présent dans la sortie OCR)",
        "recall": round(found_members / total_members, 4) if total_members else None,
        "found": found_members, "total": total_members,
        "per_file": per_file,
    }


def score_table() -> dict:
    gt_csv = (DATASET / "table" / "tableau.csv").read_text(encoding="utf-8")
    out = RAW / "table" / "tableau.md"
    ocr = out.read_text(encoding="utf-8") if out.exists() else ""
    norm_ocr = normalize(ocr).replace(",", ".")
    lines = [l for l in gt_csv.splitlines() if l.strip()]
    header = lines[0]
    data_rows = [l for l in lines[1:] if re.match(r"^\d{9}", l.split(",")[0].strip())]
    refs_found = 0
    amounts_total = amounts_found = 0
    per_row = []
    for row in data_rows:
        # parsing CSV simple (guillemets)
        import csv as _csv
        fields = next(_csv.reader([row]))
        ref = fields[0].strip().rstrip("*").strip()
        ref_hit = ref.replace(" ", "") in norm_ocr.replace(" ", "")
        refs_found += int(ref_hit)
        row_amounts = []
        for f in fields[6:10]:
            f2 = f.strip().strip('"').replace("I ", "").replace(",", ".")
            if re.match(r"^\d+([.,]\d+)?$", f2):
                amounts_total += 1
                # montant présent dans la sortie OCR (normalisé) ?
                amt_hit = f2 in norm_ocr or f2.rstrip("0").rstrip(".") in norm_ocr
                amounts_found += int(amt_hit)
                row_amounts.append({"attendu": f2, "trouvé": amt_hit})
        per_row.append({"reference": ref, "reference_trouvée": ref_hit, "montants": row_amounts})
    return {
        "metric": "rappel références + montants du borderereau",
        "refs_recall": round(refs_found / len(data_rows), 4) if data_rows else None,
        "refs_found": refs_found, "refs_total": len(data_rows),
        "amounts_recall": round(amounts_found / amounts_total, 4) if amounts_total else None,
        "amounts_found": amounts_found, "amounts_total": amounts_total,
        "per_row": per_row,
    }


def score_board() -> dict:
    gt = (DATASET / "board" / "PaperBoard.md").read_text(encoding="utf-8")
    out = RAW / "board" / "PaperBoard.md"
    ocr = out.read_text(encoding="utf-8") if out.exists() else ""
    p, r, f = token_f1(ocr, gt)
    # couverture des post-its GT : chaque ligne de tableau GT
    postits = [l.strip("| ").strip() for l in gt.splitlines()
               if l.strip().startswith("|") and not re.match(r"^\|[\s|-]+\|$", l.strip())
               and "Post-it" not in l and "couleur" not in l.lower()]
    postits = [x for x in postits if x]
    norm_ocr = normalize(ocr)
    found = 0
    missing = []
    for pt in postits:
        # retirer la couleur en fin de ligne
        pt_clean = re.sub(r"\|\s*(jaune|orange|vert|rose|bleu)\s*$", "", pt, flags=re.IGNORECASE).strip("| ")
        pt_norm = normalize(pt_clean)
        pt_words = [t for t in pt_norm.split() if len(t) > 3]
        if pt_words and sum(t in norm_ocr for t in pt_words) >= max(1, len(pt_words) // 2):
            found += 1
        else:
            missing.append(pt_clean)
    return {
        "metric": "couverture post-its GT + F1 tokens OCR vs GT",
        "postits_found": found, "postits_total": len(postits),
        "coverage": round(found / len(postits), 4) if postits else None,
        "token_f1": f, "precision": p, "recall": r,
        "postits_manquants": missing,
        "provenance": "doublon exact du test du 09/12/2026 — sortie réutilisée, inférence non rejouée",
    }


def score_text_items(category: str, gt_suffix: str, ocr_dir: str) -> dict:
    """Similarité token-F1 OCR vs GT .md.
    category : sous-chemin du GT dans dataset/ ; ocr_dir : sous-chemin des sorties dans raw/."""
    per_item = []
    f1s = []
    for gp in sorted((DATASET / category).glob(f"*{gt_suffix}")):
        stem = gp.stem
        out = RAW / ocr_dir / f"{stem}.md"
        ocr = out.read_text(encoding="utf-8") if out.exists() else ""
        gt = gp.read_text(encoding="utf-8")
        p, r, f = token_f1(ocr, gt)
        f1s.append(f)
        per_item.append({"item": stem, "precision": p, "recall": r, "f1": f})
    return {
        "metric": "similarité de tokens (F1) OCR vs transcription GT",
        "mean_f1": round(sum(f1s) / len(f1s), 4) if f1s else None,
        "per_item": per_item,
    }


def score_pdf_sample() -> dict:
    """OCR des 3 pages échantillonnées vs couche texte du PDF."""
    import pypdfium2 as pdfium
    pdf_path = DATASET / "layout_analysis" / "250613_PGTA11-A87_Part1_organisation_sans_annuaire_v3.pdf"
    pdf = pdfium.PdfDocument(pdf_path)
    per_item = []
    f1s = []
    for p in [0, 12, 24]:
        stem = f"pdf_p{p + 1:02d}"
        out = RAW / "layout_analysis_pdf" / f"{stem}.md"
        ocr = out.read_text(encoding="utf-8") if out.exists() else ""
        gt = pdf[p].get_textpage().get_text_range()
        prec, rec, f = token_f1(ocr, gt)
        f1s.append(f)
        per_item.append({"page": p + 1, "precision": prec, "recall": rec, "f1": f})
    return {
        "metric": "similarité de tokens (F1) OCR vs couche texte — échantillon 3 pages / 25",
        "mean_f1": round(sum(f1s) / len(f1s), 4) if f1s else None,
        "per_item": per_item,
    }


def main() -> None:
    results = {
        "checked_box": score_checked_box(),
        "form": score_form(),
        "table": score_table(),
        "board": score_board(),
        "layout_analysis_requete": score_text_items("layout_analysis/requete", ".md", "layout_analysis"),
        "layout_analysis_pdf": score_pdf_sample(),
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    # rapport markdown
    lines = ["# Rapport d'évaluation — LightOnOCR-3-4B sur dataset « OCR-TO SEND »", ""]
    lines.append(f"**Date :** 2026-12-09 · **Modèle :** `lightonai/LightOnOCR-3-4B` "
                 f"(bf16, cuda:0, sampling t=0.2/top_p=0.9/repetition_penalty=1.1)")
    lines.append("")
    lines.append("| Catégorie | Métrique | Score |")
    lines.append("|---|---|---|")
    cb = results["checked_box"]
    lines.append(f"| checked_box (5 images) | exactitude booléennes | "
                 f"{cb['accuracy']:.0%} ({cb['correct']}/{cb['total']}) — "
                 f"{cb['accuracy_parsed']:.0%} sur les {cb['parsed']} états rendus "
                 f"({cb['unparsed']} non rendus) |")
    fm = results["form"]
    lines.append(f"| form (2 docs) | rappel membres GT | {fm['recall']:.0%} "
                 f"({fm['found']}/{fm['total']}) |")
    tb = results["table"]
    lines.append(f"| table (borderereau) | rappel références | {tb['refs_recall']:.0%} "
                 f"({tb['refs_found']}/{tb['refs_total']}) |")
    lines.append(f"| table | rappel montants | {tb['amounts_recall']:.0%} "
                 f"({tb['amounts_found']}/{tb['amounts_total']}) |")
    bd = results["board"]
    lines.append(f"| board (doublon 09/12) | couverture post-its | {bd['coverage']:.0%} "
                 f"({bd['postits_found']}/{bd['postits_total']}) · F1 tokens {bd['token_f1']} |")
    rq = results["layout_analysis_requete"]
    lines.append(f"| layout_analysis requete (4 pages) | F1 tokens moyen | {rq['mean_f1']} |")
    pf = results["layout_analysis_pdf"]
    lines.append(f"| layout_analysis PDF (3/25 pages) | F1 tokens moyen | {pf['mean_f1']} |")
    lines.append("")
    lines.append("## Doublons")
    lines.append("- `board/PaperBoard.jpg` = photo Kanban testée le 09/12/2026 (md5 identique) : "
                 "sortie OCR réutilisée, inférence non rejouée.")
    lines.append("- GT `checked_box` 1/2/4/5 identiques (2 GT distincts pour 5 images).")
    lines.append("")
    lines.append("## Constats vérifiés (lecture manuelle des sorties brutes)")
    lines.append("- **checked_box** : les états des cases ne sont rendus que sur les images 4 et 5 "
                 "(marqueurs `[x]`/`[ ]`) ; sur les images 1-3 les raisons sont transcrites en texte "
                 "brut sans état. Image 3 : la section « Restitution de l'information à l'expéditeur » "
                 "est absente de la transcription — le sticker était à l'envers dans le scan "
                 "(vérification vision : la section existe bien, « Pli avisé et non réclamé » cochée, "
                 "conforme au GT). Image 4 : 4/4 états corrects. Image 5 : libellés dégradés "
                 "(« PII » au lieu de « Pli »). **Conclusion : les coches manuscrites sont peu fiables "
                 "en mode transcription.**")
    lines.append("- **form** : les oublis portent sur des noms manuscrits ambigus — GT « TROUILLEUR » "
                 "vs OCR « TROUILLER » ; GT « BERREE Hugues » vs OCR « BERRÉE [prénom illisible] ». "
                 "L'annotation GT elle-même est incertaine sur ces champs (lecture vision différente).")
    lines.append("- **table** : une seule erreur de référence, digit : GT `011165082119` → OCR "
                 "`011165002119` (08→00). Les 40 montants sont tous retrouvés.")
    lines.append("- **board** : 6 post-its manqués, cohérents avec les faiblesses déjà identifiées "
                 "le 09/12 (langFuse, MyMirai/« MyMina », « docs intégrés », « pip d'intégration », "
                 "« champions métier », ligne DB longue). Le F1 tokens (0.58) est pénalisé par le "
                 "format : GT = tableaux avec colonne couleur, OCR = listes sans couleur.")
    lines.append("- **requete** : F1 0.97-1.00 sur documents judiciaires dactylographiés — excellent.")
    lines.append("- **PDF natif** : F1 0.81-0.90 ; l'écart de précision vient des en-têtes/pieds de "
                 "page courants et du formatage Markdown ajouté par le modèle.")
    lines.append("")
    lines.append("## Détails")
    lines.append("")
    lines.append("### checked_box — par image")
    for img in cb["per_image"]:
        states = {k: v["found"] for k, v in img["checkboxes"].items()}
        lines.append(f"- image {img['image']} : {json.dumps(states, ensure_ascii=False)}")
    lines.append("")
    lines.append("### form — membres")
    for f_ in fm["per_file"]:
        for m in f_["membres"]:
            mark = "✓" if m["nom_trouvé"] else "✗"
            lines.append(f"- {f_['file']} : {mark} {m['nom']} "
                         f"(fonction {'✓' if m['fonction_trouvée'] else '✗'}, "
                         f"adresse {'✓' if m['adresse_trouvée'] else '✗'})")
    lines.append("")
    lines.append("### table — lignes")
    for row in tb["per_row"]:
        mark = "✓" if row["reference_trouvée"] else "✗"
        amts = ", ".join(f"{a['attendu']}{'✓' if a['trouvé'] else '✗'}" for a in row["montants"])
        lines.append(f"- {mark} {row['reference']} : montants {amts}")
    lines.append("")
    lines.append("### board — post-its manquants")
    for m in bd["postits_manquants"]:
        lines.append(f"- ✗ {m}")
    if not bd["postits_manquants"]:
        lines.append("- (aucun)")
    lines.append("")
    lines.append("### layout_analysis — par page")
    for it in rq["per_item"]:
        lines.append(f"- requete/{it['item']} : P={it['precision']} R={it['recall']} F1={it['f1']}")
    for it in pf["per_item"]:
        lines.append(f"- pdf page {it['page']} : P={it['precision']} R={it['recall']} F1={it['f1']}")
    (RESULTS / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    summary = {
        "checked_box_accuracy": cb["accuracy"],
        "checked_box_unparsed": cb["unparsed"],
        "form_members_recall": fm["recall"],
        "table_refs_recall": tb["refs_recall"],
        "table_amounts_recall": tb["amounts_recall"],
        "board_postits_coverage": bd["coverage"],
        "board_token_f1": bd["token_f1"],
        "requete_mean_f1": rq["mean_f1"],
        "pdf_mean_f1": pf["mean_f1"],
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\n[written] {RESULTS / 'results.json'} et {RESULTS / 'report.md'}")


if __name__ == "__main__":
    main()