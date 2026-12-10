# Dataset d'évaluation OCR

Dataset fourni le 2026-12-09 (« OCR-TO SEND »), organisé par catégorie. Chaque item
associé de son ground truth (GT) quand il en existe un.

## Contenu

| Catégorie | Items | GT | Format GT |
|---|---|---|---|
| `table/` | 1 image (`tableau.png`, borderereau d'amendes) | `tableau.csv` | CSV 10 colonnes |
| `board/` | 1 photo (`PaperBoard.jpg`, mur Kanban) | `PaperBoard.md` | Markdown (post-its + couleurs) |
| `form/` | 2 images | `.json` pairés | JSON (membres d'association) |
| `checked_box/` | 5 images (avis de non-distribution La Poste) | `.json` pairés | JSON (4 booléens) |
| `layout_analysis/requete/` | 4 pages (requête TA Orléans) | `.md` pairés | Markdown (transcription) |
| `layout_analysis/` | 1 PDF natif 25 p. (Plan de gestion de trafic A11-A87, couche texte présente) | couche texte intégrée | — |

## Doublons constatés (audit 2026-12-09)

1. **`board/PaperBoard.jpg` est identique (md5 `f79bbe62e90aaf3a557a0af6032d4b54`) à la
   photo Kanban `20260128_182450.jpg` déjà testée le 2026-12-09** (cf.
   `~/work/lightonocr-test/dec2026/`). L'inférence n'est pas rejouée : la sortie OCR du
   09/12 est réutilisée et scorée contre le nouveau GT `PaperBoard.md`.
2. **GT redondants dans `checked_box/`** : les JSON 1, 2, 4 et 5 sont identiques
   (md5 `8ab405b8…`) — 4 images distinctes partagent la même réponse attendue
   (« Destinataire inconnu à l'addresse » = true, les 3 autres = false). Le JSON 3
   est différent (« Pli avisé et non réclamé » = true). Les 5 images sont distinctes
   (md5 uniques) : elles restent évaluées individuellement, mais la diversité effective
   des GT n'est que de 2.
3. Aucun doublon interne d'image dans le dataset (13 md5 uniques).
4. Les PNG `layout_analysis/requete/` ne sont **pas** des pages du PDF
   (documents différents : requête judiciaire vs plan de gestion de trafic).

## GT : qualité des annotations

- `form/W442007385-LDC-1.json` : purs noms/prénoms manuscrits ambigus
  (GT « BERREE Hugues / Présidente » vs lecture vision « BERRÉE Michèle »). Le GT fait
  foi pour le scoring ; les écarts sont signalés dans le rapport.
- `checked_box/*.json` : note la faute d'orthographe « addresse » dans la clé GT
  (volontaire, conservée pour fidélité).

## Utilisation

```bash
# Inférence (nécessite le venv LightOnOCR : torch+transformers CUDA)
~/work/lightonocr-test/.venv/bin/python eval/run_inference.py

# Scoring contre les GT
~/work/lightonocr-test/.venv/bin/python eval/score.py
```

Les sorties brutes sont dans `eval/results/raw/`, le rapport dans `eval/results/report.md`.

## Comparaison 3 modèles (2026-12-09)

`eval/compare_api_models.py` compare LightOnOCR-3-4B (local) aux modèles gateway
`ai-vision` et `ai-thinking` (api-llm-custom.ailab.infocepo.com) sur les mêmes items,
les mêmes GT, le même scorer :

```bash
~/work/lightonocr-test/.venv/bin/python eval/compare_api_models.py            # complet
~/work/lightonocr-test/.venv/bin/python eval/compare_api_models.py --resume   # saute les items déjà produits
~/work/lightonocr-test/.venv/bin/python eval/compare_api_models.py --phase2-only  # re-scoring seul
```

Résultats : `eval/results/comparison_report.md` (tableau + aide à la décision),
`comparison.json`, `checkbox_targeted.json` (retest cases à cocher avec prompt ciblé),
sorties brutes dans `results/raw_ai_vision*/` et `results/raw_ai_thinking*/`
(latences et tokens dans les `.meta.json`).