# Comparaison OCR 3 modèles — dataset « OCR-TO SEND » (2026-12-09)

**Modèles comparés** (mêmes items, mêmes GT, même scorer `score.py`) :
1. `lightonai/LightOnOCR-3-4B` — local, GB10, bf16, cuda:0, sampling t=0.2/top_p=0.9/repetition_penalty=1.1, prompt vide (seul mode conforme à sa carte modèle), resize 2048 px. Sorties : `raw/` (board = réutilisation du test du 09/12, image md5-identique).
2. `ai-vision` — gateway `api-llm-custom.ailab.infocepo.com`, temperature=0, max_tokens=8192, prompt générique de transcription. Sorties : `raw_ai_vision/`.
3. `ai-thinking` — même gateway, mêmes paramètres. Sorties : `raw_ai_thinking/`.

⚠️ `ai-vision`/`ai-thinking` sont des alias du gateway : le modèle sous-jacent n'est pas exposé par `/v1/models`.

## Scores

| Catégorie | LightOnOCR-3-4B | ai-vision | ai-thinking |
|---|---|---|---|
| requête judiciaire (F1 moyen, 4 pages) | **0.986** | 0.984 | 0.975 |
| PDF natif (F1 moyen, 3/25 pages) | 0.859 | **0.901** | 0.900 |
| tableau — références (rappel) | 9/10 | **10/10** | 8/10 |
| tableau — montants (rappel) | **40/40** | 39/40 | 39/40 |
| board — couverture post-its | 35/41 (85 %) | **40/41 (98 %)** | **40/41 (98 %)** |
| board — F1 tokens | 0.585 | 0.691 | **0.726** |
| form — rappel membres GT | 8/11 (73 %) | 8/11 (73 %) | 8/11 (73 %) |
| checked_box — prompt générique | 6/20 (30 %), 100 % sur états rendus | 0/20 (0 %) | 0/20 (0 %) |
| checked_box — **prompt ciblé** (état demandé) | n/a (carte modèle : prompt vide ou grounding uniquement) | **14/20 (70 %)**, 0 non rendu | 13/20 (65 %), 3 non rendus |
| Latence moyenne / item | ~28 s (+ ~60 s chargement modèle) | **10.8 s** | 12.3 s |
| Débit | ~17 tok/s (local) | 8 401 tok / 172 s | 11 327 tok / 197 s |

Données brutes : `comparison.json`, `checkbox_targeted.json`, `raw_ai_vision*/`, `raw_ai_thinking*/`, logs dans `*.meta.json`.

## Constats vérifiés

- **Documents dactylographiés** : les 3 modèles sont excellents (F1 0.97-1.00 sur requête). Écart léger du PDF natif en faveur des modèles gateway (0.90 vs 0.86).
- **Tableau blanc / photo dense** : net avantage modèles gateway (couverture 98 % vs 85 % ; seul « Implémentation langFuse » manqué par les 2 — artefact de tokenisation `langFuse` vs `lang Fuse` ; LightOnOCR manque 6 items : langFuse, MyMirai/« MyMina », docs intégrés, pip d'intégration, champions métier, ligne DB longue).
- **Cases à cocher** : LightOnOCR est structurellement désavantagé — sa carte modèle n'accepte que prompt vide ou « grounding », impossible de demander l'état des cases. Les modèles gateway rendent 0 % avec un prompt générique mais 65-70 % avec un prompt ciblé. `ai-thinking` lit la section du sticker à l'envers que LightOnOCR avait entièrement omise (image 3 : 4/4). `ai-vision` rend tous les états (0 non rendu) mais sur-marque « Défaut d'accès » (faux positifs).
- **Noms manuscrits (form)** : les 3 modèles manquent les mêmes noms ambigus (TROUILLEUR/TROUILLER, BERREE, GAUVRIT/GAUVRIIT). Le GT lui-même est douteux : les modèles lisent « BERRÉE Michèle » (confirmé par vision) là où le GT annoté « BERREE Hugues » — le 73 % est partiellement un artefact GT, pas une différence de modèle.
- **Références du borderereau** : `ai-vision` 10/10 (meilleur), LightOnOCR 9/10 (1 digit : `…082119`→`…002119`), `ai-thinking` 8/10. Montants : LightOnOCR seul à 40/40.

## Aide à la décision

- **`ai-vision`** : meilleur choix global sur ce dataset — meilleurs scores board et références, cases cochées à 70 % avec prompt ciblé, le plus rapide (10.8 s/item), pas de chargement de modèle.
- **`ai-thinking`** : très proche, meilleur F1 board (0.726), réussit l'image 3 (sticker à l'envers) que les autres ratent ; moins régulier sur les cases (3 états non rendus).
- **`LightOnOCR-3-4B`** : compétitif et excellent sur documents dactylographiés et montants (40/40), mais désavantagé structurellement sur les cases à cocher (pas de prompt), plus lent par item, et exige un slot GPU dédié + pré-rotation des scans à plat.
- **Échantillon** : 16 items, GT checked_box identiques sur 4 images/5 — comparisons à confirmer sur un dataset plus large avant engagement définitif.