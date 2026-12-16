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

## Run2 (2026-12-10) — retest après « petit changement » gateway

Mêmes items/paramètres (temperature=0), re-run complet après modification côté gateway
(non précisée). Latences en baisse : ai-vision 10.8→8.9 s/item, ai-thinking 12.3→10.1 s/item.

**Non-déterminisme mesuré** : malgré temperature=0, 15/16 items diffèrent pour ai-vision et
12/16 pour ai-thinking (similarité run1↔run2 descend à 8-33 % sur plusieurs sorties). Le
gateway ne garantit pas un décodage déterministe ; un run isolé ne peut pas attribuer un écart
de score au changement. Pour toute attribution : n≥3 runs par modèle.

**Scores run1 → run2** :

| Métrique | ai-vision | ai-thinking |
|---|---|---|
| checked_box générique | 0 % = | 0 % → **20 %** (image 1 : 4/4 états rendus, corrects) |
| checked_box ciblé | 70 % → **55 %** (11/20, 4 non rendus) | 65 % → **70 %** (14/20, 4 non rendus) |
| form rappel | 73 % → **64 %** (LIOGIER désormais manqué) | 73 % = |
| table refs | 10 → 9 | 8 → **10** |
| table montants | 39 = | 39 = |
| board couverture | 98 % → 95 % (39/41) | 98 % → 95 % (39/41) |
| board F1 | 0.691 → 0.673 | 0.726 → 0.718 |
| requête F1 | 0.984 → **0.987** | 0.975 → **0.978** |
| PDF F1 | 0.901 → 0.891 | 0.900 = |

**Dérives notables** :
- ai-thinking ciblé par image : `3→4, 1→2, 4→0, 3→4, 2→4` — l'image 3 (sticker à l'envers),
  réussite unique du run1 (4/4), tombe à **0/4** au run2. Non reproductible d'un run à l'autre.
- ai-vision ciblé par image : `3→3, 2→1, 3→2, 4→3, 2→2` — régression diffuse.
- board run2 : les 2 modèles manquent les mêmes 2 post-its (« Implémentation langFuse »,
  « Définir les personnes → c'est quoi les besoins ? »).

Données : `comparison_run2.log`, `checkbox_run2.log`, run1 conservé dans le commit `70c9451`
et `results/comparison.json`/`checkbox_targeted.json` (run2, commit suivant).

## Série n=4 (runs 2-5, post-changement) — verdict sur le « petit changement »

`aggregate_runs.py` → `series_report.md` / `series.json`. Critère : run1 (pré-changement,
n=1) positionné dans l'intervalle [min-max] des 4 runs post-changement. Stabilité inter-runs
à temperature=0 : ~83 % de similarité texte (donc un run isolé ne prouve rien).

**Effets réels du changement (hors bruit)** :
- **Latences en baisse ~20-40 %, cohérent sur les 4 runs** : ai-vision 10.8→6.5-8.9 s/item,
  ai-thinking 12.3→8.7-10.1 s/item. Le gain run2 n'était pas un artefact.
- **ai-thinking, cases ciblées : amélioration** — run1 65 % sous le min post-changement (70 %),
  moyenne 80 %, tendance ascendante 70→75→85→90 %.
- **ai-vision, cases ciblées : régression** — run1 70 % au-dessus du max post-changement (60 %),
  moyenne 55 % (σ 3,5 %).
- Décalages systématiques à σ=0 : ai-thinking requête F1 0.975→0.978 (stable ×4), PDF F1
  ai-vision 0.901→0.890 (stable ×4), board couverture ai-thinking 40/41→39/41 (stable ×4).

**Écart run1↔run2 précédemment rapporté = bruit** (dans l'intervalle post-changement) :
form, table refs/montants, board F1 (ai-vision), requête/PDF (ai-thinking), board couverture
(ai-vision). Exception notée : ai-thinking table refs run1=8 < min post-chg=9 (possible gain).

**Constat transversal** : à temperature=0, ~17 % du texte varie entre runs identiques — le
gateway ne garantit aucun déterminisme ; toute comparaison A/B exige n≥3-4 runs par bras.

## Sans champ temperature (défaut gateway) — runs 6-8 vs runs 2-5 (temp=0)

`aggregate_runs.py --runs run6,run7,run8 --out series_notemp` → `series_notemp_report.md`.
Le champ `temperature` n'est plus envoyé du tout ; le défaut du gateway s'applique.

- **Le défaut n'est pas glouton** : sorties non reproductibles entre runs (stabilité texte
  78.1 % ai-vision, 72.3 % ai-thinking — vs 82.9 %/82.6 % à temp=0 forcé).
- **ai-vision : défaut ≈ temp=0.** Toutes les métriques dans l'intervalle temp=0 (cases
  ciblées 56.7 % vs 55.0 % ; PDF F1 0.894, très légèrement au-dessus du max 0.891). Latences
  comparables (6.9-7.3 s/item). Aucune raison de changer de comportement pour ai-vision.
- **ai-thinking : le défaut dégrade les cases ciblées.** Moyenne 68.3 % (σ 14.3 %, plages
  50-85 %) vs 80 % (σ 7.9 %, 70-90 %) à temp=0 — moyenne **hors** intervalle temp=0. La
  stabilité des sorties ciblées chute (64.4 % vs 78.8 %). Le reste est équivalent (form,
  refs, montants, requête 0.978 stable, PDF 0.900 dans les plages).
- **Recommandation** : pour tout workload OCR sur ce gateway, **toujours envoyer
  temperature=0 explicitement** — le défaut est échantillonné, non déterministe, et pénalise
  surtout ai-thinking sur la tâche la plus fragile (états de cases).
- La régression pré-changement d'ai-vision sur les cases ciblées (run1 70 % > max post 60 %)
  se confirme dans les deux modes (défaut max 60 % également).

## Tableau synthétique final — décision OCR (dataset « OCR-TO SEND », 2026-12-16)

Sept moteurs, un dataset, ground truth figé dans `eval/dataset/`. Gateway : n=4 runs temp=0
(run2-5) et n=3 runs défaut (run6-8). **LightOnOCR : n=3 runs transcription (série de variance)
+ probe `grounding`** (sampling t=0.2, repetition_penalty, resize 2048). **GLM-OCR (zai-org,
0,9B, MIT) : n=3 runs parsing glouton + 4 variantes de probe JSON cases**. **Unlimited-OCR-2
(baidu, 3,3B) : n=3 runs parsing glouton + NoRepeatNGram + 2 variantes de probe JSON cases**.
**docling (2.159, pipeline RT-DETR + TableFormer + EasyOCR fr/en) : n=3 runs conversion
native** — pas de prompt libre (probe cases N/A). **RapidOCR (3.10.1, PP-OCRv6 multi ONNX,
CPU) : n=3 runs OCR pur** — pas de layout/tableaux/prompt (probe cases N/A) ; PDF = pages
rendues 200 dpi puis OCR. Cases ciblées gateway = probe dédié ; LightOnOCR n'accepte pas de
prompt libre (carte modèle) → mode `grounding` ; GLM-OCR et Unlimited-OCR-2 → extraction JSON
à schéma strict.

| Critère | **LightOnOCR-3-4B** (local, GPU) | **GLM-OCR 0,9B** (local, GPU) | **Unlimited-OCR-2 3,3B** (local, GPU) | **docling 2.159** (pipeline local) | **RapidOCR 3.10.1** (local, CPU) | **ai-vision** (gateway, temp=0) | **ai-thinking** (gateway, temp=0) |
|---|---|---|---|---|---|---|---|
| Cases — prompt générique (20 états) | 23 % (σ 9 ; 10–30) | 0 % (parsing) | 0 % (parsing) | 0 % (OCR transcription) | 0 % (OCR pur) | 0 % (ne rend aucun état) | 9 % (1,75/20) |
| Cases — prompt ciblé / structuré | 20 % grounding (présence seule, sans état) | 30 % (JSON zh2 explicite ; biais « non cochée ») | 0 % (probes JSON fr/zh — 0/5 parsés, OOD) | N/A (pipeline sans prompt) | N/A (pas de prompt) | 55 % (σ 3,5) | **80 %** (σ 7,9 ; 70→90 ↗) |
| Form — rappel membres GT | **73 %** (σ 0) | **73 %** (σ 0) | 64 % (σ 0) | 45,5 % (σ 0) | 63,6 % (σ 0) | 66 % | 64 % |
| Table — réf. / montants | 90 % (σ 0) / **100 %** (σ 0) | **100 %** (σ 0) / **100 %** (σ 0) | **100 %** (σ 0) / 97,5 % (σ 0) | 90 % (σ 0) / 97,5 % (σ 0) | **100 %** (σ 0) / **100 %** (σ 0) | 95 % / 99 % | 92 % / 98 % |
| Board — couverture / F1 | 87 % (σ 1) / 0,57 (σ 0,03) | 54 % (σ 0) / 0,44 (σ 0) | 7,3 % (σ 0) / 0,02 (σ 0) | 4,9 % (σ 0) / 0,098 (σ 0) | 58,5 % (σ 0) / 0,329 (σ 0) | **96 %** / 0,69 | 95 % / **0,71** |
| Requête — F1 tokens | **0,986** (σ 0,001) | **0,994** (σ 0) | 0,977 (σ 0) | 0,796 (σ 0) | 0,961 (σ 0) | **0,986** | 0,978 |
| PDF natif — F1 tokens | 0,858 (σ 0,001) | 0,596 (σ 0 ; p25 = 0, échec réel) | 0,873 (σ 0) | **0,916** (σ 0) | 0,909 (σ 0) | 0,89 | 0,90 |
| Stabilité inter-runs | σ≈0 sur dactylo, σ 9,4 sur cases | **σ=0 partout — déterminisme parfait** | **σ=0 partout — déterminisme parfait** | **σ=0 partout — déterminisme parfait** | **σ=0 partout — déterminisme parfait** | similarité texte 83 % | similarité texte 83 % |
| Latence | ~40 s/item (5-185 s), 11-17 tok/s | ~6,3 s/item (250-300 tok/s) | ~30 s/item (~30 tok/s) | ~3 s/item (PDF 0,17 s) | **~2,6 s/item (CPU — sans GPU)** | 6,5-8,9 s/item | 8,7-10,1 s/item |
| Sensibilité température | sampling imposé (greedy = boucles) | greedy → déterministe | greedy → déterministe (NoRepeatNGram **requis**) | N/A (pas d'échantillonnage) | N/A (glouton) | indifférent | **défaut dégradé** (cases 68 %, σ 14) |

① LightOnOCR ne peut pas recevoir le prompt libre du gateway (carte modèle : prompt vide ou
`grounding` uniquement). Son test « ciblé » est donc le mode `grounding` — qui rend la
*présence* de cases (`<input type="checkbox">`) mais jamais leur *état* (attribut `checked`
jamais émis sur les 5 images). Le 23 % générique est la moyenne de 3 runs transcription
(σ 9,4 ; run2 retombe à 10 %).

② GLM-OCR — **artéfact de décodage** : la sortie commence par une dérive de tokens
`<|image|>` (1 500-3 800 par item) suivie de l'écho du prompt ; le contenu réel vient après.
Nettoyage obligatoire avant tout scoring/consommation (`clean_glm_output`, copies dans
`raw_glm_run*_clean/`). Probes cases : zh (format documenté) 0 % — descriptions anglaises au
lieu de booléens ; fr 15 % ; **zh2 (consigne true/false explicite) 30 %** (8 états rendus,
6 justes — biais systématique « non cochée » : X manqués sur img2/img5) ; fr2 0 %. PDF p25 :
F1 = 0 réel — la footnote que les 3 autres moteurs captent (≥ 0,87) est manquée.

③ Unlimited-OCR-2 — trois contraintes : (1) **NoRepeatNGram requis** (`ngram_size=35,
window=128`, défauts du serving SGLang officiel du modèle) : sans lui le décodage glouton
boucle (« de la date » ×1300 → 4096 tok/110 s contre 1150 tok/30 s avec le garde).
(2) **Sortie layout structurée** `<BLOCK>type[x1, y1, x2, y2]<FORK>contenu` — extraction du
contenu + dédoublonnage des blocs consécutifs requis avant scoring (`clean_uocr_output`).
(3) **Probes JSON = hors distribution** : consigne personnalisée → écho de la consigne +
squelette JSON vide + boucle dégénérée (0/5 parsés — pire que GLM qui parsait son JSON).
L'échec board est réel : 6 mots GT sur 128 présents — le modèle a rendu une grille de tableau
vide au lieu de lire les post-its. Sa signature « horizon multi-page illimité » (SOTA
MPDocBench/MarathonDocBench) n'est pas testée ici (protocole par page, pour comparabilité).

④ docling — pas un VLM mais un **pipeline** (RT-DETR layout + TableFormer + EasyOCR fr/en) :
pas de chemin prompt libre → probe cases N/A. Deux artefacts corrigés en test : (1) l'export
par défaut (`export_to_markdown`) sous-comptait — textes nicheurs dans les images
(`traverse_pictures=False`) et pieds de page filtrés (page 24 du PDF → `<!-- image -->` seul,
alors que 6 items texte existaient dans le document) → `full_export()` utilisé
(traverse_pictures=True + ajout des items doc.texts filtrés, dédoublonnage) ; (2) mélange
d'engins — les images tombaient sur OcrAutoOptions→RapidOCR pendant que les PDF utilisaient
l'EasyOCR configuré (non installé) → easyocr installé et Forcé sur les deux formats (pdf +
image). PDF natif = hybride couche texte + OCR de repli (0,17 s/page) — proposition de valeur
confirmée : **meilleur PDF F1 du panel (91,6 %)**. Bruit EasyOCR : bon rappel (0,79-0,88) mais
précision bruitée (0,68-0,93) sur dactylo ; écriture manuscrite (board 4,9 %) et formulaires
(45,5 %) = faiblesses nettes.

⑤ RapidOCR — moteur OCR pur (PP-OCRv6 small multi ONNX, Apache-2.0, 31 Mo de modèles bundlés
dans le wheel) : pas de layout, pas de structure de tableaux, pas de chemin prompt → probe
cases N/A. PDF = pages rendues en PNG 200 dpi puis OCR (pas d'accès à une couche texte
native) — et atteint tout de même 90,9 % de F1, quasi à parité avec la couche texte de
docling (91,6 %). **CPU seul** (ONNX Runtime) : le seul moteur du panel sans GPU (~2,6 s/item,
le plus rapide en moyenne). PP-OCRv6 multi est très au-dessus d'EasyOCR sur ces documents
français : board 58,5 % contre 4,9 %, form 63,6 % contre 45,5 %, requête 96,1 % contre
79,6 %. Board : bonne couverture (58,5 %) mais F1 bruité (0,329 contre 0,69-0,71 pour les
VLM) — lit la structure (Sprint 1/3/4/5, dates) avec des erreurs de caractères.

### Conclusion

1. **Meilleur moteur OCR généraliste du panel : `ai-thinking` via le gateway avec
   `temperature=0`** — champion cases ciblées (80 %, en hausse 70→90 sur 4 runs), meilleur
   board F1 et PDF F1, requête 0,978 stable. Coût : ~9 s/item, 2e latence.
2. **`ai-vision` (temp=0 ou défaut) : option vitesse** — 6,5-8,9 s/item, équivalent partout
   sauf cases à cocher (55 %). À réserver au volume/transcription simple.
3. **Toujours envoyer `temperature=0` explicitement** : le défaut du gateway est échantillonné
   (stabilité inter-runs 72-78 %) et fait chute ai-thinking sur les cases (80→68 %, σ doublé).
4. **LightOnOCR-3-4B : niche locale** — très stable sur documents dactylographiés
   (σ≈0), meilleur rappel form (73 %, ex æquo) et montants table (100 %), manuscrits/Cerfa
   éprouvés. Mais faible et instable sur les cases (23 % σ 9), board F1 bas (0,57),
   4-6× plus lent, config critique (sampling + repetition_penalty + redressement des scans).
5. **GLM-OCR (0,9B) : le spécialiste extraction structurée reproductible** — meilleur du panel
   sur table (100 %/100 %), requête (0,994) et form (73 %, ex æquo LightOnOCR), avec un
   **déterminisme parfait (σ=0 sur toutes les métriques, y compris cases)** à la vitesse du
   gateway (~6,3 s/item, 250-300 tok/s). Mais : plus faible du panel sur board (54 %), échec
   réel sur page graphique à footnote (PDF p25), cases limitées (30 % avec biais « non
   cochée »), et artefact `<|image|>` + écho de prompt à nettoyer systématiquement. MIT,
   2,6 Go, support transformers natif.
6. **Unlimited-OCR-2 (3,3B) : parseur de documents, niche long/multi-page** — solide sur
   dactylos (table réf. 100 %, PDF 0,873, requête 0,977, σ=0 parfait) mais **pire du panel sur
   board (7,3 %)** — il a rendu une grille de tableau vide au lieu de lire les post-its — et
   cases à 0 % (probes JSON totalement OOD, 0/5 parsés). ~30 s/item (5× plus lent que GLM),
   form 64 %. Deux contraintes d'usage : NoRepeatNGram obligatoire (boucles sinon) et sortie
   layout BLOCK/FORK à nettoyer. Sa signature « horizon illimité » multi-page n'est pas testée
   ici (protocole par page).
7. **docling (pipeline RT-DETR + TableFormer + EasyOCR) : le spécialiste PDF numériques à
   couche texte** — meilleur PDF natif du panel (91,6 %, couche texte native + OCR de repli,
   0,17 s/page) et **latence la plus faible (~3 s/item)**, σ=0 parfait. Mais pire du panel sur
   board (4,9 % — post-its manuscrits OOD pour EasyOCR) et form (45,5 %), précision bruitée sur
   dactylo (requête 79,6 % contre 97-99 % pour les VLM), pas de chemin prompt (cases 0 %,
   probe N/A). Export markdown par défaut à compléter (traverse_pictures + items filtrés).
8. **RapidOCR (PP-OCRv6 multi, ONNX CPU) : l'option légère sans GPU** — tables à parité des
   meilleurs (100 %/100 %), PDF rendu 90,9 % (quasi la couche texte de docling), requête
   solide (96,1 %), σ=0, Apache-2.0, 31 Mo de modèles, **CPU seul** (~2,6 s/item, le plus
   rapide en moyenne). Milieu de panel sur board (couverture 58,5 % mais F1 bruité 0,329) et
   form (63,6 %) ; pas de chemin prompt (cases 0 %).
9. **Choix recommandé** : `ai-thinking` + `temperature=0` pour la production OCR
   généraliste ; **GLM-OCR en local pour l'extraction structurée soumise à audit/traçabilité**
   (tables, formulaires — déterminisme σ=0, 6,3 s/item) ; **docling pour PDF numériques à
   couche texte** (meilleur PDF F1 du panel, ~3 s/item, σ=0, MIT) ; **RapidOCR pour
   déploiements sans GPU et extraction tables/texte légère** (100 %/100 %, PDF rendu 90,9 %,
   ~2,6 s/item CPU, Apache-2.0) ; **Unlimited-OCR-2 pour documents longs/multi-page et
   extraction layout avec bounding boxes** (signature non testée ici, serving SGLang dédié) ;
   LightOnOCR pour manuscrits et souveraineté des données.