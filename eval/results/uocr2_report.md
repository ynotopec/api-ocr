# Unlimited-OCR-2 (baidu, 3.3B) — parsing ×3 runs + probe JSON cases

## Probe cases — extraction JSON (variante fr)
- Exactitude : **0%** (0/20), 0 états rendus, 20 non rendus, JSON parsé sur 0/5 images

## Probe cases — extraction JSON (variante zh)
- Exactitude : **0%** (0/20), 0 états rendus, 20 non rendus, JSON parsé sur 0/5 images

## Variance inter-runs (mode parsing, décodage glouton + NoRepeatNGram)

| Métrique | run1 | run2 | run3 | Moy | σ | Min–Max |
|---|---|---|---|---|---|---|
| Cases — exactitude (parsing) | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000–0.000 |
| Form — rappel membres | 0.636 | 0.636 | 0.636 | 0.636 | 0.000 | 0.636–0.636 |
| Table — rappel références | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000–1.000 |
| Table — rappel montants | 0.975 | 0.975 | 0.975 | 0.975 | 0.000 | 0.975–0.975 |
| Board — couverture post-its | 0.073 | 0.073 | 0.073 | 0.073 | 0.000 | 0.073–0.073 |
| Board — F1 tokens | 0.020 | 0.020 | 0.020 | 0.020 | 0.000 | 0.020–0.020 |
| Requête — F1 moyen | 0.977 | 0.977 | 0.977 | 0.977 | 0.000 | 0.977–0.977 |
| PDF natif — F1 moyen | 0.873 | 0.873 | 0.873 | 0.873 | 0.000 | 0.873–0.873 |

