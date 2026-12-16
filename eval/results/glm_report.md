# GLM-OCR (zai-org, 0.9B) — parsing ×3 runs + probe JSON cases

## Probe cases — extraction JSON (variante zh)
- Exactitude : **0%** (0/20), 0 états rendus, 20 non rendus, JSON parsé sur 5/5 images

## Probe cases — extraction JSON (variante fr)
- Exactitude : **15%** (3/20), 4 états rendus, 16 non rendus, JSON parsé sur 5/5 images

## Probe cases — extraction JSON (variante zh2)
- Exactitude : **30%** (6/20), 8 états rendus, 12 non rendus, JSON parsé sur 5/5 images

## Probe cases — extraction JSON (variante fr2)
- Exactitude : **0%** (0/20), 0 états rendus, 20 non rendus, JSON parsé sur 5/5 images

## Variance inter-runs (mode parsing, décodage glouton)

| Métrique | run1 | run2 | run3 | Moy | σ | Min–Max |
|---|---|---|---|---|---|---|
| Cases — exactitude (parsing) | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000–0.000 |
| Form — rappel membres | 0.727 | 0.727 | 0.727 | 0.727 | 0.000 | 0.727–0.727 |
| Table — rappel références | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000–1.000 |
| Table — rappel montants | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000–1.000 |
| Board — couverture post-its | 0.537 | 0.537 | 0.537 | 0.537 | 0.000 | 0.537–0.537 |
| Board — F1 tokens | 0.440 | 0.440 | 0.440 | 0.440 | 0.000 | 0.440–0.440 |
| Requête — F1 moyen | 0.994 | 0.994 | 0.994 | 0.994 | 0.000 | 0.994–0.994 |
| PDF natif — F1 moyen | 0.596 | 0.596 | 0.596 | 0.596 | 0.000 | 0.596–0.596 |

