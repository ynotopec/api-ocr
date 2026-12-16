# docling (2.159.1) — parsing ×3 runs

Probe cases : N/A (pipeline sans prompt libre — pas de VLM).

## Variance inter-runs (pipeline déterministe)

| Métrique | run1 | run2 | run3 | Moy | σ | Min–Max |
|---|---|---|---|---|---|---|
| Cases — exactitude (parsing OCR) | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000–0.000 |
| Form — rappel membres | 0.455 | 0.455 | 0.455 | 0.455 | 0.000 | 0.455–0.455 |
| Table — rappel références | 0.900 | 0.900 | 0.900 | 0.900 | 0.000 | 0.900–0.900 |
| Table — rappel montants | 0.975 | 0.975 | 0.975 | 0.975 | 0.000 | 0.975–0.975 |
| Board — couverture post-its | 0.049 | 0.049 | 0.049 | 0.049 | 0.000 | 0.049–0.049 |
| Board — F1 tokens | 0.098 | 0.098 | 0.098 | 0.098 | 0.000 | 0.098–0.098 |
| Requête — F1 moyen | 0.796 | 0.796 | 0.796 | 0.796 | 0.000 | 0.796–0.796 |
| PDF natif — F1 moyen | 0.916 | 0.916 | 0.916 | 0.916 | 0.000 | 0.916–0.916 |

