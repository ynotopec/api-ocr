# RapidOCR (3.10.1) — parsing ×3 runs

Probe cases : N/A (OCR pur sans prompt libre).

## Variance inter-runs (pipeline déterministe)

| Métrique | run1 | run2 | run3 | Moy | σ | Min–Max |
|---|---|---|---|---|---|---|
| Cases — exactitude (parsing OCR) | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000–0.000 |
| Form — rappel membres | 0.636 | 0.636 | 0.636 | 0.636 | 0.000 | 0.636–0.636 |
| Table — rappel références | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000–1.000 |
| Table — rappel montants | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000–1.000 |
| Board — couverture post-its | 0.585 | 0.585 | 0.585 | 0.585 | 0.000 | 0.585–0.585 |
| Board — F1 tokens | 0.329 | 0.329 | 0.329 | 0.329 | 0.000 | 0.329–0.329 |
| Requête — F1 moyen | 0.961 | 0.961 | 0.961 | 0.961 | 0.000 | 0.961–0.961 |
| PDF rendu 200 dpi — F1 moyen | 0.909 | 0.909 | 0.909 | 0.909 | 0.000 | 0.909–0.909 |

