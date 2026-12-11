# Parité LightOnOCR-3-4B — probe grounding + variance inter-runs

**Runs de variance :** run1, run2, run3 (sampling t=0.2/top_p=0.9/repetition_penalty=1.1, cuda:0)

## Probe cases ciblées — mode `grounding`
- Exactitude : **20%** (4/20), 4 états rendus, 16 non rendus
- Référence transcription (run canonique) : 30 % (6/20), 6 rendus. Modèles gateway prompt ciblé : ai-vision 55 %, ai-thinking 80 % (temp=0).

## Variance inter-runs (mode transcription)

| Métrique | run1 | run2 | run3 | Moy | σ | Min–Max |
|---|---|---|---|---|---|---|
| Cases à cocher — exactitude (transcription) | 0.300 | 0.100 | 0.300 | 0.233 | 0.094 | 0.100–0.300 |
| Form — rappel membres | 0.727 | 0.727 | 0.727 | 0.727 | 0.000 | 0.727–0.727 |
| Table — rappel références | 0.900 | 0.900 | 0.900 | 0.900 | 0.000 | 0.900–0.900 |
| Table — rappel montants | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000–1.000 |
| Board — couverture post-its | 0.878 | 0.854 | 0.878 | 0.870 | 0.011 | 0.854–0.878 |
| Board — F1 tokens | 0.550 | 0.539 | 0.616 | 0.568 | 0.034 | 0.539–0.616 |
| Requête — F1 moyen | 0.987 | 0.986 | 0.986 | 0.986 | 0.001 | 0.986–0.987 |
| PDF natif — F1 moyen | 0.859 | 0.858 | 0.858 | 0.858 | 0.001 | 0.858–0.859 |

