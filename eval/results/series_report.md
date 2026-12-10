# Série de runs gateway — variance et position du run1 (pré-changement)

Runs post-changement analysés : run2, run3, run4, run5 (+ n=4)

## ai-vision

| Métrique | run2 | run3 | run4 | run5 | Moyenne | σ | Min–Max | Run1 (pré-chg.) | Run1 dans l'intervalle ? |
|---|---|---|---|---|---|---|---|---|---|---|
| checked_box générique (accuracy) | 0.0 | 0.0 | 0.0 | 0.0 | 0.000 | 0.000 | 0.000–0.000 | 0.000 | oui |
| checked_box générique (corrects) | 0.0 | 0.0 | 0.0 | 0.0 | 0.000 | 0.000 | 0.000–0.000 | 0.000 | oui |
| checked_box ciblé (accuracy) | 0.55 | 0.55 | 0.6 | 0.5 | 0.550 | 0.035 | 0.500–0.600 | 0.700 | **non** |
| checked_box ciblé (corrects) | 11.0 | 11.0 | 12.0 | 10.0 | 11.000 | 0.707 | 10.000–12.000 | 14.000 | **non** |
| form (rappel) | 0.6364 | 0.6364 | 0.7273 | 0.6364 | 0.659 | 0.039 | 0.636–0.727 | 0.727 | oui |
| table (refs) | 9.0 | 9.0 | 10.0 | 10.0 | 9.500 | 0.500 | 9.000–10.000 | 10.000 | oui |
| table (montants) | 39.0 | 40.0 | 40.0 | 40.0 | 39.750 | 0.433 | 39.000–40.000 | 39.000 | oui |
| board (couverture) | 0.9512 | 0.9512 | 0.9512 | 0.9756 | 0.957 | 0.011 | 0.951–0.976 | 0.976 | oui |
| board (F1) | 0.6732 | 0.7013 | 0.7125 | 0.6642 | 0.688 | 0.020 | 0.664–0.713 | 0.691 | oui |
| requête (F1 moyen) | 0.9867 | 0.9812 | 0.99 | 0.9866 | 0.986 | 0.003 | 0.981–0.990 | 0.984 | oui |
| PDF natif (F1 moyen) | 0.8907 | 0.8903 | 0.8907 | 0.8903 | 0.890 | 0.000 | 0.890–0.891 | 0.901 | **non** |

Latences : run2 : 8.9 s/item (16 items), run3 : 7.9 s/item (16 items), run4 : 6.5 s/item (16 items), run5 : 6.7 s/item (16 items)
Stabilité inter-runs (similarité texte moyenne, 16 items) : **82.9%** — cases à cocher ciblées : 98.5%

## ai-thinking

| Métrique | run2 | run3 | run4 | run5 | Moyenne | σ | Min–Max | Run1 (pré-chg.) | Run1 dans l'intervalle ? |
|---|---|---|---|---|---|---|---|---|---|---|
| checked_box générique (accuracy) | 0.2 | 0.0 | 0.15 | 0.0 | 0.087 | 0.089 | 0.000–0.200 | 0.000 | oui |
| checked_box générique (corrects) | 4.0 | 0.0 | 3.0 | 0.0 | 1.750 | 1.785 | 0.000–4.000 | 0.000 | oui |
| checked_box ciblé (accuracy) | 0.7 | 0.75 | 0.85 | 0.9 | 0.800 | 0.079 | 0.700–0.900 | 0.650 | **non** |
| checked_box ciblé (corrects) | 14.0 | 15.0 | 17.0 | 18.0 | 16.000 | 1.581 | 14.000–18.000 | 13.000 | **non** |
| form (rappel) | 0.7273 | 0.6364 | 0.5455 | 0.6364 | 0.636 | 0.064 | 0.545–0.727 | 0.727 | oui |
| table (refs) | 10.0 | 9.0 | 9.0 | 9.0 | 9.250 | 0.433 | 9.000–10.000 | 8.000 | **non** |
| table (montants) | 39.0 | 39.0 | 39.0 | 39.0 | 39.000 | 0.000 | 39.000–39.000 | 39.000 | oui |
| board (couverture) | 0.9512 | 0.9512 | 0.9512 | 0.9512 | 0.951 | 0.000 | 0.951–0.951 | 0.976 | **non** |
| board (F1) | 0.7178 | 0.6914 | 0.693 | 0.7245 | 0.707 | 0.015 | 0.691–0.725 | 0.726 | **non** |
| requête (F1 moyen) | 0.9778 | 0.9778 | 0.9778 | 0.9778 | 0.978 | 0.000 | 0.978–0.978 | 0.975 | **non** |
| PDF natif (F1 moyen) | 0.9003 | 0.9003 | 0.8994 | 0.9003 | 0.900 | 0.000 | 0.899–0.900 | 0.900 | oui |

Latences : run2 : 10.1 s/item (16 items), run3 : 8.7 s/item (16 items), run4 : 9.0 s/item (16 items), run5 : 8.7 s/item (16 items)
Stabilité inter-runs (similarité texte moyenne, 16 items) : **82.6%** — cases à cocher ciblées : 78.8%
