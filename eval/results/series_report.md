# Série gateway `series` — runs analysés : run2, run3, run4, run5

## ai-vision

| Métrique | run2 | run3 | run4 | run5 | Moy | σ | Min–Max |
|---|---|---|---|---|---|---|---|
| checked_box générique (accuracy) | 0.0 | 0.0 | 0.0 | 0.0 | 0.000 | 0.000 | 0.000–0.000 |
| checked_box générique (corrects) | 0.0 | 0.0 | 0.0 | 0.0 | 0.000 | 0.000 | 0.000–0.000 |
| checked_box ciblé (accuracy) | 0.55 | 0.55 | 0.6 | 0.5 | 0.550 | 0.035 | 0.500–0.600 |
| checked_box ciblé (corrects) | 11.0 | 11.0 | 12.0 | 10.0 | 11.000 | 0.707 | 10.000–12.000 |
| form (rappel) | 0.6364 | 0.6364 | 0.7273 | 0.6364 | 0.659 | 0.039 | 0.636–0.727 |
| table (refs) | 9.0 | 9.0 | 10.0 | 10.0 | 9.500 | 0.500 | 9.000–10.000 |
| table (montants) | 39.0 | 40.0 | 40.0 | 40.0 | 39.750 | 0.433 | 39.000–40.000 |
| board (couverture) | 0.9512 | 0.9512 | 0.9512 | 0.9756 | 0.957 | 0.011 | 0.951–0.976 |
| board (F1) | 0.6732 | 0.7013 | 0.7125 | 0.6642 | 0.688 | 0.020 | 0.664–0.713 |
| requête (F1 moyen) | 0.9867 | 0.9812 | 0.99 | 0.9866 | 0.986 | 0.003 | 0.981–0.990 |
| PDF natif (F1 moyen) | 0.8907 | 0.8903 | 0.8907 | 0.8903 | 0.890 | 0.000 | 0.890–0.891 |

Latences : run2 : 8.9 s/item, run3 : 7.9 s/item, run4 : 6.5 s/item, run5 : 6.7 s/item
Stabilité inter-runs (similarité texte, 16 items) : **82.9%** — cases ciblées : 98.5%

## ai-thinking

| Métrique | run2 | run3 | run4 | run5 | Moy | σ | Min–Max |
|---|---|---|---|---|---|---|---|
| checked_box générique (accuracy) | 0.2 | 0.0 | 0.15 | 0.0 | 0.087 | 0.089 | 0.000–0.200 |
| checked_box générique (corrects) | 4.0 | 0.0 | 3.0 | 0.0 | 1.750 | 1.785 | 0.000–4.000 |
| checked_box ciblé (accuracy) | 0.7 | 0.75 | 0.85 | 0.9 | 0.800 | 0.079 | 0.700–0.900 |
| checked_box ciblé (corrects) | 14.0 | 15.0 | 17.0 | 18.0 | 16.000 | 1.581 | 14.000–18.000 |
| form (rappel) | 0.7273 | 0.6364 | 0.5455 | 0.6364 | 0.636 | 0.064 | 0.545–0.727 |
| table (refs) | 10.0 | 9.0 | 9.0 | 9.0 | 9.250 | 0.433 | 9.000–10.000 |
| table (montants) | 39.0 | 39.0 | 39.0 | 39.0 | 39.000 | 0.000 | 39.000–39.000 |
| board (couverture) | 0.9512 | 0.9512 | 0.9512 | 0.9512 | 0.951 | 0.000 | 0.951–0.951 |
| board (F1) | 0.7178 | 0.6914 | 0.693 | 0.7245 | 0.707 | 0.015 | 0.691–0.725 |
| requête (F1 moyen) | 0.9778 | 0.9778 | 0.9778 | 0.9778 | 0.978 | 0.000 | 0.978–0.978 |
| PDF natif (F1 moyen) | 0.9003 | 0.9003 | 0.8994 | 0.9003 | 0.900 | 0.000 | 0.899–0.900 |

Latences : run2 : 10.1 s/item, run3 : 8.7 s/item, run4 : 9.0 s/item, run5 : 8.7 s/item
Stabilité inter-runs (similarité texte, 16 items) : **82.6%** — cases ciblées : 78.8%
