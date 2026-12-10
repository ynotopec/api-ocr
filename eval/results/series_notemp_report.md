# Série gateway `series_notemp` — runs analysés : run6, run7, run8

Référence : moyenne temp=0 sur run2-run5 (« t=0 moy ») et son intervalle [min–max] (« t=0 min–max »).

## ai-vision

| Métrique | run6 | run7 | run8 | Moy | σ | Min–Max | t=0 moy | t=0 min–max | Moy. dans l'intervalle t=0 ? | Run1 | Run1 dans l'intervalle ? |
|---|---|---|---|---|---|---|---|---|---|---|---|
| checked_box générique (accuracy) | 0.0 | 0.0 | 0.0 | 0.000 | 0.000 | 0.000–0.000 | 0.000 | 0.000–0.000 | oui | 0.000 | oui |
| checked_box générique (corrects) | 0.0 | 0.0 | 0.0 | 0.000 | 0.000 | 0.000–0.000 | 0.000 | 0.000–0.000 | oui | 0.000 | oui |
| checked_box ciblé (accuracy) | 0.55 | 0.6 | 0.55 | 0.567 | 0.024 | 0.550–0.600 | 0.550 | 0.500–0.600 | oui | 0.700 | **non** |
| checked_box ciblé (corrects) | 11.0 | 12.0 | 11.0 | 11.333 | 0.471 | 11.000–12.000 | 11.000 | 10.000–12.000 | oui | 14.000 | **non** |
| form (rappel) | 0.5455 | 0.7273 | 0.7273 | 0.667 | 0.086 | 0.545–0.727 | 0.659 | 0.636–0.727 | oui | 0.727 | oui |
| table (refs) | 10.0 | 10.0 | 9.0 | 9.667 | 0.471 | 9.000–10.000 | 9.500 | 9.000–10.000 | oui | 10.000 | oui |
| table (montants) | 40.0 | 39.0 | 39.0 | 39.333 | 0.471 | 39.000–40.000 | 39.750 | 39.000–40.000 | oui | 39.000 | oui |
| board (couverture) | 0.9512 | 0.9512 | 0.9512 | 0.951 | 0.000 | 0.951–0.951 | 0.957 | 0.951–0.976 | oui | 0.976 | **non** |
| board (F1) | 0.7003 | 0.6788 | 0.6946 | 0.691 | 0.009 | 0.679–0.700 | 0.688 | 0.664–0.713 | oui | 0.691 | oui |
| requête (F1 moyen) | 0.9867 | 0.9869 | 0.9849 | 0.986 | 0.001 | 0.985–0.987 | 0.986 | 0.981–0.990 | oui | 0.984 | **non** |
| PDF natif (F1 moyen) | 0.9003 | 0.8903 | 0.8907 | 0.894 | 0.005 | 0.890–0.900 | 0.890 | 0.890–0.891 | **non** | 0.901 | **non** |

Latences : run6 : 7.3 s/item, run7 : 7.1 s/item, run8 : 6.9 s/item
Stabilité inter-runs (similarité texte, 16 items) : **78.1%** — cases ciblées : 98.9%

## ai-thinking

| Métrique | run6 | run7 | run8 | Moy | σ | Min–Max | t=0 moy | t=0 min–max | Moy. dans l'intervalle t=0 ? | Run1 | Run1 dans l'intervalle ? |
|---|---|---|---|---|---|---|---|---|---|---|---|
| checked_box générique (accuracy) | 0.2 | 0.2 | 0.0 | 0.133 | 0.094 | 0.000–0.200 | 0.087 | 0.000–0.200 | oui | 0.000 | oui |
| checked_box générique (corrects) | 4.0 | 4.0 | 0.0 | 2.667 | 1.886 | 0.000–4.000 | 1.750 | 0.000–4.000 | oui | 0.000 | oui |
| checked_box ciblé (accuracy) | 0.5 | 0.85 | 0.7 | 0.683 | 0.143 | 0.500–0.850 | 0.800 | 0.700–0.900 | **non** | 0.650 | oui |
| checked_box ciblé (corrects) | 10.0 | 17.0 | 14.0 | 13.667 | 2.867 | 10.000–17.000 | 16.000 | 14.000–18.000 | **non** | 13.000 | oui |
| form (rappel) | 0.7273 | 0.6364 | 0.6364 | 0.667 | 0.043 | 0.636–0.727 | 0.636 | 0.545–0.727 | oui | 0.727 | oui |
| table (refs) | 9.0 | 10.0 | 8.0 | 9.000 | 0.817 | 8.000–10.000 | 9.250 | 9.000–10.000 | oui | 8.000 | oui |
| table (montants) | 39.0 | 39.0 | 39.0 | 39.000 | 0.000 | 39.000–39.000 | 39.000 | 39.000–39.000 | oui | 39.000 | oui |
| board (couverture) | 0.9512 | 0.9512 | 0.9756 | 0.959 | 0.011 | 0.951–0.976 | 0.951 | 0.951–0.951 | **non** | 0.976 | oui |
| board (F1) | 0.7025 | 0.7014 | 0.6675 | 0.691 | 0.016 | 0.667–0.703 | 0.707 | 0.691–0.725 | **non** | 0.726 | **non** |
| requête (F1 moyen) | 0.9774 | 0.9778 | 0.9778 | 0.978 | 0.000 | 0.977–0.978 | 0.978 | 0.978–0.978 | **non** | 0.975 | **non** |
| PDF natif (F1 moyen) | 0.8998 | 0.8998 | 0.8994 | 0.900 | 0.000 | 0.899–0.900 | 0.900 | 0.899–0.900 | oui | 0.900 | oui |

Latences : run6 : 11.5 s/item, run7 : 9.1 s/item, run8 : 9.3 s/item
Stabilité inter-runs (similarité texte, 16 items) : **72.3%** — cases ciblées : 64.4%
