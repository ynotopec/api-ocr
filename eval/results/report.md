# Rapport d'évaluation — LightOnOCR-3-4B sur dataset « OCR-TO SEND »

**Date :** 2026-12-09 · **Modèle :** `lightonai/LightOnOCR-3-4B` (bf16, cuda:0, sampling t=0.2/top_p=0.9/repetition_penalty=1.1)

| Catégorie | Métrique | Score |
|---|---|---|
| checked_box (5 images) | exactitude booléennes | 30% (6/20) — 100% sur les 6 états rendus (14 non rendus) |
| form (2 docs) | rappel membres GT | 73% (8/11) |
| table (borderereau) | rappel références | 90% (9/10) |
| table | rappel montants | 100% (40/40) |
| board (doublon 09/12) | couverture post-its | 85% (35/41) · F1 tokens 0.5849 |
| layout_analysis requete (4 pages) | F1 tokens moyen | 0.9855 |
| layout_analysis PDF (3/25 pages) | F1 tokens moyen | 0.8594 |

## Doublons
- `board/PaperBoard.jpg` = photo Kanban testée le 09/12/2026 (md5 identique) : sortie OCR réutilisée, inférence non rejouée.
- GT `checked_box` 1/2/4/5 identiques (2 GT distincts pour 5 images).

## Constats vérifiés (lecture manuelle des sorties brutes)
- **checked_box** : les états des cases ne sont rendus que sur les images 4 et 5 (marqueurs `[x]`/`[ ]`) ; sur les images 1-3 les raisons sont transcrites en texte brut sans état. Image 3 : la section « Restitution de l'information à l'expéditeur » est absente de la transcription — le sticker était à l'envers dans le scan (vérification vision : la section existe bien, « Pli avisé et non réclamé » cochée, conforme au GT). Image 4 : 4/4 états corrects. Image 5 : libellés dégradés (« PII » au lieu de « Pli »). **Conclusion : les coches manuscrites sont peu fiables en mode transcription.**
- **form** : les oublis portent sur des noms manuscrits ambigus — GT « TROUILLEUR » vs OCR « TROUILLER » ; GT « BERREE Hugues » vs OCR « BERRÉE [prénom illisible] ». L'annotation GT elle-même est incertaine sur ces champs (lecture vision différente).
- **table** : une seule erreur de référence, digit : GT `011165082119` → OCR `011165002119` (08→00). Les 40 montants sont tous retrouvés.
- **board** : 6 post-its manqués, cohérents avec les faiblesses déjà identifiées le 09/12 (langFuse, MyMirai/« MyMina », « docs intégrés », « pip d'intégration », « champions métier », ligne DB longue). Le F1 tokens (0.58) est pénalisé par le format : GT = tableaux avec colonne couleur, OCR = listes sans couleur.
- **requete** : F1 0.97-1.00 sur documents judiciaires dactylographiés — excellent.
- **PDF natif** : F1 0.81-0.90 ; l'écart de précision vient des en-têtes/pieds de page courants et du formatage Markdown ajouté par le modèle.

## Détails

### checked_box — par image
- image 1 : {"Défaut d'accès ou d'adressage": null, "Destinataire inconnu à l'addresse": null, "Pli refusé par le destinataire": null, "Pli avisé et non réclamé": null}
- image 2 : {"Défaut d'accès ou d'adressage": null, "Destinataire inconnu à l'addresse": null, "Pli refusé par le destinataire": null, "Pli avisé et non réclamé": null}
- image 3 : {"Défaut d'accès ou d'adressage": null, "Destinataire inconnu à l'addresse": null, "Pli refusé par le destinataire": null, "Pli avisé et non réclamé": null}
- image 4 : {"Défaut d'accès ou d'adressage": false, "Destinataire inconnu à l'addresse": true, "Pli refusé par le destinataire": false, "Pli avisé et non réclamé": false}
- image 5 : {"Défaut d'accès ou d'adressage": false, "Destinataire inconnu à l'addresse": true, "Pli refusé par le destinataire": null, "Pli avisé et non réclamé": null}

### form — membres
- W431000181-LDC-4 : ✓ LIOGIER Serge (fonction ✓, adresse ✗)
- W431000181-LDC-4 : ✓ MAGAUD Philippe (fonction ✓, adresse ✓)
- W431000181-LDC-4 : ✓ MALHOMME Sandrine (fonction ✓, adresse ✓)
- W431000181-LDC-4 : ✓ TITONE Valérie (fonction ✓, adresse ✓)
- W431000181-LDC-4 : ✗ TROUILLEUR Sylvie (fonction ✓, adresse ✓)
- W431000181-LDC-4 : ✓ LOTTE Françoise (fonction ✓, adresse ✗)
- W431000181-LDC-4 : ✓ BRUN Marie (fonction ✓, adresse ✓)
- W442007385-LDC-1 : ✗ BERREE Hugues (fonction ✗, adresse ✗)
- W442007385-LDC-1 : ✓ FEVRE (fonction ✗, adresse ✗)
- W442007385-LDC-1 : ✗ GAUVRIT Odile (fonction ✗, adresse ✗)
- W442007385-LDC-1 : ✓ VINET-PINSON Colette (fonction ✗, adresse ✗)

### table — lignes
- ✓ 011165251190 : montants 33.00✓, 0.00✓, 0.00✓, 33.00✓
- ✗ 011165082119 : montants 75.00✓, 0.00✓, 0.00✓, 75.00✓
- ✓ 021213246620 : montants 75.00✓, 0.00✓, 0.00✓, 75.00✓
- ✓ 121221271418 : montants 75.00✓, 0.00✓, 75.00✓, 0.00✓
- ✓ 011231077741 : montants 375.00✓, 0✓, 263.92✓, 111.08✓
- ✓ 051231269537 : montants 75.00✓, 0.00✓, 0.00✓, 75.00✓
- ✓ 051231269960 : montants 75.0✓, 0.00✓, 0.00✓, 75.00✓
- ✓ 061241300047 : montants 375.00✓, 0.00✓, 0.00✓, 375.00✓
- ✓ 071241566697 : montants 375.00✓, 0.00✓, 0.00✓, 375.00✓
- ✓ 101241293638 : montants 75.00✓, 0.00✓, 0.00✓, 75.00✓

### board — post-its manquants
- ✗ DB: Connexion à une seule base de connaissance "utile" / propre & groupe publie pilote
- ✗ Implémentation langFuse
- ✗ ETQ Editor, je peux voir les docs intégrés
- ✗ ETQ Editor, lorsque j'intègre un/des fichiers, j'ai un retour sur le résultat de la pip d'intégration
- ✗ Maquette MyMirai
- ✗ Définir des "champions" métier qui vont challenger la pertinence des réponses

### layout_analysis — par page
- requete/1 : P=0.9485 R=0.9915 F1=0.9695
- requete/2 : P=0.9861 R=0.9889 F1=0.9875
- requete/3 : P=0.9718 R=0.9984 F1=0.9849
- requete/4 : P=1.0 R=1.0 F1=1.0
- pdf page 1 : P=0.8409 R=0.7872 F1=0.8132
- pdf page 13 : P=0.8186 R=1.0 F1=0.9002
- pdf page 25 : P=0.7619 R=1.0 F1=0.8649
