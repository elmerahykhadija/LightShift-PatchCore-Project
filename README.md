# Comparaison de B1, B2 et B3 pour PatchCore sous changement d’éclairage

## Problème étudié

> **À compléter / valider avant diffusion :** PatchCore est entraîné sur des images normales prises sous un éclairage de référence. Quand l’éclairage change au déploiement (luminosité, contraste, gamma, température de couleur ou ombrage), les caractéristiques des images normales s’éloignent de la banque mémoire. Leurs scores d’anomalie montent alors, ce qui crée de fausses alarmes. Un seuil appris sur l’éclairage d’origine peut aussi manquer des défauts sous le nouvel éclairage. Le but est de réduire les fausses alarmes tout en conservant la détection et la localisation des défauts.

## Ce que testent les notebooks

- **Notebook 1 — Vanilla :** PatchCore de référence, banque mémoire construite sur les images normales d’origine.
- **Notebook 2 — perturbations photométriques :** mesure l’effet des cinq changements d’éclairage et de trois intensités. Il établit le problème; ce n’est pas une adaptation.
- **Notebook 3 — B1 :** enrichit la banque mémoire avec des patchs tirés d’images normales d’origine et de leurs versions à éclairage modifié. La taille finale de banque reste 256. Le notebook compare B1 à Vanilla sur les mêmes images de test.
- **Notebook 5 — B2 et B3 :** B2 aligne les caractéristiques pour compenser le décalage d’éclairage; B2-a estime les statistiques sur l’image test, B2-b sur 10 images cibles normales. B3 recalcule un seuil conforme sur d’autres images cibles normales afin de viser un taux de fausses alarmes α = 0,05. Le notebook teste aussi B2-a + B3 et B2-b + B3.

## Résultats disponibles

Les chiffres ci-dessous sont des moyennes sur les trois catégories (`bottle`, `carpet`, `metal_nut`) et les conditions enregistrées. Les scores B2/B3 sont ceux du CSV existant, qui ne contient que AUROC, FPR, TPR et F1. Les résultats B1 disposent en plus de mesures de localisation pixel.

| Méthode | AUROC image | FPR | TPR | F1 | Lecture |
|---|---:|---:|---:|---:|---|
| Vanilla | 0,879 | 0,219 | 0,798 | 0,848 | Bonne détection, trop de fausses alarmes sous changement d’éclairage. |
| B1 | 0,872 | 0,150 | — | 0,773 | Réduit le FPR moyen par rapport à Vanilla, avec une baisse de séparation et de F1. |
| B3 | 0,879 | 0,046 | 0,530 | 0,654 | Respecte en moyenne la cible FPR, au prix d’une baisse du rappel. |
| B2-a | 0,848 | 0,217 | 0,759 | 0,823 | Alignement par image; seul, ne contrôle pas le FPR. |
| B2-a + B3 | 0,848 | 0,053 | 0,474 | 0,584 | Seuil contrôlé, mais FPR moyen légèrement au-dessus de 0,05. |
| B2-b | 0,868 | 0,343 | 0,860 | 0,874 | Meilleur rappel/F1 moyen parmi les méthodes seules, mais FPR élevé. |
| B2-b + B3 | 0,868 | 0,051 | 0,417 | 0,553 | Seuil contrôlé en moyenne, avec le rappel le plus faible des combinaisons calibrées. |

Sur les résultats enregistrés, B3 dépasse FPR = 0,05 dans 10 conditions sur 48; B2-a + B3 dans 16 et B2-b + B3 dans 13. La garantie visée n’est donc pas satisfaite dans chaque condition avec les échantillons disponibles. Les moyennes ne doivent pas masquer les catégories et intensités difficiles.

## Comparaison des stratégies

**B1 adapte la mémoire avant le déploiement.** Il expose PatchCore à plusieurs éclairages normaux et réduit le FPR moyen observé (0,219 → 0,150). Il ne gagne pas en AUROC image ni en F1 moyen dans les résultats existants, donc il n’est pas une amélioration générale. Il reste intéressant si l’on peut générer une gamme représentative d’éclairages pendant la préparation et si la réduction de FPR compte davantage que le rappel.

**B2 adapte les caractéristiques au décalage observé.** B2-b donne une séparation et un rappel meilleurs que B2-a dans ce CSV, mais ses fausses alarmes augmentent. Il faut donc le coupler à un seuil calibré si le taux d’alarme est contraint. B2-a évite les 10 images cibles dédiées, tandis que B2-b exige ces images normales.

**B3 adapte la décision, pas la représentation.** Il abaisse nettement le FPR moyen tout en gardant l’AUROC inchangé par rapport à Vanilla, comme attendu puisque le seuil ne change pas le classement des scores. Cette réduction du FPR entraîne une baisse du TPR. B3 est la solution la plus directe quand α = 0,05 est la priorité opérationnelle.

## Combinaisons recommandées

1. **Choix opérationnel par défaut : Vanilla + B3.** C’est la meilleure option mesurée pour le contrôle moyen des fausses alarmes, avec FPR = 0,046, sans perte d’AUROC. Elle convient si le budget d’images normales cibles est limité et si une baisse de TPR est acceptable.
2. **Si l’on veut adapter aussi les caractéristiques : B2-b + B3.** C’est la combinaison à privilégier pour évaluer un alignement cible explicite. Dans les résultats actuels, elle garde FPR proche de 0,05, mais son TPR (0,417) est inférieur à Vanilla + B3 (0,530). Choisir cette option seulement si les résultats par catégorie/condition confirment un avantage utile sur les défauts ciblés.
3. **Option sans images cibles pour B2 : B2-a + B3.** Elle coûte moins en calibration que B2-b, mais son FPR moyen est 0,053 et le CSV montre 16 dépassements de la cible. Elle demande une calibration ou un protocole de seuil amélioré avant d’être retenue si α est strict.
4. **Piste à tester, pas résultat démontré : B1 + B3.** B1 peut réduire le décalage de la banque et B3 régler le seuil pour le nouvel éclairage. Les notebooks ne testent pas directement cette combinaison; il faut la mesurer avec le même partage de données et un budget mémoire identique avant de la recommander en production.

Je ne recommande pas de revendiquer **B1 + B2** ou **B1 + B2 + B3** à partir des expériences actuelles : elles ne sont pas évaluées dans les notebooks. Pour une prochaine expérience, comparer Vanilla + B3, B1 + B3 et B2-b + B3 sur le même split, et rapporter les résultats par catégorie et intensité en plus de la moyenne.

## Limites à garder visibles

- B1 n’a pas de colonne TPR dans son CSV enregistré; la cellule de calcul du notebook définit pourtant cette mesure. Elle est donc laissée vide ici.
- Le CSV B2/B3 présent dans le dépôt ne contient pas AP ni les métriques pixel, même si le notebook les prévoit dans son code. La comparaison ci-dessus ne conclut donc pas sur la localisation des défauts pour B2/B3.
- Un FPR moyen proche de 0,05 ne prouve pas que le taux est inférieur à 0,05 pour chaque catégorie et chaque type d’éclairage. Les effectifs de calibration sont modestes; la stabilité doit être vérifiée sur des répétitions ou davantage de normales cibles.
