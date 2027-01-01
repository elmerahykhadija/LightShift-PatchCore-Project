# LightShift · PatchCore sous changement d’éclairage

Sur MVTec AD, comment réduire les fausses alarmes quand l’éclairage change tout en détectant les défauts ? Sur les 45 conditions perturbées, **B3 ramène le taux moyen de fausses alarmes de 22,6 % à 4,6 %**, mais le rappel passe de 79,7 % à 53,1 %. B2-b détecte le plus de défauts (86,1 %) et déclenche une alarme sur 35,5 % des images normales.

## Protocole

PatchCore construit sa banque mémoire à partir d’images normales. Le test couvre trois catégories (`bottle`, `carpet`, `metal_nut`) et cinq perturbations simulées (luminosité, contraste, gamma, température de couleur et ombrage), chacune à trois intensités. Chaque couple catégorie–condition a le même poids dans les moyennes.

- **Vanilla** utilise les images normales d’origine et le seuil de référence.
- **B1** enrichit la banque avec des patchs issus d’images normales sous plusieurs éclairages, pour une taille finale de 256.
- **B2-a** aligne les caractéristiques à partir des statistiques de l’image test. **B2-b** les estime sur dix images normales de l’éclairage cible.
- **B3** calibre un seuil conforme sur des images normales cibles distinctes pour viser 5 % de fausses alarmes. Il s’applique à Vanilla, B2-a ou B2-b.

## Résultats sous éclairage modifié

Le FPR mesure la proportion d’images normales signalées à tort. Le TPR (rappel) mesure la proportion de défauts détectés au niveau image. L’AUROC et la précision moyenne (AP) évaluent le classement des scores. L’AU-PRO évalue la localisation par région de défaut.

| Méthode | AUROC image | AP image | FPR | TPR | F1 | AUROC pixel | AP pixel | AU-PRO |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Vanilla | 0,877 | 0,963 | 0,226 | 0,797 | 0,845 | 0,944 | 0,581 | 0,877 |
| B1 | 0,871 | 0,959 | 0,152 | 0,685 | 0,769 | 0,949 | 0,576 | 0,877 |
| B3 | 0,877 | 0,963 | 0,046 | 0,531 | 0,655 | 0,944 | 0,581 | 0,877 |
| B2-a | 0,847 | 0,947 | 0,223 | 0,760 | 0,823 | 0,933 | 0,549 | 0,862 |
| B2-a + B3 | 0,847 | 0,947 | 0,053 | 0,472 | 0,582 | 0,933 | 0,549 | 0,862 |
| B2-b | 0,866 | 0,956 | 0,355 | 0,861 | 0,873 | 0,943 | 0,568 | 0,741 |
| B2-b + B3 | 0,866 | 0,956 | 0,052 | 0,420 | 0,554 | 0,943 | 0,568 | 0,741 |

- **Fausses alarmes.** B3 dépasse 5 % de FPR dans 9 conditions perturbées sur 45, contre 15 pour B2-a + B3 et 13 pour B2-b + B3. Parmi ces trois méthodes, B3 seul conserve le meilleur rappel moyen.
- **Localisation.** B1 obtient la meilleure AUROC pixel (0,949). Son AP pixel baisse légèrement par rapport à Vanilla (0,576 contre 0,581) et leur AU-PRO est identique à trois décimales. B3 modifie uniquement le seuil de décision image.
- **Effet de l’éclairage.** Pour Vanilla, le FPR moyen passe de 10,6 % sur les images d’origine à 22,6 % sous perturbation. L’AUROC image passe de 0,905 à 0,877.

## Moyennes avec l’éclairage d’origine

Ces moyennes incluent les trois références et les 45 conditions perturbées. Les deux expériences donnent un rappel Vanilla légèrement différent (0,799 dans la comparaison B1 et 0,798 dans la comparaison B2/B3). Les tableaux utilisent la référence du notebook B2/B3.

| Méthode | AUROC image | AP image | FPR | TPR | F1 | AUROC pixel | AP pixel | AU-PRO |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Vanilla | 0,879 | 0,963 | 0,219 | 0,798 | 0,848 | 0,944 | 0,584 | 0,878 |
| B1 | 0,872 | 0,959 | 0,150 | 0,688 | 0,773 | 0,950 | 0,577 | 0,878 |
| B3 | 0,879 | 0,963 | 0,046 | 0,530 | 0,654 | 0,944 | 0,584 | 0,878 |
| B2-a | 0,848 | 0,948 | 0,217 | 0,759 | 0,823 | 0,934 | 0,551 | 0,864 |
| B2-a + B3 | 0,848 | 0,948 | 0,053 | 0,474 | 0,584 | 0,934 | 0,551 | 0,864 |
| B2-b | 0,868 | 0,957 | 0,343 | 0,860 | 0,874 | 0,944 | 0,572 | 0,747 |
| B2-b + B3 | 0,868 | 0,957 | 0,051 | 0,417 | 0,553 | 0,944 | 0,572 | 0,747 |

## Notebooks et résultats

1. [Télécharger MVTec AD](notebooks/Download_Data.ipynb) dans `/workspace/data/mvtec`.
2. [Évaluer PatchCore Vanilla](notebooks/01_patchcore_vanilla.ipynb) et consulter les [mesures par catégorie](notebooks/resultats_patchcore/resultats.csv).
3. [Appliquer les perturbations photométriques](notebooks/02_photometric_shifts.ipynb).
4. [Comparer Vanilla et B1](notebooks/03_B1_patchcore.ipynb) sur les mêmes images de test. [Résultats détaillés B1](notebooks/resultats_B1/resultats_Vanilla_B1.csv)
5. [Évaluer B2 et B3](notebooks/05_B2_B3.ipynb) seuls et en combinaison. [Résultats détaillés B2/B3](notebooks/resultats_B3/resultats_B2_B3.csv)

Les expériences couvrent trois catégories et des changements d’éclairage simulés. Les combinaisons de B1 avec B2 ou B3 restent à évaluer.
