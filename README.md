# LightShift-PatchCore — Baseline PatchCore

**Détection d'anomalies industrielles sur CPU avec PatchCore Vanilla (MVTec AD)**

## 1. Présentation

Ce dépôt contient l'implémentation de référence (**Baseline**) de l'algorithme **PatchCore** ([Roth et al., 2022](https://arxiv.org/abs/2106.08265)), optimisée pour une exécution locale sur **CPU**, avec suivi des métriques et des artefacts via **MLflow**.

PatchCore extrait des représentations locales (*patch-level embeddings*) à partir d'un réseau de neurones pré-entraîné (ResNet-18), construit une banque mémoire de patchs normaux compressée par *greedy coreset subsampling*, et calcule un score d'anomalie basé sur la distance aux plus proches voisins ($k$-NN).

---

## 2. Architecture et Méthodologie

- **Backbone :** ResNet-18 pré-entraîné sur ImageNet (poids gelés).
- **Couches extraites :** `layer2` et `layer3` avec pooling moyen adaptatif pour aligner les dimensions spatiales.
- **Compression mémoire :** Algorithme Greedy Coreset Subsampling avec projection aléatoire Johnson-Lindenstrauss (64 dimensions), réduisant la banque à **256 patchs prototypes** par catégorie.
- **Scoring d'anomalie :**
  - **Image-level :** Distance $k$-NN pondérée entre les patchs de l'image test et la banque mémoire de référence.
  - **Pixel-level :** Carte d'anomalies 2D interpolée bilinéairement et lissée par un filtre gaussien ($\sigma = 2.0$).
- **Données évaluées :** MVTec AD (`bottle`, `carpet`, `metal_nut`), images redimensionnées en $224 \times 224$.
- **Protocole :** Données sources d'entraînement (normales uniquement), ensembles de validation et de test strictement séparés.

---

## 3. Structure du projet

```text
LightShift-PatchCore-Project/
├── app/                                         # Service API FastAPI pour l'inférence
│   └── main.py
├── data/                                        # Jeu de données MVTec AD
│   └── mvtec/
├── infra/                                       # Infrastructure et conteneurisation
│   ├── docker-compose.yaml                      # Services API, JupyterLab et MLflow
│   ├── dockerfile
│   └── requirements.txt
├── models/                                      # Banques mémoires de la baseline (.npy)
│   ├── bottle_resnet18_cpu_bank.npy
│   ├── carpet_resnet18_cpu_bank.npy
│   └── metal_nut_resnet18_cpu_bank.npy
└── notebooks/
    ├── 01_patchcore_baseline_cpu_mlflow.ipynb  # Notebook principal de la baseline PatchCore
    ├── Download_Data.ipynb                     # Script de téléchargement des données MVTec
    ├── configs/
    │   └── baseline_cpu.yaml                   # Fichier de configuration de la baseline
    └── artifacts_baseline/                     # Résultats, métriques et visualisations
        ├── DATA_LICENSE.md
        ├── versions.json
        ├── figures/
        │   ├── baseline_metrics.png
        │   └── bottle_example_heatmap.png
        ├── metrics/
        │   ├── baseline_results.csv
        │   └── run_summary.json
        └── splits/
            ├── bottle_splits.json
            ├── carpet_splits.json
            └── metal_nut_splits.json
```

---

## 4. Résultats expérimentaux (Baseline PatchCore CPU)

Résultats obtenus lors de l'évaluation sur les ensembles de test de MVTec AD :

| Catégorie | Images test | AUROC Image | AP Image (Average Precision) | AUROC Pixel | AU-PRO | Temps éval. CPU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Bottle** | 83 | **97,62 %** | 99,13 % | 97,54 % | 94,20 % | 10.3 s |
| **Carpet** | 117 | **90,81 %** | 97,08 % | 97,86 % | 92,46 % | 18.6 s |
| **Metal Nut** | 115 | **82,94 %** | 95,24 % | 90,54 % | 84,04 % | 14.7 s |

### Visualisations générées
Les figures synthétisant les résultats de la baseline se trouvent dans `notebooks/artifacts_baseline/figures/` :
- `baseline_metrics.png` : Graphique comparatif des métriques AUROC image, AUROC pixel et AU-PRO.
- `bottle_example_heatmap.png` : Exemple de carte de localisation d'anomalie sur la catégorie `bottle`.

## 5. Comparaison des méthodes

Les tableaux ci-dessous résument les CSV présents dans `notebooks/resultats_B1/`, `notebooks/resultats_B3/` et `notebooks/resultats_B4/`, ainsi que la baseline. Les moyennes sont macro, non pondérées sur `bottle`, `carpet` et `metal_nut`. Les expériences utilisent les splits enregistrés dans `notebooks/artifacts_baseline/splits/` et une banque de 256 patchs par catégorie.

### Images originales

| Méthode | AUROC image | AP image | TPR | FPR | F1 | AUROC pixel | AU-PRO |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Vanilla | 0,9046 | 0,9715 | 0,8251 | 0,1058 | 0,8868 | 0,9531 | 0,9016 |
| B1 | 0,8856 | 0,9661 | — | 0,1089 | 0,8202 | 0,9528 | 0,8890 |
| B3 | 0,9046 | — | 0,5129 | 0,0390 | 0,6475 | — | — |
| B2-a | 0,8746 | — | 0,7524 | 0,1232 | 0,8315 | — | — |
| B2-a + B3 | 0,8746 | — | 0,5063 | 0,0628 | 0,6181 | — | — |
| B2-b | 0,8938 | — | 0,8513 | 0,1701 | **0,8928** | — | — |
| B2-b + B3 | 0,8938 | — | 0,3746 | **0,0271** | 0,5367 | — | — |
| B4 | **0,9242** | **0,9773** | — | 0,0874 | 0,8730 | — | — |

Les tirets signalent une métrique absente des CSV actuellement enregistrés. Les notebooks ont été modifiés pour la calculer; il faut relancer leurs cellules d’évaluation pour obtenir les nouvelles colonnes. B4 a le meilleur AUROC et la meilleure AP moyennes sur les images originales, mais son F1 reste légèrement sous Vanilla. B2-b obtient le meilleur F1 sans B3, au prix d’un FPR plus élevé. L’ajout de B3 rapproche le FPR de 5 %, mais réduit le F1 et le taux de détection. Le TPR n’est pas enregistré pour B1 et B4.

Le tableau B4 est calculé sur le test MVTec chargé sans transformation photométrique. Il ne mesure donc pas directement sa robustesse aux changements d’éclairage. Les résultats détaillés sont dans `notebooks/resultats_B4/resultats_B4.csv`.

### Dérive photométrique — notebook 02

Le notebook 02 suit les changements de moyenne et d’écart-type des représentations `layer2` et `layer3`, puis les met en relation avec la variation de l’AUROC et de l’AU-PRO. Le tableau résume, par catégorie, la moyenne des corrélations de Spearman des deux couches sur les 15 conditions modifiées :

| Catégorie | Dérive moyenne ↔ ΔAUROC | Dérive écart-type ↔ ΔAUROC | Dérive moyenne ↔ ΔAU-PRO | Dérive écart-type ↔ ΔAU-PRO |
| :--- | ---: | ---: | ---: | ---: |
| Bottle | −0,061 | −0,034 | −0,872 | −0,843 |
| Carpet | −0,941 | −0,963 | −0,947 | −0,940 |
| Metal nut | −0,432 | −0,649 | −0,736 | −0,852 |

La relation négative est la plus forte pour `carpet`, en détection comme en localisation. Pour `bottle`, la dérive est peu associée au classement AUROC, mais elle suit nettement les pertes d’AU-PRO. Ces corrélations sont descriptives, calculées sur 15 conditions par catégorie ; elles ne démontrent pas une causalité.

Le seuil Vanilla fixé sur la validation source peut aussi produire un FPR très différent selon la transformation : pour `bottle`, il atteint 100 % sous luminosité forte et sous ombrage fort ; pour `carpet`, il atteint 85,7 % sous gamma fort. Le notebook calcule aussi un F1 avec un seuil optimal choisi sur le jeu de test : cet « oracle » sert uniquement à diagnostiquer l’effet du seuil et ne constitue pas une performance déployable, car il utilise les étiquettes du test.

### Toutes les métriques sous changements photométriques

Les valeurs ci-dessous moyennent les 15 conditions transformées et les trois catégories. B4 n’a pas encore été testé sur ces conditions. Les métriques pixel et l’AP ne sont pas enregistrées par B2/B3 ; le TPR n’est pas enregistré par B1.

| Méthode | AUROC image | AP image | TPR | FPR | F1 | AUROC pixel | AU-PRO |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Vanilla | 0,8770 | 0,9627 | 0,7967 | 0,2261 | 0,8451 | 0,9437 | 0,8769 |
| B1 | 0,8707 | 0,9589 | — | 0,1523 | 0,7693 | 0,9493 | 0,8771 |
| B3 | 0,8770 | — | 0,5313 | **0,0461** | 0,6549 | — | — |
| B2-a | 0,8467 | — | 0,7595 | 0,2231 | 0,8226 | — | — |
| B2-a + B3 | 0,8467 | — | 0,4719 | 0,0526 | 0,5817 | — | — |
| B2-b | 0,8659 | — | **0,8611** | 0,3548 | **0,8728** | — | — |
| B2-b + B3 | 0,8659 | — | 0,4198 | 0,0522 | 0,5538 | — | — |
| B4 | — | — | — | — | — | — | — |

### Changements photométriques — notebook 03

Le tableau suivant donne les écarts moyens B1 − Vanilla sur les trois catégories et les trois intensités de chaque famille. Les valeurs sont en points de pourcentage ; un ΔFPR négatif signifie moins de fausses alertes avec B1.

| Transformation | Δ AUROC image | Δ FPR | Δ F1 |
| :--- | ---: | ---: | ---: |
| Luminosité | +1,65 | −14,24 | −8,94 |
| Contraste | +0,21 | −1,24 | −9,92 |
| Gamma | −2,81 | −4,70 | −5,10 |
| Température | −1,84 | −10,42 | −4,85 |
| Ombrage | −0,36 | −6,31 | −9,10 |
| **Moyenne des 15 conditions** | **−0,63** | **−7,38** | **−7,58** |

B1 réduit le FPR moyen pour les cinq familles, surtout sous luminosité. Son AUROC ne progresse que sous luminosité et contraste, et son F1 baisse dans chaque famille. B1 n’est donc pas un gain global : il échange une partie de la détection contre moins de fausses alertes.

B3 seul conserve le classement Vanilla (donc le même AUROC) et ajuste le seuil : le FPR moyen passe d’environ 22,6 % à 4,6 %, avec une baisse du TPR et du F1. B2-b sans B3 détecte davantage de défauts en moyenne, mais son FPR monte à 35,5 %. Les combinaisons avec B3 ramènent le FPR moyen près de 5 %, au prix d’un TPR plus faible. Le seuil B3 dépasse toutefois 5 % dans 9 des 45 couples catégorie-condition transformée ; les variantes B2-a + B3 et B2-b + B3 le dépassent respectivement dans 15 et 13 cas. La moyenne ne garantit donc pas le niveau visé pour chaque catégorie et éclairage. B4 n’a pas de résultat sur ces tests photométriques dans les artefacts actuels.

### Comment combiner les méthodes

Les briques n’agissent pas toutes au même endroit du pipeline : B1 enrichit la banque mémoire avec des vues photométriques, B4 adapte les embeddings avec un adaptateur appris sur des normales source, B2 transforme les embeddings avant le score k-NN, et B3 choisit un seuil à partir de scores normaux de calibration. Une composition possible est donc :

```text
B1 ou B4 → B2 facultatif → score k-NN → seuil B3 facultatif
```

B1 et B4 sont d’abord à comparer comme deux options d’adaptation ; les empiler tout de suite risque de cumuler deux corrections photométriques sans preuve de gain. B2 doit être recalculé dans l’espace de caractéristiques effectivement utilisé : si B4 est choisi, les statistiques source et la banque k-NN doivent être produites après l’adaptateur. B3 peut ensuite calibrer les scores de n’importe quelle variante, à condition que le modèle, la banque et B2 soient figés avant la calibration.

Le notebook 05 mesure déjà `B2-b + B3` sur le score Vanilla. Sous transformations, cette combinaison obtient un FPR moyen de 5,2 %, mais un TPR de 42,0 % et un F1 de 0,554 ; B3 seul obtient un FPR moyen de 4,6 %, un TPR de 53,1 % et un F1 de 0,655. Dans ces résultats, B2-b n’améliore donc pas le compromis après calibration conformelle. Le FPR dépasse encore 5 % dans 13 des 45 couples catégorie-condition pour `B2-b + B3`.

Pour la suite, les deux expériences les plus informatives sont `B1 + B3` et `B4 + B3`, avec les mêmes splits et la même banque de 256 patchs. B1 a déjà été testé sous éclairages transformés ; B4 a le meilleur AUROC moyen sur le test original, mais n’a pas encore été évalué sur des images transformées. `B4 + B2-b + B3` peut ensuite servir d’ablation pour vérifier si l’alignement cible ajoute quelque chose après B4. Il faut garder `target_test` uniquement pour l’évaluation : réserver 10 normales de `target_calibration` à B2-b, puis les normales restantes à B3, comme dans le protocole du notebook 05.

Le choix dépend de l’objectif. Si la priorité est un FPR proche de 5 %, B3 est le mécanisme de seuil à garder, en acceptant une baisse du TPR. Si la priorité est le F1, B2-b seul est meilleur dans les moyennes transformées actuelles (0,873), mais son FPR moyen de 35,5 % est trop haut pour une contrainte de 5 %. Les nouvelles combinaisons doivent être jugées sur AUROC/AP pour le classement et FPR/TPR/F1 pour le seuil, rapportés par catégorie et condition, pas seulement par moyenne.

### Localisation pixel

Seuls Vanilla et B1 enregistrent des métriques de localisation pixel. Sur les images originales, leurs moyennes macro sont :

| Méthode | AUROC pixel | AU-PRO |
| :--- | ---: | ---: |
| Vanilla | **0,9531** | **0,9016** |
| B1 | 0,9528 | 0,8890 |

Les résultats B2, B3 et B4 ne contiennent pas d’AUROC pixel ni d’AU-PRO ; ils ne permettent donc pas de conclure sur la qualité des cartes de localisation.

### Limites de comparaison

Ces moyennes résument trois catégories et ne remplacent pas les résultats par catégorie. B1 et B2/B3 reportent des métriques de seuil depuis leurs propres expériences ; de petites différences entre leurs lignes Vanilla peuvent venir de leur exécution respective. B3 utilise des normales de calibration cibles distinctes du test. Sa garantie split-conformal porte sur le FPR marginal des normales sous échangeabilité, pas sur la détection des défauts. Enfin, B4 est une ablation d’adaptation contrastive entraînée sur des vues photométriques normales source ; son évaluation enregistrée porte sur le test non transformé.

## 6. Guide d'exécution

### Version finale B2, B3 et B4

La branche `version-finale` ajoute l’alignement diagonal B2, le seuil split-conformal B3 et l’adaptateur résiduel B4. Exécuter les notebooks dans l’ordre `01_patchcore_vanilla.ipynb`, `05_B2_B3.ipynb`, puis `04_B4.ipynb`. Le notebook B2/B3 utilise les splits enregistrés dans `notebooks/artifacts_baseline/splits/`; les normales `target_calibration` restent distinctes de `target_test`. B2-b utilise 10 normales cibles pour estimer les statistiques, puis les autres normales de calibration pour B3. Les seuils fixes source sont calculés avec `source_val`.

À α = 5 %, le seuil conformel fini-sample est fini uniquement à partir de 19 scores de calibration (`ceil((n+1)(1-α)) <= n`). Les splits actuels fournissent 32 à 42 normales cibles : après les 10 images B2, il reste 22 à 32 scores pour B3. Cette garantie est marginale et suppose l’échangeabilité entre calibration et nouvelles images normales sous la même condition d’éclairage ; elle ne garantit pas le classement des défauts ni un FPR conditionnel par catégorie de défaut.

Le budget de banque de 256 patchs reste le réglage pilote commun aux méthodes, pas un optimum établi. B4 est une ablation optionnelle apprise uniquement sur des images normales source : vues photométriques appariées, backbone gelé, projection résiduelle 1×1 et perte contrastive InfoNCE. Son résultat doit être comparé au même budget mémoire et au même split. Les notebooks ne doivent être présentés comme des résultats exécutés que lorsqu’ils ont été relancés dans l’environnement PyTorch du projet.

### Lancement avec Docker Compose

Pour démarrer l'ensemble de l'environnement (JupyterLab, MLflow, API FastAPI) :

```bash
docker compose -f infra/docker-compose.yaml up -d --build
```

Services exposés :
- **JupyterLab :** [http://localhost:8888](http://localhost:8888)
- **MLflow Tracking UI :** [http://localhost:5000](http://localhost:5000)
- **FastAPI Health & API :** [http://localhost:8000](http://localhost:8000)

### Exécution du Notebook Baseline

1. Ouvrez JupyterLab sur [http://localhost:8888](http://localhost:8888).
2. Lancez le notebook [01_patchcore_baseline_cpu_mlflow.ipynb](file:///home/elmerahykhadija/Desktop/projects/LightShift-PatchCore-Project/notebooks/01_patchcore_baseline_cpu_mlflow.ipynb).
3. Les cellules construisent les banques mémoires dans `models/`, exécutent l'évaluation et enregistrent les métriques ainsi que les courbes dans `notebooks/artifacts_baseline/` et dans MLflow.
