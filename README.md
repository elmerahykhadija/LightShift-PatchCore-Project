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

## 5. Comparaison des notebooks et analyse

Les résultats disponibles couvrent trois expériences : la baseline Vanilla (`01_patchcore_vanilla.ipynb`), la comparaison Vanilla/B1 et les changements photométriques (`03_B1_patchcore.ipynb`), ainsi qu'une analyse exploratoire des dérives photométriques (`02_photometric_shifts.ipynb`). Les métriques détaillées de B1 se trouvent dans `notebooks/resultats_B1/resultats_Vanilla_B1.csv` ; celles de la baseline sont dans `notebooks/artifacts_baseline/metrics/baseline_results.csv`.

### Vanilla et B1 sur les images originales

| Catégorie | Modèle | AUROC image | AP image | AUROC pixel | AU-PRO |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Bottle | Vanilla | 0,9762 | 0,9913 | 0,9754 | 0,9416 |
| Bottle | B1 | **0,9794** | **0,9939** | 0,9726 | 0,9382 |
| Carpet | Vanilla | **0,9081** | **0,9708** | **0,9786** | **0,9240** |
| Carpet | B1 | 0,8812 | 0,9618 | 0,9766 | 0,9079 |
| Metal nut | Vanilla | **0,8294** | **0,9524** | 0,9054 | **0,8394** |
| Metal nut | B1 | 0,7962 | 0,9427 | **0,9091** | 0,8209 |

B1 améliore légèrement la détection d'image sur `bottle` (+0,32 point d'AUROC), mais Vanilla reste meilleur sur `carpet` et `metal_nut` (respectivement +2,69 et +3,32 points). Pour la localisation, B1 gagne 0,37 point d'AUROC pixel sur `metal_nut`, tandis que Vanilla obtient un AU-PRO supérieur dans les trois catégories. Sur ces images originales, B1 n'apporte donc pas d'amélioration globale uniforme.

### Sensibilité aux changements photométriques

Le notebook 03 compare les deux banques sur des tests avec luminosité, contraste, gamma, température de couleur et ombrage modifiés, à trois intensités. Les tendances ci-dessous sont des moyennes non pondérées sur les trois catégories, exprimées en points de métrique (100 × différence de score entre B1 et Vanilla). Elles résument les résultats de `resultats_Vanilla_B1.csv`, sans prétendre remplacer l'examen par catégorie.

| Changement / intensité | Δ AUROC image B1−Vanilla | Δ AUROC pixel B1−Vanilla | Δ AU-PRO B1−Vanilla |
| :--- | ---: | ---: | ---: |
| Luminosité forte | **+4,60** | **+1,71** | **+1,82** |
| Contraste fort | **+1,67** | **+1,30** | **+1,74** |
| Ombrage fort | −0,02 | **+1,78** | **+2,88** |
| Gamma moyen | −4,35 | +0,39 | −0,59 |
| Température forte | −2,07 | −0,02 | −0,84 |

Les gains de B1 sont les plus nets sous forte luminosité et fort contraste, notamment pour la détection d'image. Sous fort ombrage, le gain moyen concerne surtout la localisation (AU-PRO), sans gain de détection. Les transformations gamma dégradent en moyenne davantage l'AUROC image de B1 que celle de Vanilla. L'effet dépend toutefois beaucoup de la catégorie et du niveau : il ne faut pas conclure qu'une banque est systématiquement plus robuste à tous les changements.

### Ce que montrent les autres notebooks

- `01_patchcore_vanilla.ipynb` retrouve les résultats de la baseline du tableau initial (83 images de test pour `bottle`, 117 pour `carpet`, 115 pour `metal_nut`). Les valeurs sont cohérentes avec les artefacts exportés.
- `02_photometric_shifts.ipynb` génère des exemples transformés et étudie les écarts de représentations (`layer2`, `layer3`) en relation avec les variations de détection et de localisation. Il s'agit d'une analyse exploratoire de dérive, pas d'un protocole distinct de comparaison des banques à retenir comme score de référence.
- `04_B4.ipynb` ne contient pas de sorties de métriques enregistrées dans le notebook ni de fichier de résultats associé dans le dépôt. Il n'est donc pas possible d'en faire une comparaison quantitative sur la base des artefacts actuels.

### Interprétation et limites

Les chiffres mesurent les performances sur trois catégories MVTec et ne suffisent pas à établir une robustesse générale. Les mesures B1 sont par catégorie et par condition ; les moyennes du tableau sont non pondérées, et les transformations fortes peuvent produire des variations importantes selon la catégorie. L'AUROC image mesure le classement des images normales/anormales, tandis que l'AUROC pixel et l'AU-PRO évaluent la localisation ; une hausse de l'une ne garantit pas une hausse des autres. Pour reproduire ou approfondir la comparaison, utiliser les splits et CSV déjà enregistrés plutôt que comparer des exécutions reposant sur des séparations de données différentes.

---

## 6. Guide d'exécution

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
