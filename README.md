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
    ├── 01_patchcore_vanilla.ipynb              # PatchCore Vanilla et métriques communes
    ├── 02_photometric_shifts.ipynb             # Sensibilité aux changements photométriques
    ├── 03_B1_patchcore.ipynb                    # Banque mémoire enrichie B1
    ├── 05_B2_B3.ipynb                           # Alignement B2 et seuil B3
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

Cette comparaison couvre Vanilla (notebooks 01/02), B1 (notebook 03), et B2/B3 (notebook 05). Elle utilise les CSV enregistrés sous `notebooks/resultats_B1/` et `notebooks/resultats_B3/`. Les moyennes sont macro sur `bottle`, `carpet` et `metal_nut`. Le tableau « éclairages modifiés » moyenne les 15 transformations (cinq familles × trois niveaux), sans inclure l’original.

Les huit mesures communes sont calculées ainsi : AUROC et AP évaluent le classement des images ou des pixels; F1, FPR et TPR évaluent la décision image au seuil indiqué/calibré; AU-PRO évalue la localisation des défauts. Les taux sont exprimés entre 0 et 1. Une valeur de TPR de 0,53 signifie que 53 % des images défectueuses sont détectées.

### Images à éclairage original

| Méthode | AUROC image | AP image | F1 image | FPR image | TPR image | AUROC pixel | AP pixel | AU-PRO pixel |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Vanilla | 0,9046 | 0,9715 | **0,8868** | 0,1058 | 0,8251 | 0,9531 | 0,6185 | **0,9016** |
| B1 | 0,8856 | 0,9661 | 0,8202 | 0,1089 | 0,7354 | 0,9528 | 0,5901 | 0,8890 |
| B3 | 0,9046 | 0,9715 | 0,6475 | **0,0390** | 0,5129 | 0,9531 | 0,6185 | 0,9016 |
| B2-a | 0,8746 | 0,9567 | 0,8315 | 0,1232 | 0,7524 | 0,9413 | 0,5904 | 0,8836 |
| B2-a + B3 | 0,8746 | 0,9567 | 0,6181 | 0,0628 | 0,5063 | 0,9413 | 0,5904 | 0,8836 |
| B2-b | 0,8938 | 0,9659 | **0,8928** | 0,1701 | **0,8513** | 0,9531 | **0,6236** | 0,8407 |
| B2-b + B3 | 0,8938 | 0,9659 | 0,5367 | 0,0271 | 0,3746 | 0,9531 | 0,6236 | 0,8407 |

### Éclairages modifiés

| Méthode | AUROC image | AP image | F1 image | FPR image | TPR image | AUROC pixel | AP pixel | AU-PRO pixel |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Vanilla | 0,8770 | 0,9627 | **0,8451** | 0,2261 | 0,7970 | 0,9437 | **0,5815** | 0,8769 |
| B1 | 0,8707 | 0,9589 | 0,7693 | 0,1523 | 0,6854 | **0,9493** | 0,5765 | **0,8771** |
| B3 | 0,8770 | 0,9627 | 0,6549 | **0,0461** | 0,5313 | 0,9437 | **0,5815** | 0,8769 |
| B2-a | 0,8467 | 0,9470 | 0,8226 | 0,2231 | 0,7595 | 0,9332 | 0,5486 | 0,8622 |
| B2-a + B3 | 0,8467 | 0,9470 | 0,5817 | 0,0526 | 0,4719 | 0,9332 | 0,5486 | 0,8622 |
| B2-b | 0,8659 | 0,9561 | **0,8728** | 0,3548 | **0,8611** | 0,9431 | 0,5683 | 0,7411 |
| B2-b + B3 | 0,8659 | 0,9561 | 0,5538 | 0,0522 | 0,4198 | 0,9431 | 0,5683 | 0,7411 |

### Lecture des résultats

- **B3** est le choix mesuré le plus adapté si l’objectif prioritaire est de limiter les fausses alarmes : sous éclairages modifiés, le FPR moyen est 0,0461, contre 0,2261 pour Vanilla. Le TPR baisse de 0,7970 à 0,5313.
- **B2-b** conserve le meilleur F1 moyen et le meilleur TPR sous transformations, mais son FPR moyen (0,3548) est trop élevé pour une cible de 5 %.
- **B2-a + B3** et **B2-b + B3** ramènent le FPR moyen près de 5 %, avec un TPR plus faible que B3 seul. Leur FPR reste légèrement au-dessus de 0,05 en moyenne; il faut donc examiner chaque catégorie et condition avant de traiter α = 0,05 comme atteint.
- **B1** baisse le FPR moyen de 0,2261 à 0,1523 face à Vanilla, mais réduit aussi AUROC image, TPR et F1 moyens. Ses métriques pixel restent proches de Vanilla.
- **B1 + B3** n’a pas été évalué. C’est une expérience possible, pas une conclusion des résultats actuels.

B2-b utilise 10 images cibles normales pour estimer l’alignement; les autres normales cibles servent à calibrer B3. Les images `target_test` restent réservées à l’évaluation. Les tableaux sont des moyennes macro : ils ne prouvent pas que le FPR cible est respecté pour chaque catégorie, transformation et intensité. Les valeurs viennent des CSV actuellement présents; relancer les notebooks régénère ces fichiers avec les cellules mises à jour.

## 6. Guide d'exécution

Exécuter les notebooks selon le besoin :

1. `01_patchcore_vanilla.ipynb` construit et évalue la référence Vanilla.
2. `02_photometric_shifts.ipynb` mesure l’effet des transformations photométriques sur Vanilla.
3. `03_B1_patchcore.ipynb` compare la mémoire B1 à Vanilla.
4. `05_B2_B3.ipynb` compare l’alignement B2, le seuil B3 et leurs combinaisons.

Les évaluations enregistrent les huit métriques image/pixel dans leurs CSV de résultats. Les splits de calibration et de test sont distincts. Il faut relancer les cellules d’évaluation après modification d’un notebook pour produire des CSV à jour.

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
2. Lancez le notebook [01_patchcore_vanilla.ipynb](notebooks/01_patchcore_vanilla.ipynb).
3. Les cellules construisent les banques mémoires dans `models/`, exécutent l'évaluation et enregistrent les métriques ainsi que les courbes dans `notebooks/artifacts_baseline/` et dans MLflow.
