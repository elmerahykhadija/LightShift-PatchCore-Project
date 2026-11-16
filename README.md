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

---

## 5. Guide d'exécution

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
