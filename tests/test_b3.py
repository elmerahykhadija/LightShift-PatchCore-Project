import numpy as np
from notebooks.briques.b3_conformal import seuil_conforme

rng = np.random.default_rng(0)   # générateur aléatoire, graine fixée
alpha, n = 0.05, 50
fpr_list = []

for _ in range(2000):                        # on répète 2000 fois
    cal = rng.normal(50, 10, size=n)         # n scores "normaux" de calibration
    test = rng.normal(50, 10, size=1000)     # 1000 nouveaux scores normaux
    seuil = seuil_conforme(cal, alpha)  # on calcule le seuil avec B3
    fpr_list.append(np.mean(test > seuil))   # part de fausses alarmes

print("FPR moyen :", np.mean(fpr_list))
print("alpha vise :", alpha)