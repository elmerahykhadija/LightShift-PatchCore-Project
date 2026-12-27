"""Seuil split-conformal pour des scores dont les grandes valeurs sont anormales."""
import math
import numpy as np


def seuil_conforme(cal_scores, alpha=0.05):
    scores = np.asarray(cal_scores, dtype=np.float64).reshape(-1)
    if not 0 < alpha < 1:
        raise ValueError("alpha doit être strictement compris entre 0 et 1")
    if scores.size == 0:
        raise ValueError("Il faut au moins un score normal de calibration")
    if not np.isfinite(scores).all():
        raise ValueError("Les scores de calibration doivent être finis")
    n = scores.size
    k = math.ceil((n + 1) * (1 - alpha))
    # Le quantile conformel fini-sample est +inf si k > n.
    return float(np.inf if k > n else np.partition(scores, k - 1)[k - 1])


 
