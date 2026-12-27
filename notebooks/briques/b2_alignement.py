"""Alignement diagonal des statistiques de patchs (dimension: canaux)."""
import numpy as np

EPS = 1e-6


def _matrice(patchs, nom="patchs"):
    x = np.asarray(patchs, dtype=np.float32)
    if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] == 0:
        raise ValueError(f"{nom} doit être une matrice non vide (patchs, canaux)")
    if not np.isfinite(x).all():
        raise ValueError(f"{nom} contient NaN ou infini")
    return x


def calculer_stats(patchs):
    """Moyennes et écarts-types par canal, calculés sur l'axe des patchs."""
    x = _matrice(patchs)
    return x.mean(axis=0), np.maximum(x.std(axis=0), EPS)


def aligner(patchs, mu_cible, sigma_cible, mu_source, sigma_source):
    """Mappe les statistiques par canal cible vers celles de la source."""
    x = _matrice(patchs)
    mu_cible, sigma_cible = np.asarray(mu_cible), np.asarray(sigma_cible)
    mu_source, sigma_source = np.asarray(mu_source), np.asarray(sigma_source)
    if any(v.shape != (x.shape[1],) for v in (mu_cible, sigma_cible, mu_source, sigma_source)):
        raise ValueError("Chaque vecteur de statistiques doit avoir une valeur par canal")
    if not all(np.isfinite(v).all() for v in (mu_cible, sigma_cible, mu_source, sigma_source)):
        raise ValueError("Les statistiques doivent être finies")
    return (x - mu_cible) / np.maximum(sigma_cible, EPS) * np.maximum(sigma_source, EPS) + mu_source


def aligner_instance(patchs, mu_source, sigma_source):
    """B2-a : stats de l'image courante (patchs x canaux), sans image cible préalable."""
    x = _matrice(patchs)
    mu_image, sigma_image = calculer_stats(x)
    return aligner(x, mu_image, sigma_image, mu_source, sigma_source)
