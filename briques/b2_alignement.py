import numpy as np

EPS = 1e-6   # petit nombre pour éviter une division par 0

def calculer_stats(patchs):
 
    patchs = np.asarray(patchs, dtype=np.float32)
    return patchs.mean(axis=0), patchs.std(axis=0) + EPS

def aligner(patchs, mu_cible, sigma_cible, mu_source, sigma_source):
    
    patchs = np.asarray(patchs, dtype=np.float32)
    return (patchs - mu_cible) / sigma_cible * sigma_source + mu_source

def aligner_instance(patchs, mu_source, sigma_source):
    
    mu_image, sigma_image = calculer_stats(patchs)
    return aligner(patchs, mu_image, sigma_image, mu_source, sigma_source)