import numpy as np
from notebooks.briques.b2_alignement import calculer_stats, aligner, aligner_instance

rng = np.random.default_rng(0)              # graine fixée  mêmes résultats à chaque fois
D = 384                                     # 384 caractéristiques comme le vrai modèle

source = rng.normal(10, 2, size=(5000, D))  # éclairage d'origine : moyenne 10 étalement 2
cible  = rng.normal(4, 1, size=(5000, D))   # éclairage sombre   : moyenne 4 étalement 1

mu_s, sig_s = calculer_stats(source)
mu_c, sig_c = calculer_stats(cible[:500])   # B2-b : stats sur qlq images cibles

corrige_b = aligner(cible, mu_c, sig_c, mu_s, sig_s)
corrige_a = aligner_instance(cible, mu_s, sig_s)

print("Avant B2   : moyenne =", round(cible.mean(), 2), "| écart-type =", round(cible.std(), 2))
print("Après B2-b : moyenne =", round(corrige_b.mean(), 2), "| écart-type =", round(corrige_b.std(), 2))
print("Après B2-a : moyenne =", round(corrige_a.mean(), 2), "| écart-type =", round(corrige_a.std(), 2))
print("Objectif   : moyenne = 10 | écart-type = 2")

# Vérification
assert abs(corrige_b.mean() - 10) < 0.1 and abs(corrige_b.std() - 2) < 0.1
assert abs(corrige_a.mean() - 10) < 0.1 and abs(corrige_a.std() - 2) < 0.1
print("\nTest B2 réussi !")