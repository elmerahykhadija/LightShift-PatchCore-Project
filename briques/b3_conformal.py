import math
import numpy as np
# ce code repond au qst : "à partir de quel score on peut dire qu’une pièce est défectueuse ?"
def seuil_conforme(cal_scores, alpha=0.05) :  #alpha cest le taux derreur accepté
        scores = np.sort(np.asarray(cal_scores))  #np sort trie du plus petit au plus grand
        n = len(scores)
        k = math.ceil((n + 1) * (1 - alpha) - 1e-9)
        if k > n:             
          return np.inf 
 
        return scores[k - 1] 


 
