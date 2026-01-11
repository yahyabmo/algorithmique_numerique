import matplotlib.pyplot as plt
import numpy as np
from math import *
from cholesky import *

def incomplete(A):
    
    if np.array_equal(A, np.array(A).transpose()) == False :
        return "Erreur, matrice non symétrique"
    if np.all(np.linalg.eigvals(A) > 0 ) == False :
        return "Erreur, matrice non définie positive"
    
    t = np.zeros_like(A)
    for i in range(A.shape[1]) :
        for j in range(i, A.shape[0]):
            if A[i][j] != 0:
                if i==j and i > 0 :
                    t[i][i] = sqrt(A[i][i] - np.sum(t[i,1:i]**2))
                    
                else:
                    t[j][i] = A[i][j]
                    
                    if i > 0:
                        for k in range(1, i):
                            t[j][i] -= t[i][k]*t[j][k]
                            
                    t[j][i] /= t[i][i]
    return t

# Creates a plot of size of matrices vs time taken to compute
# cholesky's complete factorization 
def plotting_complete():  
    for plenitude in [(3+i)/10 for i in range(7)]:
        time_curve = []
        x = []
        for taille in range(2,7):
            x.append(taille)
            N0 = generator(taille, plenitude)
            N1 = generator(taille, plenitude)
            N2 = generator(taille, plenitude)
            N3 = generator(taille, plenitude)
            N4 = generator(taille, plenitude)
            N5 = generator(taille, plenitude)
            N6 = generator(taille, plenitude)
            N7 = generator(taille, plenitude)
            N8 = generator(taille, plenitude)
            N9 = generator(taille, plenitude)
            tps = time()
            complete(N0)
            complete(N1)
            complete(N2)
            complete(N3)
            complete(N4)
            complete(N5)
            complete(N6)
            complete(N7)
            complete(N8)
            complete(N9)
            time_curve.append((time()-tps)/10)
        plt.plot(x,time_curve, label=plenitude)
    plt.legend()
    plt.title("Factorisation complète")
    plt.xlabel("Taille de la matrice")
    plt.ylabel("Temps")
    
    plt.show()

def plotting_imcomplete():
    for plenitude in [(3+i)/10 for i in range(7)]:
        time_curve = []
        x = []
        for taille in range(2,7):
            x.append(taille)
            N0 = generator(taille, plenitude)
            N1 = generator(taille, plenitude)
            N2 = generator(taille, plenitude)
            N3 = generator(taille, plenitude)
            N4 = generator(taille, plenitude)
            N5 = generator(taille, plenitude)
            N6 = generator(taille, plenitude)
            N7 = generator(taille, plenitude)
            N8 = generator(taille, plenitude)
            N9 = generator(taille, plenitude)
            tps = time()
            incomplete(N0)
            incomplete(N1)
            incomplete(N2)
            incomplete(N3)
            incomplete(N4)
            incomplete(N5)
            incomplete(N6)
            incomplete(N7)
            incomplete(N8)
            incomplete(N9)
            time_curve.append((time()-tps)/10)
        plt.plot(x,time_curve, label=plenitude)
    plt.legend()
    plt.title("Factorisation incomplète")
    plt.xlabel("Taille de la matrice")
    plt.ylabel("Temps")
    
    plt.show()

#plotting_complete()
#plotting_imcomplete()