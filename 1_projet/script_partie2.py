import math
import matplotlib.pyplot as plt

def log2_sur(p):
    n = 1
    s = 0
    tab_erreurs = []
    tab_sommes = []
    while n <= 10 ** (p + 1):
        tab_erreurs.append(abs(math.log(2) - s)/abs(math.log(2)))
        tab_sommes.append(s)
        s += ((-1) ** (n + 1)) / n
        n += 1
    somme_finale = s
    erreur_finale = abs(math.log(2) - s)/abs(math.log(2))
    return somme_finale, erreur_finale, tab_sommes, tab_erreurs



p = 4
somme_finale, erreur_finale, tab_sommes, tab_erreurs = log2_sur(p)

#plt.plot(tab_sommes, label="somme")
#plt.axhline(somme_finale, color='red', linestyle='--', label="somme finale")
plt.plot(tab_erreurs, label="erreur")
plt.axhline(erreur_finale, color='red', linestyle='--', label="erreur finale")

plt.yscale("log")  # Logarithmic scale for better visualization
plt.xlabel("Itération (n)")
plt.ylabel("Erreur")

plt.legend()
plt.show()
