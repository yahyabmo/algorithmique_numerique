import numpy as np
import matplotlib.pyplot as plt
import time
import scipy.sparse as sp
import scipy.sparse.linalg as spla



"""
function x = conjgrad(A, b, x)
    r = b - A * x;
    p = r;
    rsold = r' * r;

    for i = 1:length(b)
        Ap = A * p;
        alpha = rsold / (p' * Ap);
        x = x + alpha * p;
        r = r - alpha * Ap;
        rsnew = r' * r;
        if sqrt(rsnew) < 1e-10
            break
        end
        p = r + (rsnew / rsold) * p;
        rsold = rsnew;
    end
end
"""




# Par quels aspects cette implémentation ne respecte t’elle pas des standards de codage très sains ?
"""
Il manque de la documentation en amont de la fonction pour savoir de quoi elle parle.
Les entrées et sortie ne sont pas explicitées.
Rajouter des assertions en début pour vérifier les bonnes dimensions des entrées. On peut également vérifier que A est SDP.
De plus, vérifier la division par zero peut être raisonnable.
"""

# Par quel aspect cette méthode est-elle différente de la méthode décrite mathématiquement dans la section précédente ? Quel est le gain de complexité occasionné ? Est-il systématique ?
"""
La méthode de décomposition de Cholesky nécessite de stocker la matrice A et dde factoriser la matrice T qui est en ordre de complexité O(n^3)
Tandis que la méthode du gradient conjugué est plus itérative qui nécessite pas de stoccker la matrice A. Elle utilise des produits
matrice-vecteur pour converger vers le vecteur solution x.

Gain de complexité occasionné de la méthode du gradient conjugué:
    Coûts : 
        - produit matrice-vecteur A*x qui est en O(d_a) avec d_a, le nombre de non-zeros d de A. (complexité venant de la page 64 de la diapositive du projet 2).
        - parcours d'une boucle de taille n (taille de b) car gradient conjugué converge en n pour une matrice n*n.
On obtient une complexité en O(d_a * n), donc de l'ordre de O(n^2).

--> Le gradient conjugué est avantageux car il exploite directement la structure de A et 
requiert en général des opérations moins coûteuses par itération.


Mais le gain n'est pas systématique. En effet, il dépend de:
    - la structure de A 
    - le critère d'arrêt

En effet, pour des grandes matrices creuses, car chaque itération nécessite qu'un produit matrice-vecteur, ce qui réduit le coût 
comparé à une factorisation complète (méthode de Cholesky)
Et si l'on choisit une précision trop élevée, le nombre d'itérations nécessaires pour atteindre une précision donnée peut beucoup augmenter, 
ce qui réduit l'avantage en termes de complexité.
"""

##################### Etudier la convergence du résidu selon différentes entrées (structure de A) et du critère d'arrêt (qui va faire augmenter/diminuer les itérations)


# a parler dans le rapport
# convergence du résidus (en terme d'itération) doit être inférieur au nombre d'éléement du vecteur b (soit n éléments)
# on va comparer avec notre convergence et on va voir qu'on va pas réussir à avoir moins d'itérations que n
# Parler aussi du critère d'arrêt et dire pourquoi il est tel quel?
#  -> ça pourrait être a cause des flottants (précision)




#implémation du gradient conjugué
def conjgrad(A, b, x):
    r = b - np.dot(A, x)
    p = r
    rsold = np.dot(r.T, r)

    for i in range(len(b)):
        Ap = np.dot(A, p)
        alpha = rsold / (np.dot((p.T), Ap))
        x = x + alpha * p
        r = r - alpha * Ap
        rsnew = np.dot(r.T, r)
        if (rsnew ** (1/2)) < 10 ** (-10):
            break
        p = r + (rsnew / rsold) * p
        rsold = rsnew
    return x




A1 = np.array([[4, 1], 
               [1, 3]])
b1 = np.array([1, 2])
x0_1 = np.zeros_like(b1)
x_sol1 = conjgrad(A1, b1, x0_1)

print("Solution trouvée pour A1 et b1:", x_sol1)
print("Vérification A1 * x_sol1:", np.dot(A1, x_sol1))


A2 = np.array([[4, 1, 2], 
               [1, 3, 0],
               [2, 0, 5]])
b2 = np.array([1, 2, 3])
x0_2 = np.zeros_like(b2)
x_sol2 = conjgrad(A2, b2, x0_2)

print("Solution trouvée pour A2 et b2:", x_sol2)
print("Vérification A2 * x_sol2:", np.dot(A2, x_sol2))


A3 = np.array([[4, 1, 2, 0], 
               [1, 3, 0, 1],
               [2, 0, 5, 2],
               [0, 1, 2, 4]])
b3 = np.array([1, 2, 3, 4])
x0_3 = np.zeros_like(b3)
x_sol3 = conjgrad(A3, b3, x0_3)

print("Solution trouvée pour A3 et b3:", x_sol3)
print("Vérification A3 * x_sol3:", np.dot(A3, x_sol3))
# print("BOOL Vérification A3 * x_sol3:", np.allclose(np.dot(A3, x_sol3), b3))


def est_symetrique_definie_pos(A):
    val_propres = np.linalg.eigvals(A)
    return (np.allclose(A, A.T) and np.all(val_propres > 0)) 




def msdp(n, factor=100):
    min_eigenvalue = 1.0 / factor
    max_eigenvalue = 1.0
    eigenvalues = np.linspace(min_eigenvalue, max_eigenvalue, n)
    M = np.random.randn(n,n)
    M = (M + M.T) / 2
    D = np.diag(eigenvalues)
    A = np.dot(np.dot(M, D), M.T)
    return A



# BONUS future comparaison avec la méthode de cholesky
def generate_sparse_sdp_matrix(n, density=0.05):
    """Génère une matrice creuse symétrique définie positive de taille n x n."""
    A = sp.random(n, n, density=density)
    A = (A + A.T) / 2         
    A = A + n * sp.eye(n)    
    return A

def generate_dense_sdp_matrix(n):
    """Génère une matrice dense symétrique définie positive de taille n x n."""
    A = np.random.randn(n, n)
    A = (A + A.T) / 2       
    A += n * np.eye(n)     
    return A

def generate_column_vector(n):
    """Génère un vecteur colonne de taille n."""
    return np.random.randn(n, 1)

sparse_sdp_matrices = [generate_sparse_sdp_matrix(1000) for _ in range(3)]
dense_sdp_matrices = [generate_dense_sdp_matrix(1000) for _ in range(3)]

column_vectors_100 = [generate_column_vector(1000) for _ in range(3)]
column_vectors_30 = [generate_column_vector(1000) for _ in range(3)]

sparse_exec_times = []
dense_exec_times = []
print("Temps d'exécution pour les matrices 1000x1000 :")
for i in range(3):
    A = sparse_sdp_matrices[i].toarray() 
    b = column_vectors_100[i].squeeze() 
    x0 = np.zeros_like(b) 
    start_time = time.time()
    x_sol = conjgrad(A, b, x0)
    exec_time = time.time() - start_time
    sparse_exec_times.append(exec_time)
    print(f"  Matrice {i+1} : {exec_time:.6f} secondes")
    print("BOOL Vérification A * x_sol = b:", np.allclose(np.dot(A, x_sol), b))


print("\nTemps d'exécution pour les matrices 1000x1000 :")
for i in range(3):
    A = dense_sdp_matrices[i]
    b = column_vectors_30[i].squeeze()
    x0 = np.zeros_like(b) 
    start_time = time.time()
    x_sol = conjgrad(A, b, x0)
    exec_time = time.time() - start_time
    dense_exec_times.append(exec_time)
    print(f"  Matrice {i+1} : {exec_time:.6f} secondes")
    print("BOOL Vérification A * x_sol = b:", np.allclose(np.dot(A, x_sol), b))






plt.figure(figsize=(10, 6))

plt.plot([1, 2, 3], sparse_exec_times, marker='o', label='Matrices creuses 1000x1000', color='b')

plt.plot([1, 2, 3], dense_exec_times, marker='o', label='Matrices denses 1000x1000', color='g')

plt.xlabel('Numéro de la matrice')
plt.ylabel("Temps d'exécution (secondes)")
plt.title("Comparaison des temps d'exécution pour différentes matrices")
plt.legend()
plt.xticks([1, 2, 3], ['Matrice 1', 'Matrice 2', 'Matrice 3'])

plt.show()

