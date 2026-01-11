import numpy as np
import time 
from partie1 import find_n, explicit_householder_matrix, generate_normalized_column_vector
import matplotlib.pyplot as plt

def BD(A):
    n, m = A.shape
    Qleft = np.eye(n)
    Qright = np.eye(m)
    BD = A.copy().astype(float)
    
    for i in range(min(n, m)):
        # Construction de Q1, matrice de Householder pour BD[i:n, i]
        pourcentage = (i + 1) / min(n, m) * 100  
        print(f"\t\t  Progression de la transformation BD : {pourcentage:.2f}%", end="\r")
        x = BD[i:, i]
        e1 = np.zeros_like(x)
        e1[0] = np.linalg.norm(x) * (1 if x[0] >= 0 else -1)
        v = x - e1
        v = v / np.linalg.norm(v) if np.linalg.norm(v) != 0 else v
        Q1 = np.eye(n)
        Q1[i:, i:] -= 2 * np.outer(v, v)
        
        Qleft = Qleft @ Q1
        BD = Q1 @ BD
        
        if i < min(n, m) - 1:
            # Construction de Q2, matrice de Householder pour BD[i, (i+1):m]
            x = BD[i, i+1:]
            e1 = np.zeros_like(x)
            e1[0] = np.linalg.norm(x) * (1 if x[0] >= 0 else -1)
            v = x - e1
            v = v / np.linalg.norm(v) if np.linalg.norm(v) != 0 else v
            Q2 = np.eye(m)
            Q2[i+1:, i+1:] -= 2 * np.outer(v, v)
            
            Qright = Q2 @ Qright
            BD = BD @ Q2
        # Vérification de l'invariant : A = Qleft * BD * Qright
        assert np.allclose(A, Qleft @ BD @ Qright), \
            f"Invariant violé à l'itération {i}"
    return Qleft, BD, Qright

#Vérifie que Q est orthogonale
def check_orthogonal(Q, tol=1e-10):
    return np.allclose(Q.T @ Q, np.eye(Q.shape[0]), atol=tol)

#Vérifie que B est bidiagonale (version vectorisée)
def is_bidiagonal(B, tol=1e-10):
    mask = np.zeros(B.shape, dtype=bool)
    np.fill_diagonal(mask, True)
    np.fill_diagonal(mask[:,1:], True)
    return np.allclose(B * ~mask, 0, atol=tol)

# Teste la bidiagonalisation avec chronométrage et vérifications
def test_performance(A):
    print(f"\nMatrice {A.shape[0]}x{A.shape[1]} :")
    
    # Exécution
    start_time = time.time()
    Qleft, bd_matrix, Qright = BD(A)
    exec_time = time.time() - start_time
    
    # Vérifications
    orth_error = max(
        np.linalg.norm(Qleft.T @ Qleft - np.eye(Qleft.shape[0])),
        np.linalg.norm(Qright.T @ Qright - np.eye(Qright.shape[0]))
    )
    
    mask = np.triu(np.ones(bd_matrix.shape, dtype=bool), -1)
    bidiag_error = np.max(np.abs(bd_matrix * ~mask))
    
    reconstr_error = np.linalg.norm(A - Qleft @ bd_matrix @ Qright)
    
    # Résultats
    print(f"Temps : {exec_time:.2f}s")
    print(f"Erreur orthogonalité : {orth_error:.1e}")
    print(f"Erreur bidiagonale : {bidiag_error:.1e}")
    print(f"Erreur reconstruction : {reconstr_error:.1e}")

if __name__ == "__main__":
    np.random.seed(42)
    
    # Matrice carrée moyenne
    test_performance(np.random.rand(100, 100))
    
    # Matrice rectangulaire grande
    test_performance(np.random.rand(200, 150))
    
    # Matrice très grande
    test_performance(np.random.rand(300, 300))
    
    # Matrice creuse (95% de zéros)
    sparse = np.random.rand(200, 200)
    sparse[np.random.rand(200, 200) > 0.05] = 0
    test_performance(sparse)


def tracer_graphique_erreurs():
    sizes = [10, 50, 100, 200, 300]  # Tailles de matrices carrées pour le test
    ortho_errors = []
    bidiag_errors = []
    reconstr_errors = []

    for n in sizes:
        A = np.random.rand(n, n)  # Génération d'une matrice carrée
        Qleft, bd_matrix, Qright = BD(A)
        
        # Calcul des erreurs
        ortho_errors.append(max(
            np.linalg.norm(Qleft.T @ Qleft - np.eye(n)),
            np.linalg.norm(Qright.T @ Qright - np.eye(n))
        ))
        
        mask = ~np.triu(np.ones((n, n), dtype=bool), k=-1)
        bidiag_errors.append(np.max(np.abs(bd_matrix * mask)))
        
        reconstr_errors.append(np.linalg.norm(A - Qleft @ bd_matrix @ Qright))

    # Tracé
    plt.figure(figsize=(10, 6))
    plt.loglog(sizes, ortho_errors, 'o-', label="Erreur d'orthogonalité")
    plt.loglog(sizes, bidiag_errors, 's--', label="Erreur bidiagonale")
    plt.loglog(sizes, reconstr_errors, '^-.', label="Erreur de reconstruction")
    
    plt.xlabel('Taille de la matrice (n)', fontsize=12)
    plt.ylabel('Erreur', fontsize=12)
    plt.title('Évolution des erreurs en fonction de la taille des matrices')
    plt.legend()
    plt.grid(True, which="both", ls="--")
    plt.savefig('img/error_vs_size.png', dpi=300, bbox_inches='tight')
    plt.close()


if __name__ == "__main__":
    tracer_graphique_erreurs()
