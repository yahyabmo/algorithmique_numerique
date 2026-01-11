import numpy as np
import time
import matplotlib.pyplot as plt
from scipy.sparse import random, diags

def generate_sparse_matrix(n, density=0.05):
    X = random(n, n, density=density, data_rvs=np.random.randn, format='csr')

    A = X + X.T
    A = A + n * diags(np.ones(n))
    return A

def cholesky(A):
    n = A.shape[0]
    L = np.zeros_like(A)
    for i in range(n):
        for j in range(i+1):
            s = A[i, j] - sum(L[i, k] * L[j, k] for k in range(j))
            L[i, j] = np.sqrt(s) if i == j else s / L[j, j]
    return L

def gradient_conjugue(A, b, max_iter=1000):
    x = np.zeros_like(b)
    r = b - A @ x
    p = r.copy()
    rsold = r @ r
    for _ in range(max_iter):
        Ap = A @ p
        alpha = rsold / (p @ Ap)
        x += alpha * p
        r -= alpha * Ap
        rsnew = r @ r
        if np.sqrt(rsnew) < 1e-10:
            break
        p, rsold = r + (rsnew / rsold) * p, rsnew
    return x

tailles = [100, 200, 500, 800, 1000]
temps_cholesky, temps_cg = [], []

for n in tailles:
    A_sparse = generate_sparse_matrix(n, density=0.05)
    b = np.random.randn(n)
    
    A_dense = A_sparse.toarray()
    
    # Cholesky
    debut = time.time()
    L = cholesky(A_dense)
    np.linalg.solve(L, b)
    temps_cholesky.append(time.time() - debut)
    
    # Gradient conjugué 
    debut = time.time()
    gradient_conjugue(A_sparse, b)
    temps_cg.append(time.time() - debut)

plt.figure(figsize=(8, 5))
plt.semilogy(tailles, temps_cholesky, 'ro--', label='Cholesky')
plt.semilogy(tailles, temps_cg, 'bs-', label='Gradient Conjugué')
plt.xticks(tailles)
plt.xlabel('Taille de la matrice')
plt.ylabel('Temps (s) - Échelle log')
plt.title('Comparaison des temps de calcul\nMatrices creuses (5% non-zeros)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()
