import numpy as np
import scipy.linalg
import matplotlib.pyplot as plt
from cholesky import complete 
from partie2 import conjgrad  

N = 20
h = 1 / (N + 1) 


A = np.zeros((N**2, N**2)) 
F = np.ones(N**2) * h**2  

for i in range(N**2):
    A[i, i] = -4 
    if i % N != 0: 
        A[i, i - 1] = 1
    if (i + 1) % N != 0: 
        A[i, i + 1] = 1
    if i >= N: 
        A[i, i - N] = 1
    if i < N**2 - N:  
        A[i, i + N] = 1


if np.allclose(A, A.T) and np.all(np.linalg.eigvals(-A) > 0):
    print("Cholesky applicable sur -A")
    L = complete(-A)
    y = np.linalg.solve(L, -F)
    T_cholesky = np.linalg.solve(L.T, y)
else:
    L = complete(A)
    y = np.linalg.solve(L, F)
    T_cholesky = np.linalg.solve(L.T, y)

# Résolution avec le gradient conjugué
x0 = np.zeros_like(F)
T_conjgrad = conjgrad(A, F, x0)

# Résolution avec scipy
T_scipy = scipy.linalg.solve(A, F)

# Calcul des erreurs
error_cholesky = np.linalg.norm(T_scipy - T_cholesky)
error_conjgrad = np.linalg.norm(T_scipy - T_conjgrad)

print(f"\nErreur (Cholesky vs scipy.linalg.solve): {error_cholesky:.3f}")
print(f"Erreur (Gradient Conjugué vs scipy.linalg.solve): {error_conjgrad:.3f}")


T_cholesky_grid = T_cholesky.reshape(N, N)
T_conjgrad_grid = T_conjgrad.reshape(N, N)
T_scipy_grid = T_scipy.reshape(N, N)


def plot_heatmap(T, title):
    plt.figure(figsize=(6, 5))
    plt.imshow(T, cmap="hot", origin="lower", extent=[0, 1, 0, 1])
    plt.colorbar(label="Température")
    plt.title(title)
    plt.xlabel("x")
    plt.ylabel("y")
    plt.show()


plot_heatmap(T_cholesky_grid, "Chaleur - Cholesky")
plot_heatmap(T_conjgrad_grid, "Chaleur - Gradient Conjugué")
plot_heatmap(T_scipy_grid, "Chaleur - Scipy (Référence)")
