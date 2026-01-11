import numpy as np
import matplotlib.pyplot as plt
import scipy.sparse as sp
import scipy.sparse.linalg as spla

def est_symetrique_definie_pos(A):
    val_propres = np.linalg.eigvals(A)
    return (np.allclose(A, A.T) and np.all(val_propres > 0)) 


# def conjgrad(A, b, x, max_iter=1000): #pour recuperer 1000 valeurs
#     r = b - A @ x
#     p = r.copy()
#     rsold = r @ r
#     res = [np.sqrt(rsold)] 
#     
#     for _ in range(max_iter):
#         Ap = A @ p
#         alpha = rsold / (p @ Ap)
#         x += alpha * p
#         r -= alpha * Ap
#         rsnew = r @ r
#         res.append(np.sqrt(rsnew))
#
#         if (rsnew ** (1/2)) < 10 ** (-10):
#             break
#
#         p = r + (rsnew/rsold)*p
#         rsold = rsnew
#     
#     return x, res


def conjgrad_bis(A, b, x):
    n = len(b)
    r = b - np.dot(A, x)
    p = r
    rsold = np.dot(r.T, r)
    res = [np.sqrt(rsold)] 

    for i in range(n):
        Ap = np.dot(A, p)
        alpha = rsold / (np.dot((p.T), Ap))
        x = x + alpha * p
        r = r - alpha * Ap
        rsnew = np.dot(r.T, r)
        res.append(np.sqrt(rsnew))
        if (rsnew ** (1/2)) < 10 ** (-10):
            break
        p = r + (rsnew / rsold) * p
        rsold = rsnew
    return x, res



# ~~~~~~~~~~~~~~~~~~~ A.x0 = b ~~~~~~~~~~~~~~~~~~~~
n = 1000
A = np.diag(np.linspace(1, 1000, n))
off_diag = 0.5 * np.ones(n-1)
A += np.diag(off_diag, 1) + np.diag(off_diag, -1)
print(est_symetrique_definie_pos(A))

b = np.ones(n)
x0 = np.zeros(n)

# x_sol, residuals_x = conjgrad(A, b, x0, max_iter=1000)
x_sol, residuals_x = conjgrad_bis(A, b, x0)



print(f"Résidu_x à l'itération 1000 : {residuals_x[-1]:.1e}") 
plt.figure(figsize=(12, 6))
plt.semilogy(residuals_x, linewidth=2, label="Matrice A (diagonale + diagonale supérieure et inférieure)")

plt.title(f"Convergence du gradient conjugué (n={n})")
plt.xlabel('Itérations')
plt.ylabel(r"$\sqrt{r}$ (échelle log)")
plt.xlim(0, 1100)  
plt.xticks(np.arange(0, 1001, 100))  
plt.grid(True, alpha=0.3)
plt.legend()
plt.show()

