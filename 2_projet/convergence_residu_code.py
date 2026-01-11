import numpy as np
import scipy.sparse.linalg as linalg
import matplotlib.pyplot as plt

def est_symetrique_definie_pos(A):
    val_propres = np.linalg.eigvals(A)
    return (np.allclose(A, A.T) and np.all(val_propres > 0)) 

def densite_matrice(A):
    non_nuls = np.count_nonzero(A)
    densite = non_nuls / (A.shape[0] * A.shape[1])
    return densite


def conjgrad_bis(A, b, x):
    n = len(b)
    r = b - A.dot(x)
    p = r
    rsold = np.dot(r.T, r)
    res = [np.sqrt(rsold)] 

    for i in range(n):
        Ap = A.dot(p)
        alpha = rsold / np.dot(p.T, Ap)
        x = x + alpha * p
        r = r - alpha * Ap
        rsnew = np.dot(r.T, r)
        res.append(np.sqrt(rsnew))
        if np.sqrt(rsnew) < 1e-50:
            break
        p = r + (rsnew / rsold) * p
        rsold = rsnew
    return x, res

n = 1000
density = 0.1 



n = 1000
A = np.diag(np.linspace(1, 1000, n))
off_diag = 0.5 * np.ones(n-1)
A += np.diag(off_diag, 1) + np.diag(off_diag, -1)
print(est_symetrique_definie_pos(A))
print(A)
print("densité A:", densite_matrice(A))
b = np.random.rand(n)
x0 = np.zeros(n)
x, residuals_x = conjgrad_bis(A, b, x0)


def callback_scipy(xk):
    r = b - A.dot(xk)
    residuals_scipy.append(np.linalg.norm(r))

residuals_scipy = []
x_scipy, info = linalg.cg(A, b, x0=x0, callback=callback_scipy, rtol=1e-50)



plt.plot(residuals_x, label="Méthode personnalisée", linewidth=2)
plt.plot(residuals_scipy, label="Méthode intégrée (scipy.cg)", linewidth=2)

plt.xlabel('k itérations')
plt.ylabel(r'$||r_k||$')
plt.yscale('log')
plt.grid(True)
plt.legend()
plt.show()

# # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ second graphe ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~é
# def callback_scipy(xk):
#     r = b2 - A2.dot(xk)
#     residuals_scipy_2.append(np.linalg.norm(r))
#
# A2 = np.array([[4, 1, 2], 
#                [1, 3, 0],
#                [2, 0, 5]])
# b2 = np.array([1, 2, 3])
# x0_2 = np.zeros_like(b2)
#
# x_sol2, residuals_2 = conjgrad_bis(A2, b2, x0_2)
# residuals_scipy_2 = []
# x2_scipy, info2 = linalg.cg(A2, b2, x0=x0_2, callback=callback_scipy, rtol=1e-10)
# plt.plot(residuals_2, label="Méthode personnalisée", linewidth=2)
# plt.plot(residuals_scipy_2, label="Méthode intégrée (scipy.cg)", linewidth=2)
#
#
# plt.xlabel('k itérations')
# plt.ylabel(r'$||r_k||$')
# plt.yscale('log')
# plt.grid(True)
# plt.legend()
# plt.show()

# ~~~~~~~~~~~~~~~~~~~~~~~ troisieme et dernier graphe ~~~~~~~~~~~~~~~~~~~~~~~
def callback_scipy(xk):
    r = b3 - A3.dot(xk)
    residuals_scipy_3.append(np.linalg.norm(r))

A3 = np.array([[10, 2, 3, 4, 0, 0, 0, 0, 0, 0], 
               [2, 20, 1, 0, 0, 0, 0, 0, 0, 0], 
               [3, 1, 30, 0, 0, 0, 0, 0, 0, 0], 
               [4, 0, 0, 40, 1, 0, 0, 0, 0, 0], 
               [0, 0, 0, 1, 50, 2, 0, 0, 0, 0], 
               [0, 0, 0, 0, 2, 60, 3, 0, 0, 0], 
               [0, 0, 0, 0, 0, 3, 70, 4, 0, 0], 
               [0, 0, 0, 0, 0, 0, 4, 80, 5, 0], 
               [0, 0, 0, 0, 0, 0, 0, 5, 90, 6], 
               [0, 0, 0, 0, 0, 0, 0, 0, 6, 100]])

print("A3 est sdp : ", est_symetrique_definie_pos(A3))
print("denisté A3:", densite_matrice(A3))

b3 = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
x0_3 = np.zeros_like(b3)
x_sol3, residuals_3 = conjgrad_bis(A3, b3, x0_3)
residuals_scipy_3 = []
x3_scipy, info3 = linalg.cg(A3, b3, x0=x0_3, callback=callback_scipy, rtol=1e-10)
plt.plot(residuals_3, label="Méthode personnalisée", linewidth=2)
plt.plot(residuals_scipy_3, label="Méthode intégrée (scipy.cg)", linewidth=2)

plt.xlabel('k itérations')
plt.ylabel(r'$||r_k||$')
plt.yscale('log')
plt.grid(True)
plt.legend()
plt.show()




# ~~~~~~~~~~~~~~~~~~~~~~~ correspond à une matrice dense (met en évidence un problème)
def msdp(n, factor=100):
    min_eigenvalue = 1.0 / factor
    max_eigenvalue = 1.0
    eigenvalues = np.linspace(min_eigenvalue, max_eigenvalue, n)
    M = np.random.randn(n,n)
    M = (M + M.T) / 2
    D = np.diag(eigenvalues)
    A = np.dot(np.dot(M, D), M.T)
    return A

def callback_scipy(xk):
    r = b4 - A4.dot(xk)
    residuals_scipy_4.append(np.linalg.norm(r))

A4 = msdp(1000, 10)
print("A4 est sdp : ", est_symetrique_definie_pos(A4))
print("denisté A4:", densite_matrice(A4))

b4 = np.random.rand(1000) 
x0_4 = np.zeros_like(b4) 
x_sol4, residuals_4 = conjgrad_bis(A4, b4, x0_4)
residuals_scipy_4 = []
x4_scipy, info4 = linalg.cg(A4, b4, x0=x0_4, callback=callback_scipy, rtol=1e-10)
plt.plot(residuals_4, label="Méthode personnalisée", linewidth=2)
plt.plot(residuals_scipy_4, label="Méthode intégrée (scipy.cg)", linewidth=2,alpha=0.3)

plt.xlabel('k itérations')
plt.ylabel(r'$||r_k||$')
plt.yscale('log')
plt.grid(True)
plt.legend()
plt.show()
