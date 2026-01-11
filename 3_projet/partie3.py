from partie1 import find_n
from partie2 import BD
# QR disproportionée avec numpy.linalg.qr car ?? (prof la dit)
import numpy as np
import matplotlib.pyplot as plt
import time


#Donne le S diagonal
def diag(S):
    n, m = S.shape
    A=S.copy()
    for i in range(n):
        for j in range(m):
            if i != j :
                A[i,j]=0
    return A

#return le nombre des coefficients non diagonal <tol
def num_horsdiag(A):
    sum=0
    m,n=A.shape
    tol = 1e-10  # ou une autre valeur adaptée
    for i in range(m):
        for j in range(n):
            if i != j and abs(A[i, j]) > tol:
                sum+=1
    return sum

#SVD avec numpy
def SVD_numpy(A):
    m,n = A.shape
    U=np.eye(m)
    V=np.eye(n)
    S = A.copy().astype(float)
    i=0
    #for i in range(min(n,m)):
    a=num_horsdiag(S)
    for i in range(1000):
        #print(f"\t\t  nombre d'iteration : {i+1}/{1000}. nombre des coefficient non null hors diagonal pour S : {num_horsdiag(S)}/{n*m-min(n,m)}", end="\r") 
        #complete pour avoir Q1 carre
        progress = (f"\r                     Nombre d'itération : {i+1}/1000. "
                    f"Nbre coeff hors-diag non null : "
                    f"{num_horsdiag(S)}/{n*m - min(n,m)}   ")
        
        print(progress, end="", flush=True)
        Q1, R1=np.linalg.qr(np.transpose(S), mode='complete')
        Q2, R2=np.linalg.qr(np.transpose(R1), mode='complete')
        S=R2
        U=U@Q2
        V=Q1.T@V
        #assert np.allclose(A, U @ S @ V, atol=1e-10), f"Invariant non respecté à l'itération {i}"
    
    return (U,S,V)

#QR vue en cours
def QR(A):
    m, n = A.shape
    R = np.copy(A)
    Q = np.eye(m)

    for k in range(min(m,n)):
        x = R[k:, k] 

        e1 = np.zeros_like(x)
        normx = np.linalg.norm(x)
        sign = 1.0 if x[0] >= 0 else -1.0
        e1[0] = sign * normx
        # u = x + sign*||x|| * e1
        u = x + e1

        v = u / np.linalg.norm(u)
        R_sub = R[k:, k:]  # bloc à transformer
        w = 2 * np.dot(v.reshape(-1, 1), np.dot(v, R_sub).reshape(1, -1))
        R[k:, k:] = R_sub - w

        Q_sub = Q[k:, :]
        wQ = 2 * np.dot(v.reshape(-1, 1), np.dot(v, Q_sub).reshape(1, -1))
        Q[k:, :] = Q_sub - wQ


    Q = Q.T

    return Q, R
    
#SVD avec le QR vue en cours        
def SVD_opti(A):
    m,n = A.shape
    U=np.eye(m)
    V=np.eye(n)
    S=A.copy()
    for i in range(1000):
        print(f"Iteration : {i}", end="\r")
        Q1, R1=QR(S.T)
        Q2, R2=QR(R1.T)
        S=R2
        U=U@Q2
        V=np.transpose(Q1)@V
        #i+=1
    print(np.linalg.norm(A-U@S@V))
    return (U,S,V)



def SVD_opti(A):
    m,n = A.shape
    U=np.eye(m)
    V=np.eye(n)
    S=A
    for i in range(1000):
        Q1, R1=QR(np.transpose(S))
        Q2, R2=QR(np.transpose(R1))
        S=R2
        U=np.dot(U,Q2)
        V=np.dot(np.transpose(Q1),V)
    return (U,S,V)
                
def mise_à_jour(i_q,i_r,i_min,i_max,A,Q,R):
    if(np.allclose(Q.T @ Q, np.eye(Q.shape[0]))):
        i_q+=1
    if(np.allclose(R, np.triu(R))):
        i_r+=1
    if(np.linalg.norm(A-Q@R)>i_max):
        i_max=np.linalg.norm(A-Q@R)
    if(np.linalg.norm(A-Q@R)<i_min):
        i_min=np.linalg.norm(A-Q@R)
    return i_q,i_r,i_min,i_max

#convergence
def matrice_diag(A):
    n,m=A.shape
    B=np.zeros((n,m))
    for i in range(min(n,m)):
        B[i][i]=A[i][i]
    return B

def convergence_iter(A):
    m,n = A.shape
    N=0
    U=np.eye(m)
    V=np.eye(n)
    S=A.copy()
    U1=np.eye(m)
    V1=np.eye(n)
    S1=A.copy()
    Y_num=list(range(N))
    Y_qr=list(range(N))
    print("QR")
    for i in range(1000):
        Q1, R1=QR(np.transpose(S))
        Q2, R2=QR(np.transpose(R1))
        S=R2
        U=np.dot(U,Q2)
        V=np.dot(np.transpose(Q1),V)
        Y_num.append(np.linalg.norm(S - matrice_diag(S)))
        
        #Q11, R11=QR(np.transpose(S1))
        #Q22, R22=QR(np.transpose(R11))
        #S1=R22
        #U1=np.dot(U1,Q22)
        #V1=np.dot(np.transpose(Q11),V1)
        #Y_qr[i]=np.linalg.norm(S1 - matrice_diag(S1))
        N+=1
    X=list(range(N))
    plt.plot(X, Y_num,label='avec methode numpy')
    #plt.plot(X, Y_qr, label='avec methode cours')
    plt.title("Convergence de S vers une matrice diagonale")
    plt.xlabel("Itération")
    plt.ylabel("Norme hors-diagonale de S")
    plt.legend()
    plt.grid(True)
    plt.show()

#deux fonctions positive pour rendre S a diagonal positive
def positive(U,S):
    n,m=S.shape
    for i in range(min(n,m)):
        if S[i, i]<0:
            S[i, i] = -S[i, i]
            U[:, i] = -U[:, i]
            
#decroissant pour rendre le diagonal S decrcoissant   
def decroissant(U,S):
    n,m=S.shape
    diag=np.array([S[i, i] for i in range(min(n,m))])
    indice = sorted(range(min(n,m)), key=lambda i: diag[i], reverse=True)
    for i in range(min(n,m)):
        S[i][i]=diag[indice[i]]
        U[:,i]=U[:,indice[i]]



def generate_DB(n,m):
    BD = np.zeros((n, m))
    r = min(n, m)
    
    # Remplissage de la diagonale principale avec des valeurs aléatoires (par exemple entre 0 et 100)
    for i in range(r):
        BD[i, i] = np.random.rand() * 100

    # Remplissage de la superdiagonale avec des valeurs aléatoires (par exemple entre 0 et 10)
    for i in range(r - 1):
        if i + 1 < m:  # Vérifie qu'on ne dépasse pas le nombre de colonnes
            BD[i, i + 1] = np.random.rand() * 10
    return BD

def test_convergence(A):
    m, n = A.shape
    U = np.eye(m)
    V = np.eye(n)
    S = A.copy().astype(float)
    
    diag_errors = []
    inv_errors = []

    for i in range(1000):
        # Calcul de l'erreur hors-diagonale sur le bloc diagonal (taille min(m,n))
        S_diag = diag(S)
        off_error = np.linalg.norm(S - S_diag)
        diag_errors.append(off_error)
        
        # Calcul de l'erreur de l'invariant : ||A - U@S@V||
        inv_error = np.linalg.norm(A - U @ S @ V)
        inv_errors.append(inv_error)
        
        # Affichage dynamique de l'avancement
        progress = (f"\rItération {i+1}/{1000} - "
                    f"Erreur hors-diag: {off_error:e} - "
                    f"Erreur invariant: {inv_error:e}")
        print(progress, end="", flush=True)
        
        # Effectue deux décompositions QR en mode 'complete'
        Q1, R1 = np.linalg.qr(S.T, mode='complete')
        Q2, R2 = np.linalg.qr(R1.T, mode='complete')
        
        # Mise à jour des matrices
        S = R2.copy()
        U = U @ Q2
        V = Q1.T @ V

    invariant_error = np.linalg.norm(A - U @ S @ V)
    print(f"\nErreur finale de l'invariant ||BD - U*S*V|| : {invariant_error:e}")
    print(f"Erreur finale hors-diagonale de S : {diag_errors[-1]:e}")
    
    # Tracé des courbes de convergence
    plt.figure(figsize=(12,5))
    
    plt.subplot(1,2,1)
    plt.plot(diag_errors, color='blue')
    plt.xlabel("Nombre d'itérations")
    plt.ylabel("Erreur hors-diagonale de S")
    plt.title(f"Convergence de S vers une matrice diagonale pour une matrice de taille {n}*{m}")
    plt.grid(True)

    plt.subplot(1,2,2)
    plt.plot(inv_errors, color='red')
    plt.xlabel("Nombre d'itérations")
    plt.ylabel("||BD - U*S*V||")
    plt.title("Conservation de l'invariant")
    plt.grid(True)
    
    plt.tight_layout()
    plt.show()


def test_numpy_opt():
    sizes = range(10, 101, 10)
    time_numpy = []
    time_opti = []
    error_numpy = []
    error_opti = []

    for n in sizes:
        m = n + 10  # matrice non carrée
        BD = generate_DB(n, m)
    
        # Test de SVD_numpy
        start = time.time()
        U1, S1, V1 = SVD_numpy(BD)
        t1 = time.time() - start
        err1 = np.linalg.norm(BD - U1 @ S1 @ V1)
    
        # Test de SVD_opti
        start = time.time()
        U2, S2, V2 = SVD_opti(BD)
        t2 = time.time() - start
        err2 = np.linalg.norm(BD - U2 @ S2 @ V2)
    
        time_numpy.append(t1)
        time_opti.append(t2)
        error_numpy.append(err1)
        error_opti.append(err2)
    
        print(f"Dimension : {n}x{m} - SVD_numpy: time = {t1:.6f}s, error = {err1:e};  SVD_opti: time = {t2:.6f}s, error = {err2:e}")
        
    # Tracé des performances en temps
    plt.figure(figsize=(10,5))
    print(len(list(sizes)))
    print(len(time_numpy))
    plt.plot(list(sizes), time_numpy, marker='o', label="SVD_numpy")
    plt.plot(list(sizes), time_opti, marker='x', label="SVD_opti")
    plt.xlabel("Dimension {n}*{m}")
    plt.ylabel("Temps d'exécution (s)")
    plt.title("Performance en temps")
    plt.legend()
    plt.grid(True)
    plt.show()
    
    # Tracé des erreurs de reconstruction (précision)
    plt.figure(figsize=(10,5))
    plt.plot(list(sizes), error_numpy, marker='o', label="SVD_numpy")
    plt.plot(list(sizes), error_opti, marker='x', label="SVD_opti")
    plt.xlabel("Dimension {n}*{m}")
    plt.ylabel("Erreur de reconstruction (norme)")
    plt.title("Précision de la reconstruction")
    plt.legend()
    plt.grid(True)
    plt.show()



    
    
if __name__ == "__main__":
    test_numpy_opt()
    # #test convergence de S vers matrice diagonal(la test sera sur image)
    print("Test convergence de S vers une matrice diagonal pour SVD")
    A=generate_DB(50,41)
    test_convergence(A)
    A=generate_DB(100,250)
    test_convergence(A)


    # #Comparaison entre SVD numpy et QR en precision et temps
    
    
    #transformer S en une matrice de diagonal positive et decroissant
    A=generate_DB(50,41)
    convergence_iter(A)
