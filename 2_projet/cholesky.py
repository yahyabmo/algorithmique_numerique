import numpy as np
from math import sqrt
from time import time


def complete(A):
    
    # A : matrix to factorize with the dense cholesky factorization
    
    if np.array_equal(A, np.array(A).transpose()) == False : # check symetrie
        return "Erreur, matrice non symétrique"
    if np.all(np.linalg.eigvals(A) > 0 ) == False : # check definite, totally positive
        return "Erreur, matrice non définie positive"
    
    t = np.zeros_like(A)
    for i in range(A.shape[1]) :
        for j in range(i, A.shape[0]):
            
            if i==j and i > 0 :
                t[i][i] = sqrt(A[i][i] - np.sum(t[i,1:i]**2))
                
            else:
                t[j][i] = A[i][j]
                
                if i > 0:
                    for k in range(1, i):
                        t[j][i] -= t[i][k]*t[j][k]
                        
                t[j][i] /= t[i][i]
    return t

def test_complete():
    A = np.array([[4,2,2],
                   [2,5,3],
                   [2,3,6]])
    tps = time()
    print(complete(A))
    print(f"Le temps est de {time()-tps} pour notre algorithme")
    tps = time()
    np.linalg.cholesky(A)
    print(f"Le temps est de {time()-tps} pour l'algorithme de numpy")


#test_complete()

def generator(n, d):
    # n : size of matrix
    # d : density of non-zero numbers in the matrix
    # Return a random matrix of size n.n, definite, totally positve and symetric of density d
    while True: 
        A = np.random.rand(n, n) 
        N = np.dot(A, A.T) # make sure it is definite and totally positive

        num_zeros = int(d * n * (n - 1) / 2)  # number of zeros get the right density

        index = [(i, j) for i in range(n) for j in range(i+1, n)] # list of possible indexes in a triangular matrix
        np.random.shuffle(index)

        for k in range(num_zeros):
            i,j = index[k]
            N[i,j] = 0
            N[j,i] = 0 # respect the symetric aspect of the matrix
            
        if np.all(np.linalg.eigvals(N) > 0): # make sure the matrix is definite and totally positive
            return N        
    
#print(generator(5,.8))

#print(generator(5,.5))


