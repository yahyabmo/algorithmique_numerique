import numpy as np
import matplotlib.pyplot as plt
import time

img_full = plt.imread("p3_takeoff_base.png")
n, m, colors = img_full.shape

def find_n(U, V):
    return (U - V) / np.linalg.norm(U - V)

def explicit_householder_matrix(N):
    """Calcule explicitement la matrice de Householder H = I - 2·NN^T"""
    n = len(N)
    N_col = N.reshape(-1, 1)
    NN_T = np.dot(N_col, N_col.T)
    return np.eye(n) - 2 * NN_T

def generate_normalized_column_vector(dim, norm=1):
    vector = np.random.randn(dim, 1)
    vector /= np.linalg.norm(vector) 
    vector *= norm
    return vector

def householder_product(N, X):
    """fait le produit H.X"""
    prod = np.dot(N.T, X) 
    return X - 2 * prod * N

def householder_product_set(N, X):
    """
    Fait le produit H.X1, H.X2, ..., H.Xn 
    avec X = (X1, ..., Xn) une matrice de vecteurs colonnes.
    """
    prod = np.dot(N.T, X) # Produit scalaire si X est un vecteur ou produit ligne si X est une matrice de vecteurs.
    return X - 2 * np.dot(N, prod)




def compare_householder_performance_matrix_vector(max_taille=2000):
    # sizes = [10, 50, 100, 500, 1000, 2000]
    sizes = np.linspace(10, max_taille, 10).astype(int)
    temps_optimisé = []
    temps_classique = []

    for n in sizes:
        N = generate_normalized_column_vector(n, norm=1)
        H = explicit_householder_matrix(N)

        X = generate_normalized_column_vector(n)

        # méthode optimisée
        t0 = time.time()
        Y_opti = householder_product(N, X)
        t1 = time.time()
        temps_optimisé.append(t1 - t0)

        # multiplication classique avec H
        t0 = time.time()
        Y_classique = np.dot(H, X)
        t1 = time.time()
        temps_classique.append(t1 - t0)

        # verif cohérence résultats
        assert np.allclose(Y_opti, Y_classique, atol=1e-8), "Les résultats diffèrent"

    plt.figure(figsize=(8, 5))
    plt.plot(sizes, temps_optimisé, label="Méthode optimisée", marker="o")
    plt.plot(sizes, temps_classique, label="Multiplication classique", marker="s")
    plt.xlabel("Taille de la matrice X (n x 1)")
    plt.ylabel("Temps d'exécution (secondes)")
    plt.title("Comparaison des performances produit matrice-vecteur")
    plt.legend()
    plt.yscale("log")
    plt.show()

def compare_householder_performance_matrix_matrix(nb_lignes=2000, nb_colonnes=2000):
    sizes = np.linspace(10, nb_lignes, 10).astype(int)
    temps_optimisé = []
    temps_classique = []

    for n in sizes:
        N = generate_normalized_column_vector(n, norm=1)
        H = explicit_householder_matrix(N)

        X = np.hstack([generate_normalized_column_vector(n, 1) for _ in range(nb_colonnes)])  

        # méthode optimisée
        t0 = time.time()
        Y_opti = householder_product_set(N, X)
        t1 = time.time()
        temps_optimisé.append(t1 - t0)

        # multiplication classique avec H
        t0 = time.time()
        Y_classique = np.dot(H, X)
        t1 = time.time()
        temps_classique.append(t1 - t0)

        # verif cohérence résultats
        assert np.allclose(Y_opti, Y_classique, atol=1e-8), "Les résultats diffèrent"

    plt.figure(figsize=(8, 5))
    plt.plot(sizes, temps_optimisé, label="Méthode optimisée", marker="o")
    plt.plot(sizes, temps_classique, label="Multiplication classique", marker="s")
    plt.xlabel("Taille de la matrice X (n x n)")
    plt.ylabel("Temps d'exécution (secondes)")
    plt.title("Comparaison des performances produit matrice-matrice")
    plt.legend()
    plt.yscale("log")
    plt.show()

def verify_householder_transform(U, V):
    """
    Vérifie que H.U = V.
    U et V peuvent être des vecteurs ou des matrices de vecteurs colonnes.

    dans le cas de matrices de vecteurs colonnes, on a:
    avec U = (U1, ..., Un) une matrice de vecteurs colonnes.
    avec V = (V1, ..., Vn) une matrice de vecteurs colonnes.
    """
    results = []

    for i in range(U.shape[1]):
        u_col = U[:, i].reshape(-1, 1)
        v_col = V[:, i].reshape(-1, 1)

        N = find_n(u_col, v_col)

        H = explicit_householder_matrix(N)
        Hu_explicit = np.dot(H, u_col).reshape(-1, 1)

        Hu_function = householder_product(N, u_col).reshape(-1, 1)

        sameHu = np.allclose(Hu_explicit, Hu_function)
        resultat_final = np.allclose(Hu_function, v_col)

        results.append({
            "colonne": i,
            "N": N,
            "H.U (explicite)": Hu_explicit,
            "H.U (fonction)": Hu_function,
            "V": v_col,
            "explicite = fonction": sameHu,
            "H.U = V": resultat_final
            })

    return results

def colorier(text, booleen):
    if booleen:
        return f"\033[32m{text}\033[0m"  #vert pour True
    else:
        return f"\033[31m{text}\033[0m"  #rouge pour False



# # ~~~~~~~~~~~~~~~~~~~~~ Exemple test de fonctionnement ~~~~~~~~~~~~~~~~~~~
# U=np.array([[3],[4],[0]])
# V=np.array([[0],[0],[5]])
# H = np.array([[0.64, -0.48, 0.6], [-0.48, 0.36, 0.8], [0.6, 0.8, 0]])
# # H(U)=V
# print(H.dot(U))
# #+end_src
# # ~~~~~~~~~~~~~~~~~~~~~ Fin test de fonctionnement ~~~~~~~~~~~~~~~~~~~
#
# # Premier test householder
# N = find_n(U, V)
# H2 = generate_householder_matrix(3, N)
#
# print(H)
# print(H2)   # On a les mêmes matrices ! Donc 
# print(H2.dot(U)) # on retrouve aussi V

# ------------------------ Etude de compléxité  ----------------------------



if __name__ == "__main__":
    print("Partie 1: Construction d’un matrice de Householder et trouver vecteur N")
    U = generate_normalized_column_vector(50, 1)
    V = generate_normalized_column_vector(50, 1)
    N = find_n(U, V)
    H = explicit_householder_matrix(N)
    print(f"est-ce que H(U) = V : {colorier(np.allclose(H.dot(U), V), np.allclose(H.dot(U), V))}\n")


    """Écrire une fonction optimisée qui calcule le produit d’une matrice de 
    Householder par un vecteur."""
    
    print("Partie 1: fonction optimisée qui fait la multiplication de H par un vecteur")
    X = generate_normalized_column_vector(50, 1)
    V = generate_normalized_column_vector(50, 1)
    N = find_n(X, V)
    H_dot_X = householder_product(N, X)
    print("fonction optimisée qui calcule le produit matrice H par un vecteur")
    print(f"est-ce que H(X) = V : {colorier(np.allclose(H_dot_X, V), np.allclose(H_dot_X, V))}\n")


    """Étendre votre fonction pour qu’elle calcule le produit d’une matrice de Householder 
    par un ensemble de vecteurs (ou de manière équivalente une matrice)."""
    
    print("Partie 1: fonction optimisée qui fait la multiplication de H par une matrice (ensemble de vecteurs colonnes)")
    dim = 200
    nb_vectors = 30

    # vecteurs X et V de taille (dim x nb_vectors)
    X = np.hstack([generate_normalized_column_vector(dim, 1) for _ in range(nb_vectors)])  
    V = np.hstack([generate_normalized_column_vector(dim, 1) for _ in range(nb_vectors)])

    results = verify_householder_transform(X, V)
    for res in results:
        print(f"Numéro de la colonne des matrices de vecteurs colonnes U et V: {res['colonne']}")
        # print(f"H.U{res['colonne']} explicite:\n {res['H.U (explicite)']}")
        # print(f"H.U{res['colonne']} fonction:\n {res['H.U (fonction)']}")
        # print(f"V{res['colonne']} =\n {res['V']}")
        print(f"explicite == fonction ? {colorier(res['explicite = fonction'], res['explicite = fonction'])}")
        print(f"  H·U{res['colonne']} = V{res['colonne']}: {colorier(res['H.U = V'], res['H.U = V'])}")
        print("----------------------------")







    # graphique comparaison temps du produit matrice-(vecteur/matrice) entre méthode classique et optimisée.
    # compare_householder_performance_matrix_vector()
    # compare_householder_performance_matrix_matrix(3000, 3000)


# COMPLEXITE 2MNK
