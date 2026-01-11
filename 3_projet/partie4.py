import numpy as np
import matplotlib.pyplot as plt

from partie3 import SVD_numpy, positive, decroissant, SVD_opti
from partie2 import BD


def color(c):
    """
    retourne la couleur en cours de compression.

    Paramètre :
        - color (int) : indice du couleur (R=0, G=1, B=2).

    """
    colors_dict = {
        0: ("\033[91mrouge\033[0m", "rouge"),  # Rouge
        1: ("\033[92mvert\033[0m", "vert"),   # Vert
        2: ("\033[94mbleu\033[0m", "bleu")    # Bleu
    }

    return colors_dict[c][0]


def print_color(c):
    """
    Affiche à l'écran la couleur en cours de compression.

    Paramètre :
        - color (int) : indice du couleur (R=0, G=1, B=2).

    """
    
    if color == 0:
        print(f"Compression du couleur {color(c)}")
    elif color == 1:
        print(f"\nCompression du couleur {color(c)}")
    else :
        print(f"\nCompression du couleur {color(c)}")


    
def compression(img_full,k):
    """
    Paramètre :
        - img_full  array de n,m,3=img_full.shape.
        - k le rang, k<min(n,m)

    Fait la compression de img_full au rang k. La compression est réalisée sur chaque canal de couleur RBG 
    en appliquant une factorisation bidiagonale suivie d'une décomposition SVD.
    
    Retourne la compression de img_full et U_c,S_c,V_c issue de la SVD.
    
    """
    
    n, m, colors = img_full.shape
    #la matrice qu'on va renvoie
    img_compresser=np.zeros((n,m,colors))

    #les trois matrices de SVD
    S_c=np.zeros((n,m,colors))
    U_c=np.zeros((n,n,colors))
    V_c=np.zeros((m,m,colors))

    print("\n" + "=" * 60)
    print(f"    Début de la compression de l'image avec SVD au rang {k}")
    print("=" * 60 + "\n")    
    #on parcours RBG
    for c in range(colors):
        print_color(c);
        coleur=img_full[:,:,c]

        print(f"\n\tÉtape 1 : la transformation de la matrice correspond à la coleur {color(c)} en une matrice bidiagonal") 

        #on applique le svd sur BD_c et en revenir à la coleur par Qleft*U*S*V*Qright
        Qleft, BD_c, Qright=BD(coleur)
        
        err_bd=np.linalg.norm(coleur-Qleft@BD_c@Qright)
        
        print(f"\t\t\033[92m[√]\033[0m Transformation terminée. Erreur (||Qleft * BD_c * Qright - A||) = {err_bd:.6f}")

        print(f"\n\tÉtape 2 :  decomposition de SVD sur la matrice bidiagonal obtenue")
        
        #BD_c=USV
        U,S,V=SVD_numpy(BD_c)

        err_svd=np.linalg.norm(BD_c-U@S@V)
        print(f"\t\t\033[92m[√]\033[0m Decomposition terminée, l'erreur de cette operation (||SVD-BD||) est {err_svd}")

        #mise à jour, SVD sans compression
        U_c[:,:,c]=U
        V_c[:,:,c]=V
        S_c[:,:,c]=S

        #on assure que S est bien a diagonal positive et decroissant
        print(f"\n\tÉtape 3 : on assure que S est bien a diagonal positive et decroissant")
        positive(U,S)
        decroissant(U,S)
        err_svdN=np.linalg.norm(BD_c-U@S@V)
        print(f"\t\t\033[92m[√]\033[0m Transformation terminée. l'erreur de cette operation (||SVD-BD||) est {err_svdN}")

        #SVD avec compression rang k
        U_k=U[:,:k]
        S_k=S[:k,:k]
        V_k=V[:k,:]

        #L'image compresser
        coleur_compresser=Qleft@U_k@S_k@V_k@Qright

        #pour eviter avoid soit des valeur negative ou supeireir legerement à 255 à cause des incertitudes
        coleur_compresser=np.clip(coleur_compresser,0,255)

        #mise à jour
        img_compresser[:,:,c]=coleur_compresser

        print(f"\n\t\033[92m✓ Compression pour la couleur terminée avec succès !\033[0m\n")
        
    print(f"\n\033[92m✓ Compression de l'image réussie! \033[0m\n")
    
    return img_compresser,U_c,S_c,V_c



def graph_efficacite(img_full):

    
    # Dimensions de l'image
    n, m, _ = img_full.shape
    
    # Si aucune liste de k n'est fournie, on échantillonne 50 valeurs entre 0 et min(n, m)
    rmax = min(n, m)
    
    k_values = list(range(rmax))
    
    erreurs = []
    print("\nTracer de l'efficacité de la compression en fonction de k")
    img_compressed, U, S, V = compression(img_full, 300)
    # Boucle sur les valeurs de k échantillonnées
    for k in k_values:
        # On appelle votre fonction compression qui renvoie l'image compressée et les matrices SVD
        for c in range(colors):
            
            coleur=img_full[:,:,c]
            #on applique le svd sur BD_c et en revenir à la coleur par Qleft*U*S*V*Qright
            Qleft, BD_c, Qright=BD(coleur)
        
            U_k=U[:,:k,c]
            S_k=S[:k,:k,c]
            V_k=V[:k,:,c]
            #L'image compresser
            coleur_compresser=Qleft@U_k@S_k@V_k@Qright

            #pour eviter avoid soit des valeur negative ou supeireir legerement à 255 à cause des incertitudes
            coleur_compresser=np.clip(coleur_compresser,0,255)

            #mise à jour
            img_compressed[:,:,c]=coleur_compresser
            
        # Calcul de l'erreur de reconstruction (par exemple, la norme de Frobenius)
        erreur = np.linalg.norm(img_full - img_compressed)
        erreurs.append(erreur)
        print(f"k = {k:3d} -> Erreur = {erreur:.6f}")
    
    # Tracé du graphe de l'erreur en fonction du rang de compression k
    plt.figure(figsize=(8, 5))
    plt.plot(k_values, erreurs, marker='x')
    plt.xlabel("Rang de compression k")
    plt.ylabel("Erreur de reconstruction (norme)")
    plt.title("Efficacité de la compression par SVD")
    plt.grid(True)
    plt.show()


if __name__ == "__main__":
    img_full = plt.imread("p3_takeoff_base.png")
    n, m, colors = img_full.shape

    
    graph_efficacite(img_full)

   

    #image obtenue par la compression
    K=[5,50,130]
    for k in K:
        img_compresser, U, S, V = compression(img_full, k)
        
        # Si l'image lue est en [0,1], on ramène dans [0,255]
        img_compresser = np.clip(img_compresser * 255, 0, 255)
        plt.imshow(img_compresser.astype(np.uint8))
        plt.title(f"Image compressée par SVD (rang {k})")
        plt.axis("off")
        plt.show()

    #tracage effecacite en fct de k
    #graph_efficacite(img_full)

