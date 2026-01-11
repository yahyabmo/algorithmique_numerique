import math
import matplotlib.pyplot as plt
import numpy as np

def notation_sci(x:float) -> tuple[float, int]:
    # Retourne (a, b)
    # a:float - entre 1 et 10 (exclu)
    # b:int - l'exposant de la puissance de 10 (tel que x = a*10**b)
    # Exception : si l'entrée est 0, alors on retourne (0, 0)
    
    x = float(x) # Transforme les entiers x en flotants = x.0
    
    if x == 0:
        return (0, 0)


    b = 0

    if abs(x) >= 1 and abs(x) < 10:
        return (x, 0)
    elif abs(x) >= 10:
        while abs(x) >= 10:
            x /= 10
            b += 1
        return (x, b)
    
    elif abs(x) < 1 and abs(x) > 0:
        while abs(x) < 1:
            x *= 10
            b -= 1
        return (x, b)

def test__notation_sci():
    # Ici nous interpretons des inégalites de flottants.
    # Due à la nature des flottants qu'il y ait une erreur entre le resultat mathematique et celui de la fonction.
    # Nous testons avec des valeurs pour lequelles ce n'est pas le cas.
    assert(notation_sci(0.) == (0, 0))
    assert(notation_sci(1.) == (1, 0))
    assert(notation_sci(10.) == (1, 1))
    assert(notation_sci(42.) == (4.2, 1))
    assert(notation_sci(-2.) == (-2, 0))
    assert(notation_sci(-2.2) == (-2.2, 0))
    assert(notation_sci(0.0002) == (2, -4))
    assert(notation_sci(-0.000097) == (-9.7, -5))
    assert(notation_sci(27000) == (2.7000, 4))

def rp(x:float, p:int) -> float:
    # x un flottant quelconque, p un entier strictement superieur à 0
    # Renvoie le flottant sur p décimale le plus proche de x
    # Comportement indéfini si p <= 0
    (v, e) = notation_sci(x)
    v = v * pow(10, p)
    r = math.trunc(v)
    if r % 10 >= 6 or (r % 10 == 5 and x > 0):
        r = r + 10
    r = r // 10
    v = r * pow(10, e-p+1)
    return v

def test__rp():
    # Ici nous interpretons des inegalites de flottants.
    # Due à la nature des flottants qu'il y ait une erreur entre le resultat mathematique et celui de la fonction.
    # Nous testons avec des valeurs pour lequelles ce n'est pas le cas.
    assert(rp(0., 5) == 0.0000)
    assert(rp(1., 5) == 1.0000)
    assert(rp(2., 3) == 2.00)
    assert(rp(7.4231, 4) == 7.423)
    assert(rp(6.7883, 3) == 6.79)
    assert(rp(74.231, 3) == 74.2)
    assert(rp(0.0067245, 4) == 0.006725)

def add_mach(a:float, b:float, p:int):
    # Simule une addition machine en sommant les representations
    # sur p decimale de a et b et mettant le resulta sur p decimale
    res = rp(a, p) + rp(b, p)
    return rp(res,p)

def mul_mach(a:float, b:float, p:int):
    # Simule une multiplication machine en sommant les representations
    # sur p decimale de a et b et mettant le resulta sur p decimale
    res = rp(a, p) * rp(b, p)
    return rp(res,p)

def add_rel_error(x:float, y:float, p:int) -> float:
    # Calcule l'erreur relative entre la somme dite reelle de a et b et celle dite machine
    # Renvoie une valeur negative (-1) si x + y == 0 afin d'eviter une erreur
    # Cette situation est tres rare puisqu'il s'agit de flottant
    # La valeur -1 a été choisie car ce n'est pas une valeur valide d'erreur relative
    if (abs(x + y) == 0):
        return -1
    return (abs(x + y - add_mach(x, y, p))/abs(x + y))

def mul_rel_error(x:float, y:float, p:int) -> float:
    # Calcule l'erreur relative entre la multiplication dite reelle de a et b et celle dite machine
    # Renvoie une valeur negative (-1) si x * y == 0 afin d'eviter une erreur
    # Cette situation est tres rare puisqu'il s'agit de flottant
    # La valeur -1 a été choisie car ce n'est pas une valeur valide d'erreur relative
    if (abs(x * y) == 0):
        return -1
    return (abs(x * y - mul_mach(x, y, p))/abs(x * y))

def show_add_rel_error(x:float, y_min:float, y_max:float, y_nb:int, p):
    # Produit un graphe correspondant a l'erreur relative de la somme de
    # representations sur p decimale de x et y selon y
    # y variera entre y_min et y_max en prenant y_nb valeurs egalement distribuee
    y = np.linspace(y_min, y_max, y_nb)
    rel_error = [add_rel_error(x, e, p) for e in y]
    plt.plot(y, rel_error)
    plt.show()

def show_mul_rel_error(x:float, y_min:float, y_max:float, y_nb:int, p):
    # Produit un graphe correspondant a l'erreur relative de la multiplication de
    # representations sur p decimale de x et y selon y
    # y variera entre y_min et y_max en prenant y_nb valeurs egalement distribuee
    y = np.linspace(y_min, y_max, y_nb)
    rel_error = [mul_rel_error(x, e, p) for e in y]
    plt.plot(y, rel_error)
    plt.show()

# Appels des tests
test__notation_sci()
test__rp()
# add_mach, mul_mach, add_rel_error et mul_rel_error ne sont pas testee
# puisque ce sont justement des formules dont on va etudier le comportement
# show_add_rel_error et show_mul_rel_error ne sont pas testee car ce sont
# des fonction d'affichage

#show_add_rel_error(5, -20, 20, 2000000, 4)
#show_add_rel_error(5, -200, 200, 2000000, 4)

show_mul_rel_error(2, -2000, 2000, 2000000, 4)
