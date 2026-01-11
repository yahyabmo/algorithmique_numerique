'''
entrées: 
xa et ya sont des tableaux de taille n, contenant les abscisses et les ordonnées des points de la courbe à interpoler.
y2a est un tableau de taille n retournée par la fonction spline, il contient la dérivée seconde de la courbe à interpoler.
n est le nombre de points de la courbe à interpoler.
x est l'abscisse du point à interpoler.

sortie : 
y est l'ordonnée du point interpolé.
'''
def splint(xa, ya, y2a, n, x):
    # klo et khi sont les indices de l'intervalle contenant x
    klo = 0  # indice de la borne inférieure
    khi = n-1  # indice de la borne supérieure
    
    # Recherche binaire pour trouver l'intervalle [xa[klo], xa[khi]] contenant x
    while(khi - klo > 1):
        k = (khi + klo) >> 1  # division par 2 via décalage binaire
        if (xa[k] > x):
            khi = k
        else:
            klo = k
    h = xa[khi] - xa[klo]
    if (h == 0.0):
        print("Bad XA input to routine SPLINT")
        return
    a = (xa[khi] - x) / h
    b = (x - xa[klo]) / h
    y = a * ya[klo] + b * ya[khi] + ((a*a*a - a) * y2a[klo] + (b*b*b - b) * y2a[khi]) * (h*h) / 6.0
    return y