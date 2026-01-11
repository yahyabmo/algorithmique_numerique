# Partie1
## Choleski
- choleski : n^3/4 multiplications + n^2/2 divisions
- pivot de gauss : n^2/2 multiplications + n^2/2 additions + n divisions
- temps : 0.045279s contre 0.000234s avec matrice 3x3
- soit : 3x3x3/4 + 3x3/2 + 3x3/2 + 3x3/2 + 3  = 27/4 + 9/2 + 9/2 + 3 = 18.75 opérations
= 18.75 / 0.045279 = 414 FLOPS
vs 18.75 / 0.000234 = 80128 FLOPS avec numpy.

# Tests / Graph
- Fixer la densité (creusité) pour 3 ou 4 valeurs
- Tracer la courbe du temps de calcul sur la taille de la matrice
- Une courbe pour chaque densité