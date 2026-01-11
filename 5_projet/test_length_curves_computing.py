import time
import numpy as np
import matplotlib.pyplot as plt
from length_curves_computing import (
    integration_n_left_rectangle,
    integration_n_right_rectangle,
    integration_n_mid_point,
    integration_n_trapezoidal,
    integration_n_Simpson,
    doublement_pas_rectangle_left,
    doublement_pas_trapeze,
    doublement_pas_middle,
    doublement_pas_simpson
)

tests = {
    'x^2': (lambda x: x**2, 1/3, 0, 1),
    'x^3': (lambda x: x**3, 1/4, 0, 1),
    'sin(x)': (np.sin, 2.0, 0, np.pi),
    'cos(x)': (np.cos, 1.0, 0, np.pi/2),
    'tan(x)': (np.tan, -np.log(np.cos(np.pi/4)), 0, np.pi/4),
    'sqrt(1+x)': (lambda x: np.sqrt(1 + x), (2/3)*(2*np.sqrt(2) - 1), 0, 1)
}

N_list = [10**i for i in range(1, 6)]        # 10, 100, 1000, 10000, 100000
eps = 1e-16

methods = {
    'Left':       integration_n_left_rectangle,
    'Right':      integration_n_right_rectangle,
    'Midpoint':   integration_n_mid_point,
    'Trapezoidal':integration_n_trapezoidal,
    'Simpson':    integration_n_Simpson
}

doubling_methods = {
    'Left Double':  doublement_pas_rectangle_left,
    'Trap Double':  doublement_pas_trapeze,
    'Mid Double':   doublement_pas_middle,
    'Simpson Double': doublement_pas_simpson
}

if __name__ == "__main__":
    print("Test takes: \n\treal	214m52.062s\n\tuser	204m14.315s\n\tsys	0m52.684s\n")
    for name, (f, exact, a, b) in tests.items():
        print(f"\n=== Test sur la fonction : {name} ===")

        print(f"--- Méthodes Simples pour {name} ---")
        times_simple  = {m: [] for m in methods}
        errors_simple = {m: [] for m in methods}

        for N in N_list:
            for mname, method in methods.items():
                t0  = time.time()
                val = method(f, a, b, N)             # <<< dans la boucle !
                dt  = time.time() - t0

                times_simple[mname].append(dt)
                err = abs(val - exact)
                errors_simple[mname].append(err)

                print(f"[Simple] {name} - {mname:10s}, N={N:<6d}"
                      f" -> val={val:.6e}, err={err:.6e}, t={dt:.4f}s")

        print(f"--- Méthodes Doublement de Pas pour {name} (eps={eps}) ---")
        times_double  = {m: [] for m in doubling_methods}
        errors_double = {m: [] for m in doubling_methods}

        for N0 in N_list:
            for dmname, dmethod in doubling_methods.items():
                t0  = time.time()
                val = dmethod(f, a, b, N0, eps)       # <<< idem
                dt  = time.time() - t0

                times_double[dmname].append(dt)
                err = abs(val - exact)
                errors_double[dmname].append(err)

                print(f"[Double] {name} - {dmname:12s}, N0={N0:<6d}"
                      f" -> val={val:.6e}, err={err:.6e}, t={dt:.4f}s")

        print(f"--- Affichage des graphiques pour {name} ---")

        plt.figure()
        for m in methods:
            plt.loglog(N_list, errors_simple[m], 'o-', label=m)
        for m in doubling_methods:
            plt.loglog(N_list, errors_double[m], 'x--', label=m)
        plt.title(f'Erreur en fonction de N pour {name}')
        plt.xlabel('N');  plt.ylabel('Erreur absolue');  plt.legend()

        plt.figure()
        for m in methods:
            plt.loglog(N_list, times_simple[m], 'o-', label=m)
        for m in doubling_methods:
            plt.loglog(N_list, times_double[m], 'x--', label=m)
        plt.title(f'Temps d\'exécution en fonction de N pour {name}')
        plt.xlabel('N');  plt.ylabel('Temps (s)');  plt.legend()

        plt.show()
        print(f"=== Fin du test pour {name} ===")
