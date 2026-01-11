import numpy as np
import matplotlib.pyplot as plt
import resolv_edo

def plot_champ_tangentes_1D(f):
    # Grille de points
    t_vals = np.linspace(-5, 5, 20)
    y_vals = np.linspace(-5, 5, 20)
    T, Y = np.meshgrid(t_vals, y_vals)
    U = 1  # dt horizontal
    V = f(T, Y)  # dy

    # Normalisation pour la visualisation
    N = np.sqrt(U**2 + V**2)
    U /= N
    V /= N

    # Tracé
    plt.quiver(T, Y, U, V, angles='xy')
    plt.title("Champ des tangentes de y'(t)")
    plt.xlabel("t")
    plt.ylabel("y")
    plt.grid(True)
    
    # Solution de 1/(1 + t**2)
    t_sol = np.linspace(-5, 5, 100)
    y_sol = solution1(t_sol, 1)
    plt.plot(t_sol, y_sol, label='solution exacte')

    #Ce que donne Euler
    t_euler = np.linspace(0, 5, 5000)
    # y_euler = euler.euler_obsolete(f, 0, 1, 5, 5000)
    y_euler = resolv_edo.meth_n_step(1, 0, 4999, 0.001, f, resolv_edo.step_euler)[1]
    plt.plot(t_euler, y_euler, label='solution euler')
    
    plt.legend()
    plt.show()

def f(t: float, y: float) -> tuple:
    return (y / (1 + t**2))

def unite(t, y):
    return 1

def solution1(t, y): #Devrait coller avec les vecteurs
    return y*np.exp(np.arctan(t))

# plot_champ_tangentes_1D(f)

# En 2D

def identite(t, y):
    return y

def antidentite(t, y):
    return -y

def plot_champ_tangentes_2D():
    # Définir la grille de points
    x = np.linspace(-5, 5, 20)
    y = np.linspace(-5, 5, 20)
    X, Y = np.meshgrid(x, y)

    # Définir les composantes du champ de vecteurs
    U = Y # dx/dt = y
    V = -X # dy/dt = -x

    # Tracé
    plt.figure(figsize=(7, 7))
    plt.quiver(X, Y, U, V)
    plt.title("Champ de vecteurs en dimension 2")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.grid(True)
    plt.axis('equal')  # Pour un affichage proportionné

    # Solution
    facteur = np.sqrt(2)/2
    x_sol = [facteur * (np.cos(t) + np.sin(t)) for t in np.linspace(-5, 5, 100)]
    y_sol = [facteur * (np.sin(t) - np.cos(t)) for t in np.linspace(-5, 5, 100)]
    plt.plot(x_sol, y_sol, label='solution exacte')

    # #Euler
    # x_euler = euler.euler_obsolete(antidentite, 0, 1, 5, 100)
    # x_euler = resolv_edo.meth_n_step(1, 0, 4999, 0.001, antidentite, resolv_edo.step_euler)[1]
    # y_euler = np.linspace(-1, 0, 5000)
    # plt.plot(x_euler, y_euler, label='solution euler')

    plt.show()

plot_champ_tangentes_2D()