import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from resolv_edo import * 

# G = 1, mA = 1
# Fonction de gravitation simple entre deux corps (A fixe, B mobile)
def gravitation(t, state, xA, yA):
    x, y, vx, vy = state
    r = np.sqrt((x - xA)**2 + (y - yA)**2)
    ax = -(x - xA) / r**3
    ay = -(y - yA) / r**3
    return np.array([vx, vy, ax, ay])


# Fonction du système à 3 corps restreint 
def three_body_restricted(t, state):
    x, y, z, w, vx, vy, vz, vw = state

    xA, yA, zA, wA = 0.0, 0.0, 0.0, 0.0

    xB, yB = np.cos(t), np.sin(t)
    zB, wB = 0.0, 0.0

    rA = np.sqrt((x - xA)**2 + (y - yA)**2 + (z - zA)**2 + (w - wA)**2)
    rB = np.sqrt((x - xB)**2 + (y - yB)**2 + (z - zB)**2 + (w - wB)**2)

    ax = -mA * (x - xA) / rA**3 - mB * (x - xB) / rB**3
    ay = -mA * (y - yA) / rA**3 - mB * (y - yB) / rB**3
    az = -mA * (z - zA) / rA**3 - mB * (z - zB) / rB**3
    aw = -mA * (w - wA) / rA**3 - mB * (w - wB) / rB**3

    return np.array([vx, vy, vz, vw, ax, ay, az, aw])



# Applique une rotation d'angle -t pour passer au référentiel tournant
def rotate_frame(t_vals, sol):
    rotated = []
    for t, state in zip(t_vals, sol):
        x, y = state[0], state[1]
        # angle de rotation = -t
        cos_t, sin_t = np.cos(-t), np.sin(-t)
        x_rot = cos_t * x - sin_t * y
        y_rot = sin_t * x + cos_t * y
        rotated.append([x_rot, y_rot])
    return np.array(rotated)


if __name__ == '__main__': 
    N = 5000
    h = 0.004
    t0 = 0
    tf = 20
    eps = 1e-6

    # ------ Deux corps -------
    initial_conditions = [
        [1, 0, 0, 1.2],  # Elliptique
        [1, 0, 0, 1],    # Circulaire
        [1, 0, 0, 0.7],  # Spirale vers l'intérieur
        [1, 0, 0, 1.5]   # Hyperbolique 
    ]

    plt.figure(figsize=(10, 10))
    for i, y0 in enumerate(initial_conditions):
        f = lambda t, y: gravitation(t, y, xA=0, yA=0)
        t, sol = meth_epsilon(y0, t0, tf, eps, f, step_middle_point)
        sol = np.array(sol)
        plt.plot(sol[:, 0], sol[:, 1], label=f'Trajectoire {i+1}')
 
    plt.plot(0, 0, 'yo', markersize=12, label='Corps A (central)')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.title('Trajectoires avec la méthode de middle point')
    plt.axis('equal')
    plt.grid(True)
    plt.legend()
    plt.show()

    # ---- Trois corps restreint ----
    mA = 1.0
    mB = 0.01
    t0 = 0
    y0 = [0.5, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]
    y0_1 = [0.5001, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]

    t, sol = meth_epsilon(y0, t0, tf, eps, three_body_restricted, step_runge_kutta)
    t_1, sol_1 = meth_epsilon(y0_1, t0, tf, eps, three_body_restricted, step_middle_point)

    # Affichage dans le référentiel inertiel où B en mouvement autour de A
    z_sol = 0.1 * np.sin(5 * t)       
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    ax.plot(sol[:, 0], sol[:, 1], z_sol, label='Astéroïde C', color='green')
    ax.plot([0], [0], [0], 'yo', label='Corps A')

    theta = np.linspace(0, 2*np.pi, 100)
    ax.plot(np.cos(theta), np.sin(theta), 0, 'r--', label='Trajectoire circulaire de B')

    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_zlabel('z')
    ax.set_title("Réferentiel inertiel (B en mouvement autour de A)")
    ax.legend()
    plt.show()

    # ------- Référentiel tournant ------------
    rotated_sol = rotate_frame(t, sol)
    rotated_sol_1 = rotate_frame(t_1, sol_1)
    z_rot = 0.1 * np.sin(5 * t)
    z_rot_1 = 0.1 * np.sin(5 * t_1)

    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    ax.plot(rotated_sol[:, 0], rotated_sol[:, 1], z_rot, label="Astéroïde C (x=0.5)", color='blue')
    ax.plot(rotated_sol_1[:, 0], rotated_sol_1[:, 1], z_rot_1, label="Astéroïde C (x=0.5001)", color='red')
    ax.plot([0], [0], [0], 'yo', label='Corps A')
    ax.plot([1], [0], [0], 'ro', label='Corps B')

    L_points = {
        "L1": (0.84, 0),
        "L2": (1.15, 0),
        "L3": (-1.0, 0), 
        "L4": (0.5, np.sqrt(3)/2),
        "L5": (0.5, -np.sqrt(3)/2)
    }

    for name, (x, y) in L_points.items():
        ax.plot([x], [y], [0], 'kx')
        ax.text(x + 0.03, y + 0.03, 0.03, name)

    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_zlabel('z')
    ax.set_title("Sensibilité aux conditions initiales + Points de Lagrange")
    ax.legend()
    plt.show()

    # ------- Étude de la stabilité proche de L5 ------
    x_L5, y_L5 = 0.5, -np.sqrt(3)/2
    y0_L5 = [x_L5 + 0.01, y_L5 + 0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    t, sol = meth_n_step(y0_L5, 0, N, h, three_body_restricted, step_runge_kutta)
    rotated_sol = rotate_frame(t, sol)
    z_rot = 0.1 * np.sin(5 * t)

    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    ax.plot(rotated_sol[:, 0], rotated_sol[:, 1], z_rot, label='Trajectoire C (proche L5)', color='orange')
    ax.plot([0], [0], [0], 'yo', label='Corps A (Soleil)')
    ax.plot([1], [0], [0], 'ro', label='Corps B (Jupiter)')
    ax.plot([x_L5], [y_L5], [0], 'kx', label='Point de Lagrange L5')

    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_zlabel('z')
    ax.set_title("Astéroïde proche de L5")
    ax.legend()
    plt.show()
