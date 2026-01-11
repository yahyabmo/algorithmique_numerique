import os
import numpy as np
import matplotlib.pyplot as plt

# On importe la méthode d'intégration et la boucle n-step
from resolv_edo import step_runge_kutta, meth_n_step

# Créer le dossier img/ s'il n'existe pas
os.makedirs("img", exist_ok=True)

# Paramètres physiques
g  = 9.81
L1 = L2 = 1.0
m1 = m2 = 1.0

# Système du pendule double
def double_pendulum(t, y):
    θ1, ω1, θ2, ω2 = y
    delta = θ2 - θ1
    den   = m1 + m2 * np.sin(delta)**2

    dθ1dt = ω1
    dθ2dt = ω2

    dω1dt = (
        m2 * g * np.sin(θ2) * np.cos(delta)
      - m2 * np.sin(delta) * (L1*ω1**2 * np.cos(delta) + L2*ω2**2)
      - (m1 + m2) * g * np.sin(θ1)
    ) / (L1 * den)

    dω2dt = (
        (m1 + m2) * (L1*ω1**2 * np.sin(delta)
                     - g * np.sin(θ2)
                     + g * np.sin(θ1) * np.cos(delta))
      + m2 * L2 * ω2**2 * np.sin(delta) * np.cos(delta)
    ) / (L2 * den)

    return np.array([dθ1dt, dω1dt, dθ2dt, dω2dt])

# Conditions initiales et pas de temps
y0 = np.array([np.pi/2, 0, np.pi/2 + 0.01, 0])
t0 = 0.0
tf = 20.0
h  = 0.004
n  = int((tf - t0) / h)

# Intégration RK4
t_vals, y_vals = meth_n_step(y0, t0, n, h, double_pendulum, step_runge_kutta)

# Séparation des résultats
θ1 = y_vals[:, 0]
θ2 = y_vals[:, 2]

# Coordonnées cartésiennes
x1 = L1 * np.sin(θ1)
y1 = -L1 * np.cos(θ1)
x2 = x1 + L2 * np.sin(θ2)
y2 = y1 - L2 * np.cos(θ2)

# Vérification des longueurs
r1 = np.hypot(x1, y1)
r2 = np.hypot(x2 - x1, y2 - y1)
print(f"Longueur moyenne L1 : {r1.mean():.4f}, écart max : {np.max(np.abs(r1 - L1)):.2e}")
print(f"Longueur moyenne L2 : {r2.mean():.4f}, écart max : {np.max(np.abs(r2 - L2)):.2e}")

# Tracé des angles 
plt.figure(figsize=(10, 5))
plt.plot(t_vals, θ1, label="θ₁ (RK4)")
plt.plot(t_vals, θ2, label="θ₂ (RK4)")
plt.xlabel("Temps (s)")
plt.ylabel("Angle (rad)")
plt.title("Évolution des angles")
plt.grid(True)
plt.legend()
plt.savefig("img/double_pendulum_angles_corrige.png")
plt.close()

# Tracé des trajectoires
plt.figure(figsize=(6, 6))
plt.plot(x1, y1, label="Masse m₁")
plt.plot(x2, y2, label="Masse m₂")
plt.xlabel("x (m)")
plt.ylabel("y (m)")
plt.title("Trajectoires du pendule double")
plt.axis("equal")
plt.grid(True)
plt.legend()
plt.savefig("img/double_pendulum_trajectoires_corrigees.png")
plt.close()
