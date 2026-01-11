import sys
import numpy as np
import matplotlib.pyplot as plt
import math

from interpolation import *
from cubic_spline import *
from load_foil import *

(dim,ex,ey,ix,iy) = load_foil("airfoil.dat")

xae = ex
yae = ey
ne = math.floor(dim[0])
y2ae = cubic_spline(xae, yae, ne, (ey[1]-ey[0])/(ex[1]-ex[0]), (ey[-1]-ey[-2])/(ex[-1]-ex[-2]))

xai = ix
yai = iy
ni = math.floor(dim[1])
y2ai = cubic_spline(xai, yai, ni, (iy[1]-iy[0])/(ix[1]-ix[0]), (iy[-1]-iy[-2])/(ix[-1]-ix[-2]))

axis = np.linspace(min(min(ex), min(ix)), max(max(ex), max(ix)), 3000)

#################################################

fig, ax = plt.subplots()
print(axis)
ye = [splint(xae, yae, y2ae, ne, x) for x in axis]
ax.plot(axis, ye)
yi = [splint(xai, yai, y2ai, ni, x) for x in axis]
ax.plot(axis, yi)
ax.axis("equal")

plt.show()

#################################################

# 1. Évaluer f_sup (extrados) et f_inf (intrados)
f_sup = np.array([splint(xae, yae, y2ae, ne, x) for x in axis])
f_inf = np.array([splint(xai, yai, y2ai, ni, x) for x in axis])

# 2. Calcul des hauteurs minimales et maximales
h_min = np.min(f_inf)
h_max = np.max(f_sup)

# 3. Génération des lignes de courant (lambda ∈ [0, 1] pour au-dessus, [-1, 0] pour en-dessous)
n_streamlines = 30
lambdas_above = np.linspace(0, 1, n_streamlines)
lambdas_below = np.linspace(-1, 0, n_streamlines)

# 4. Tracé
fig, ax = plt.subplots()

# Airflow au-dessus de l'aile
for λ in lambdas_above:
    y_lambda = (1 - λ) * f_sup + λ * (3 * h_max)
    ax.plot(axis, y_lambda, color='black', linewidth=0.8)

# Airflow en-dessous de l'aile
for λ in lambdas_below:
    y_lambda = (1 + λ) * f_inf - λ * (3 * h_min)
    ax.plot(axis, y_lambda, color='black', linewidth=0.8)

# Tracé de l’aile
ax.plot(axis, f_sup, color='blue')
ax.plot(axis, f_inf, color='blue')
ax.set_title("Laminar airflow around the airfoil")
ax.axis("equal")
plt.tight_layout()
plt.show()

#################################################

#################################################

rho = 1.225  # densité de l'air (kg/m^3)

# 1. Évaluer f_sup (extrados) et f_inf (intrados)
f_sup = np.array([splint(xae, yae, y2ae, ne, x) for x in axis])
f_inf = np.array([splint(xai, yai, y2ai, ni, x) for x in axis])

# 2. Calcul des hauteurs minimales et maximales
h_min = np.min(f_inf)
h_max = np.max(f_sup)

# 3. Génération des lignes de courant (lambda ∈ [0, 1] pour au-dessus, [-1, 0] pour en-dessous)
n_streamlines = 30
lambdas_above = np.linspace(0, 1, n_streamlines)
lambdas_below = np.linspace(-1, 0, n_streamlines)

# Presions au-dessus de l'aile
y_lambdas_above = np.zeros((n_streamlines, len(axis)))
pressure_above = np.array(n_streamlines * [0.])
for i in range(n_streamlines):
    λ = lambdas_above[i]
    y_lambdas_above[i] = np.array((1 - λ) * f_sup + λ * (3 * h_max))
    dx = np.diff(axis)
    dy = np.diff(y_lambdas_above[i])
    length = np.sum(np.sqrt(dx**2 + dy**2))
    V = 1 / (length)
    pressure_above[i] = 0.5 * rho * V**2

# Pression en-dessous de l'aile
y_lambdas_below = np.zeros((n_streamlines, len(axis)))
pressure_below = np.array(n_streamlines * [0.])
for i in range(n_streamlines):
    λ = lambdas_below[i]
    y_lambdas_below[i] = np.array((1 + λ) * f_inf - λ * (3 * h_min))
    dx = np.diff(axis)
    dy = np.diff(y_lambdas_below[i])
    length = np.sum(np.sqrt(dx**2 + dy**2))
    V = 1 / (length)
    pressure_below[i] = 0.5 * rho * V**2
"""y_lambdas_below = np.array(n_streamlines * [0.])
for i in range(n_streamlines):
    λ = lambdas_below[i]
    y_lambdas_below[i] = (1 + λ) * f_inf - λ * (3 * h_min)"""

#prise en compte de la pression statique
delta = np.min(pressure_below) - np.min(pressure_above)
pressure_above = pressure_above + delta

# Tracé
#y_axis = np.linspace(0.5, -0.5, len(axis))
#y_axis = np.linspace(3*h_max, 3*h_min, math.ceil(len(axis)/(3*(h_max-h_min))))
y_axis = np.linspace(4*h_max, 4*h_min, math.ceil(len(axis)/(4*(h_max-h_min))))
base_pressure = min(np.min(pressure_above), np.min(pressure_below))
pressure_map = np.full((len(y_axis), len(axis)), base_pressure)
for i in range(len(y_axis)):
    for j in range(len(axis)):
        if (y_axis[i] > f_sup[j] and y_axis[i] < 3*h_max):
            #λ = min(math.floor((3*h_max-f_sup[j])/(y_axis[i]-f_sup[j])), n_streamlines-1)
            """λ = 0
            dist = 3*h_max
            for k in range(n_streamlines):
                if (abs(y_axis[i]-y_lambdas_above[k][j]) < dist):
                    dist = abs(y_axis[i]-y_lambdas_above[k][j])
                    λ = k"""
            #pressure_map[i][j] = pressure_above[λ]

            λ_float = (3*h_max-f_sup[j])/(y_axis[i]-f_sup[j])
            λ_floor = min(math.floor(λ_float), n_streamlines-1)
            λ_ceil = min(math.ceil(λ_float), n_streamlines-1)   
            if (λ_floor != λ_ceil):
                pressure_map[i][j] = (λ_ceil - λ_float) * pressure_above[λ_floor] + (λ_float - λ_floor) * pressure_above[λ_ceil]
            else:
                pressure_map[i][j] = pressure_above[λ_floor]
        if (y_axis[i] < f_inf[j] and y_axis[i] > 3*h_min):
            λ = n_streamlines-1-min(-math.ceil((f_inf[j]-3*h_min)/(y_axis[i]-f_inf[j])), n_streamlines-1)
            """λ = 0
            dist = 3*h_min
            for k in range(n_streamlines):
                if (abs(y_axis[i]-y_lambdas_below[k][j]) < dist):
                    dist = abs(y_axis[i]-y_lambdas_below[k][j])
                    λ = k"""
            pressure_map[i][j] = pressure_below[λ]

            """λ_float = n_streamlines-3-((f_inf[j]-3*h_min)/(y_axis[i]-f_inf[j]))
            λ_floor = min(math.floor(λ_float), n_streamlines-1)
            λ_ceil = min(math.ceil(λ_float), n_streamlines-1)
            print(λ_float, λ_floor, λ_ceil)
            if (λ_floor != λ_ceil):
                pressure_map[i][j] = (λ_ceil - λ_float) * pressure_below[λ_floor] + (λ_float - λ_floor) * pressure_below[λ_ceil]
            else:
                pressure_map[i][j] = pressure_below[λ_floor]"""

plt.imshow(
    pressure_map,
    extent=[axis[0], axis[-1], y_axis[-1], y_axis[0]],
    cmap='hot',
    vmin=np.min(pressure_map),
    vmax=np.max(pressure_map),
    aspect='equal'
)
plt.title("Pressure map around the airfoil")
plt.colorbar(label="Normalized dynamic pressure")
plt.show()