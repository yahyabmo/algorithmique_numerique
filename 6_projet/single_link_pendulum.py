import os
import numpy as np
from scipy.integrate import quad
import matplotlib.pyplot as plt

#On suppose qu'il y a pas de frottements
#L'equation differentiel du mouvement est donc : theta" + omega**(2)*sin(theta) = 0
#l'energie mecanique est E = 1/2 * m * l**(2) * (theta')**(2) + m*g*l*(1-cos(theta)) = cte
#en utilisant la conservation de l'energie mecanique (pas de frottement) on trouve la periode:
# T = 4*sqrt(l/g)*integrale_de_0_a_theta0(1/sqrt(2*(cos(theta) - cos(theta0))))
#f = 1/T

def frequency(l, theta0, g=9.8):
    integrand = lambda theta: 1 / np.sqrt(2 * (np.cos(theta) - np.cos(theta0)))
    coeff = 4 * np.sqrt(l / g)
    I, err = quad(integrand, 0, theta0)
    T = coeff * I
    return 1 / T



l = 1.0    #en metre 
g = 9.8    #acceleration de pesanteur (approximation)
theta0_max = np.pi * 0.99  

theta0_values = np.linspace(0.01, theta0_max, 50)
frequencies = [frequency(l, theta0) for theta0 in theta0_values]


f0 = (1 / (2 * np.pi)) * np.sqrt(g / l)

plt.figure(figsize=(10, 6))
plt.plot(np.degrees(theta0_values), frequencies, 'b-', label='Solution exacte')
plt.axhline(f0, color='r', linestyle='--', label='Approximation petits angles')
plt.xlabel('Angle initial θ₀ (degrés)')
plt.ylabel('Fréquence (Hz)')
plt.title('Fréquence d\'un pendule simple en fonction de θ₀')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig("img/pendule_simple_frequency.png")
#
plt.show()
