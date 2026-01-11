import matplotlib.pyplot as plt
import numpy as np
from math import *
from cholesky import *
from cholesky_incomplet import *

def complete_cond(M):
    invT = np.linalg.inv(complete(M))
    A = np.matmul(invT, np.matrix.transpose(invT))
    return np.linalg.cond(A)

def incomplete_cond(M):
    invT = np.linalg.inv(incomplete(M))
    A = np.matmul(invT, np.matrix.transpose(invT))
    return np.linalg.cond(A)

# Density versus conditionnement graph of 6x6 matrices
def plot_cond():
    x = [(30+i)/100 for i in range(60)]
    incomplete_curve = []
    complete_curve = []
    for density in x:
        complete_cond_average = 0
        incomplete_cond_average = 0
        #average of 10 matrices
        for i in range(10):
            M = generator(6, density)
            complete_cond_average += complete_cond(M)/10
            incomplete_cond_average += incomplete_cond(M)/10
        #Adding averages to curve
        incomplete_curve.append(incomplete_cond_average)
        complete_curve.append(complete_cond_average)

    #plotting
    plt.plot(x, incomplete_curve, label="imcomplete")
    plt.plot(x, complete_curve, label="complete")
    plt.yscale("log")
    plt.legend()
    plt.xlabel("Densité de la matrice")
    plt.ylabel("Conditionnement (log scale)")
    plt.title("Conditionnement moyen sur 10 matrices 6x6 \n en fonction de leur densité")
    plt.show()

plot_cond()