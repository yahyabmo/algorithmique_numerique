import numpy as np
import matplotlib.pyplot as plt

from interpolation import *
from cubic_spline import *

simple_example = {
    "func": lambda a : a*a,
    "x": [0, 0.5, 1],
    "y": [0, 0.25, 1],
    "n": 3,
    "yp1": 0,
    "ypn": 2,
}

sin_example = {
    "func": lambda a : np.sin(a),
    "x": [0.49, 1.5, 3.5, 6.98, 7.79, 9.42],
    "y": np.sin([0.49, 1.5, 3.5, 6.98, 7.79, 9.42]),
    "n": 6,
    "yp1": 1,
    "ypn": -1,
}

def get_interpol_func(entry):
    y2 = cubic_spline(entry['x'], entry['y'], entry['n'], entry['yp1'], entry['ypn'])
    return lambda a : splint(entry['x'], entry['y'], y2, entry['n'], a);

def graph_compare_functions(xMin, xMax, xNb, functions, styles, scatter=[]):
    fig, ax = plt.subplots()
    axis = np.linspace(xMin, xMax, xNb)
    
    for i in range(len(functions)):
        y = [functions[i](x) for x in axis]
        ax.plot(axis, y, styles[i])

    for couple in scatter:
        ax.scatter(couple[0], couple[1], color="black", marker="x")

    plt.show()

def graph_compare_interpol(xNb, entry):
    graph_compare_functions(min(entry["x"]), max(entry['x']), xNb,
                            (entry["func"], get_interpol_func(entry)),
                            (':', '-'),
                            [(entry["x"], entry['y'])])

#graph_compare_interpol(100, simple_example)
graph_compare_interpol(100, sin_example)
