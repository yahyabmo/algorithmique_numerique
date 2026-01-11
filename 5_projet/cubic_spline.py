import numpy as np;

def cubic_spline(x, y, n, yp0, ypn):
    '''
    x : array of n abcisses
    y : array of n ordonates such as y[i] = f(x[i])
    n : number of points considerated
    yp0 : first derivative of the interpolating function at point 0
    ypn : first derivative of the interpolating function at point n-1

    returns y2 : an array n-1 points that contains the second derivatives such as y2[i] = f''(x[i]) 
    '''
    y2 = np.zeros(n)
    u = np.zeros(n)

    if (yp0 > 0.99 * 10**30):
        y2[0] = 0.0
        u[0] = 0.0
    else:
        y2[0] = -0.5
        u[0] = (3.0 / (x[1] - x[0])) * ((y[1] - y[0]) / (x[1] - x[0]) - yp0)

    for i in range (1, n-1):
        sig = (x[i] - x[i-1]) / (x[i+1] - x[i-1])
        p = sig * y2[i-1] + 2.0
        y2[i] = (sig - 1.0) / p
        u[i] = (y[i+1] - y[i]) / (x[i+1] - x[i]) - (y[i] - y[i-1]) / (x[i] - x[i-1])
        u[i] = (6.0 * u[i] / (x[i+1] - x[i-1]) - sig * u[i-1]) / p

    if (ypn > 0.99 * 10**30):
        qn = 0.0
        un = 0.0
    else:
        qn = 0.5
        un = (3.0 / (x[n-1] - x[n-2])) * (ypn - (y[n-1] - y[n-2]) / (x[n-1] - x[n-2]))

    y2[n-1] = (un - qn * u[n-2]) / (qn * y2[n-2] + 1.0)

    k = n - 2
    while (k >= 0):
        y2[k] = y2[k] * y2[k+1] + u[k]
        k = k - 1

    return y2
