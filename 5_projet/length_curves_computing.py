import numpy as np



       #######################################################
       ##                   methode d'integration           ##
       #######################################################



def integration_n_left_rectangle(f, a, b, N):
    if N < 1:
        raise ValueError("N<1")
    h = (b - a) / N
    s = 0
    for k in range(N):
        s += f(a + k * h)
    return h * s

def integration_n_right_rectangle(f, a, b, N):
    if N < 1:
        raise ValueError("N<1")
    h = (b - a) / N
    s = 0
    for k in range(1, N + 1):
        s += f(a + k * h)
    return h * s

def integration_n_mid_point(f, a, b, N):
    if N < 1:
        raise ValueError("N<1")
    h = (b - a) / N
    s = 0
    aa = a + 0.5*h
    for i in range(N):
        s += f(aa + i * h)
    return h * s

def integration_n_trapezoidal(f, a, b, N):
    if N < 1:
        raise ValueError("N<1")
    h = (b - a) / N
    s = 0
    for i in range(1, N):
        s += f(a + i * h)
    return h * ((f(a) + f(b)) / 2 + s)

def integration_n_Simpson(f, a, b, N):

    if N < 1:
        raise ValueError("N<1")
    h = (b - a) / N
    aa = a + h*0.5
    somme_1 = 0
    somme_2 = f(aa)
    for i in range(1,N):
        somme_1 += f(a+ i*h)
        somme_2 += f(aa + i*h)
    
    return h*( (f(a)+f(b))/6 +(1/3)*somme_1 +(2/3)*somme_2)



       #######################################################
       ##             les methodes doublement pas           ##
       #######################################################



#for now just left
def doublement_pas_rectangle_left(f, a, b, N, eps):
    h = (b-a)/N
    def next_rectangle( N, h, I_n):
        somme = 0
        aa = a +h*0.5
        for i in range(N):
            somme += f(aa+h*i)
        return 2*N, h*0.5, 0.5*I_n + h*0.5*somme

    I_n = integration_n_left_rectangle(f, a, b, N)
    N_max = 10**8
    N, h, I_2n = next_rectangle( N, h, I_n)
    while(abs(I_n-I_2n)>=eps and N<N_max):
        I_n = I_2n
        N, h, I_2n = next_rectangle( N, h, I_n)
    return I_2n




def doublement_pas_trapeze(f, a, b, N, eps):
    def next_trapeze(N, h, I_n):
        aa = a + h*0.5
        somme = 0
        for i in range(N):
            somme += f(aa + h*i)
        return 2*N, h*0.5, 0.5*I_n + h*0.5*somme

    N_max = 10**8
    I_n = integration_n_trapezoidal(f, a, b, N)

    h = (b - a) / N

    N, h, I_2n = next_trapeze(N, h, I_n)

    while abs(I_n - I_2n) >= eps and N < N_max:
        I_n = I_2n
        N, h, I_2n = next_trapeze(N, h, I_n)

    return I_2n


def doublement_pas_middle(f, a, b, N, eps):
    N_max= 10**8
    
    def next_middle(N, h, I_n):
        a1 = a + h/6
        a2 = a + 5*h/6
        somme = 0
        for i in range(N):
            somme += f(a1 + h*i) + f(a2 + h*i)
        return 3*N, h/3, I_n/3 + h*somme/3
    
    I_n = integration_n_mid_point(f, a, b, N)
    
    h = (b - a)/N
    
    N, h, I_3n = next_middle(N, h, I_n)
    
    while (abs(I_n - I_3n) >= eps) and (N < N_max):
        I_n = I_3n
        N, h, I_3n = next_middle(N, h, I_n)
    
    return I_3n


def doublement_pas_simpson(f, a, b, N, eps):
    N_max = 10**8
    h = (b - a) / N 
    aa = a + h * 0.5
    
    I0 = (f(a) + f(b)) / 6
    I1 = sum(f(a + i * h) for i in range(1, N))  
    I2 = sum(f(aa + i * h) for i in range(N))     
    I_n = [I0, I1, I2]
    
    def next_simpson(N, h, I_n):
        new_h = h / 2
        x_mid = [a + (i + 0.5)*new_h for i in range(2*N)]
        somme = sum(f(x) for x in x_mid)
        return 2*N, new_h, [I_n[0], I_n[1] + I_n[2], somme]
    
    N, h, I_2n = next_simpson(N, h, I_n)
    integral_n = 2*h * (I_n[0] + I_n[1]/3 + 2*I_n[2]/3)
    integral_2n = h * (I_2n[0] + I_2n[1]/3 + 2*I_2n[2]/3)
    
    while abs(integral_2n - integral_n) >= eps and N < N_max:
        I_n = I_2n
        N, h, I_2n = next_simpson(N, h, I_n)
        integral_n = integral_2n
        integral_2n = h * (I_2n[0] + I_2n[1]/3 + 2*I_2n[2]/3)
    
    return integral_2n


    return integral_2n
