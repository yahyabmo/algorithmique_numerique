import math

def make_L(k):
    L = []
    for i in range(k):  
        L.append(math.log(1 + (1 / (10**(-i)))))
    return L

def make_A(k):
    A = []
    for i in range(k):
        A.append(math.atan(1 / (10**(-i))))
    return A

def LN(x, n):
    L = make_L(n)
    k = 0
    y = 0
    p = 1
    while k < n:  
        while x >= p + p * (10**(-k)):
            y += L[k]
            p += p * (10**(-k))
        k += 1
    return y + (x / p) - 1

def EXP(x, n):
    L = make_L(n)
    k = 0
    y = 1
    while k < n:  
        while x >= L[k]:
            x -= L[k]
            y += y * (10**(-k))
        k += 1
    return y + y * x

def ARCTAN(x, n):
    A = make_A(n)
    k = 0
    y = 1
    r = 0
    while k < n: 
        while x < y * (10**(-k)):
            k += 1
            if k >= n:  
                return r + (x / y)
        xp = x - y * (10**(-k))
        y = x + y * (10**(-k))
        x = xp
        r += A[k]
    return r + (x / y)

def TAN(x, n):
    A = make_A(n)
    k = 0
    num = 0 
    denom = 1
    while k < n:  
        while x >= A[k]:
            x -= A[k]
            num_new = num + denom * (10**(-k))
            denom -= num * (10**(-k))
            num = num_new
        k += 1
    return (num + x * denom) / (denom - x * num)

print("LN(2, 10) =", LN(2, 10))
print("EXP(1, 10) =", EXP(1, 10))
print("ARCTAN(1, 10) =", ARCTAN(1, 10))
print("TAN(0.5, 10) =", TAN(0.5, 10))

print("math.log(2) =", math.log(2))
print("math.exp(1) =", math.exp(1))
print("math.atan(1) =", math.atan(1))
print("math.tan(0.5) =", math.tan(0.5))
