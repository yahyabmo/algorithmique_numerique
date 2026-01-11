import matplotlib.pyplot as plt
import numpy as np

# Méthode d'Euler (ordre 1)
def step_euler(y,t,h,f):
    return y + h*f(t, y)  

# Méthode du point milieu (ordre 2)
def step_middle_point(y,t,h,f):
	y_half = y + (h / 2) * f(t, y)
	p = f(t + (h / 2), y_half)
	return y + h * p

# Méthode de Heun (ordre 2)
def step_heun(y,t,h,f):
	p1 = f(t,y)
	y2 = y + h*p1
	p2 = f(t+h,y2)
	return y + h * ((p1+p2)/2)

# Méthode de Runge-Kutta 4 (ordre 4)
def step_runge_kutta(y,t,h,f):
	p1 = f(t, y)
	y2 = y + 0.5* h* p1
	p2 = f(t + 0.5 * h, y2)
	y3 = y + 0.5 * h* p2
	p3 = f(t + 0.5 * h, y3)
	y4 = y + h* p3
	p4 = f(t + h, y4)
	return y + 1/6 * h * (p1 + 2*p2 + 2*p3 + p4)


#"n pas" avec une méthode donnée
def meth_n_step (y0, t0, n, h, f, meth):
	t_n = [t0]
	y_n = [y0]

	t = t0
	y = y0

	for i in range(n):
		y = meth(y, t, h, f)
		t = t + h
        
		t_n.append(t)
		y_n.append(y)
    
	return np.array(t_n), np.array(y_n)

#fonction qui calcule avec un epsilon
def meth_epsilon (y0, t0, tf, eps, f, meth):
	t_n = [t0]
	y_n = [y0]
	t = t0
	y = y0
	h = (tf - t0) 
	while t < tf:
		y1 = meth(y, t, h, f)
		y_half = meth(y, t, h/2, f)
		y2 = meth(y_half, t + h/2, h/2, f)
		error = np.linalg.norm(y2 - y1)
		if (error < eps):
			t += h
			y = y2
			t_n.append(t)
			y_n.append(y)
		else:
			h /= 2
	return np.array(t_n), np.array(y_n)


# Exemple d'application simple
if __name__ == "__main__":
	f = lambda t, y : y / (1 + t**2)
	t_vals, y_vals = meth_n_step (1, 0, 5000, 0.004, f, step_euler)
	y_exact = lambda t: np.exp(np.arctan(t)) #donné dans le cours

	plt.plot(t_vals, y_vals, label="Méthode du point milieu (dimension 1)")
	plt.plot(t_vals, [y_exact(t) for t in t_vals], '--', label="Solution exacte")
	plt.legend()
	plt.title("EDO: y' = y / (1 + t²), y(0)=1")
	plt.xlabel("t")
	plt.ylabel("y")
	plt.grid(True)
	plt.show()