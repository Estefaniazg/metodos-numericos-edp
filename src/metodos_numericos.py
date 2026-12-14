"""Diferencias finitas, Rayleigh-Ritz, elemento finito 1D y splines cúbicos.
Problema de prueba común: -u'' = pi^2 sin(pi x), u(0)=u(1)=0  ->  u(x) = sin(pi x)

Uso:  python src/metodos_numericos.py
"""
from pathlib import Path
import numpy as np
from scipy.linalg import solve_banded
from scipy.interpolate import CubicSpline

RAIZ = Path(__file__).resolve().parent.parent
exacta = lambda x: np.sin(np.pi * x)
carga = lambda x: np.pi**2 * np.sin(np.pi * x)


def df_lineal(a, b, alpha, beta, N, p, q, r):
    """PVF lineal y'' = p y' + q y + r, y(a)=alpha, y(b)=beta. Sistema tridiagonal (Thomas vía solve_banded)."""
    h = (b - a) / N
    x = np.linspace(a, b, N + 1)
    xi = x[1:-1]
    diag = -(2 + h**2 * q(xi))
    sub = 1 + h / 2 * p(xi)      # coeficiente de w_{i-1}
    sup = 1 - h / 2 * p(xi)      # coeficiente de w_{i+1}
    rhs = h**2 * r(xi)
    rhs[0] -= sub[0] * alpha
    rhs[-1] -= sup[-1] * beta
    ab = np.zeros((3, N - 1))
    ab[0, 1:], ab[1], ab[2, :-1] = sup[:-1], diag, sub[1:]
    w = np.concatenate([[alpha], solve_banded((1, 1), ab, rhs), [beta]])
    return x, w


def rayleigh_ritz(N, f=carga):
    """Base sin(j pi x): K diagonal. Devuelve coeficientes y función aproximante."""
    j = np.arange(1, N + 1)
    K = (j * np.pi) ** 2 / 2
    pts, wts = np.polynomial.legendre.leggauss(50)
    xs = 0.5 * (pts + 1)
    F = np.array([np.sum(wts * f(xs) * np.sin(k * np.pi * xs)) * 0.5 for k in j])
    c = F / K
    return c, lambda x: sum(c[i] * np.sin((i + 1) * np.pi * x) for i in range(N))


def fem1d(N, f=carga):
    """FEM 1D, elementos lineales, carga integrada con punto medio."""
    h = 1.0 / N
    x = np.linspace(0, 1, N + 1)
    K = np.zeros((N + 1, N + 1)); F = np.zeros(N + 1)
    Ke = np.array([[1, -1], [-1, 1]]) / h
    for e in range(N):
        Fe = f((x[e] + x[e + 1]) / 2) * h / 2 * np.ones(2)
        idx = [e, e + 1]
        F[idx] += Fe
        K[np.ix_(idx, idx)] += Ke
    K[0, :] = K[-1, :] = 0; K[0, 0] = K[-1, -1] = 1; F[0] = F[-1] = 0
    return x, np.linalg.solve(K, F)


def spline_natural_manual(x, y):
    """Coeficientes c_i del spline cúbico natural (sistema tridiagonal)."""
    n = len(x) - 1; h = np.diff(x)
    A = np.zeros((n - 1, n - 1)); rhs = np.zeros(n - 1)
    for i in range(1, n):
        A[i-1, i-1] = 2 * (h[i-1] + h[i])
        if i > 1: A[i-1, i-2] = h[i-1]
        if i < n - 1: A[i-1, i] = h[i]
        rhs[i-1] = 3 * ((y[i+1] - y[i]) / h[i] - (y[i] - y[i-1]) / h[i-1])
    return np.concatenate([[0], np.linalg.solve(A, rhs), [0]])


def orden(errores, hs):
    return np.polyfit(np.log(hs), np.log(errores), 1)[0]


if __name__ == "__main__":
    filas = []
    print("== Diferencias finitas (error máx. nodal) ==")
    Ns = [10, 20, 40, 80, 160]; errs = []
    for N in Ns:
        x, w = df_lineal(0, 1, 0, 0, N, lambda x: 0*x, lambda x: 0*x, lambda x: -carga(x))
        errs.append(np.max(np.abs(w - exacta(x)))); print(f"  N={N:4d}  error={errs[-1]:.3e}")
    print(f"  orden observado ≈ {orden(errs, 1/np.array(Ns)):.2f} (teórico 2)")
    # prueba con p(x) != 0: y = sin(pi x) => y'' = p y' + r con p=1
    x, w = df_lineal(0, 1, 0, 0, 80, lambda x: 1+0*x, lambda x: 0*x,
                     lambda x: -np.pi**2*np.sin(np.pi*x) - np.pi*np.cos(np.pi*x))
    print(f"  prueba con p(x)=1, N=80: error={np.max(np.abs(w-exacta(x))):.3e}")

    print("\n== Rayleigh-Ritz (base senoidal) ==")
    xs = np.linspace(0, 1, 400)
    for N in [1, 2, 3, 5]:
        c, u = rayleigh_ritz(N)
        print(f"  N={N}  error L∞={np.max(np.abs(u(xs)-exacta(xs))):.2e}")

    print("  (con f=pi^2 sin(pi x) la solución es el primer elemento de la base: caso trivial)")
    print("  Carga constante f=1, exacta u=x(1-x)/2:")
    for N in [1, 3, 5, 9, 19]:
        c, u = rayleigh_ritz(N, f=lambda x: np.ones_like(x))
        print(f"  N={N:2d}  error L∞={np.max(np.abs(u(xs)-xs*(1-xs)/2)):.2e}")

    print("\n== FEM 1D lineal ==")
    errs = []
    for N in Ns:
        x, u = fem1d(N); errs.append(np.max(np.abs(u - exacta(x)))); print(f"  N={N:4d}  error nodal={errs[-1]:.3e}")
    print(f"  orden observado ≈ {orden(errs, 1/np.array(Ns)):.2f}")

    print("\n== Spline cúbico natural ==")
    for nodos in [6, 11, 21, 41]:
        xk = np.linspace(0, 5, nodos); xf = np.linspace(0, 5, 2000)
        cs = CubicSpline(xk, np.sin(xk), bc_type="natural")
        print(f"  sin(x) en [0,5], {nodos:3d} nodos: error L∞={np.max(np.abs(cs(xf)-np.sin(xf))):.2e}")
    xk = np.linspace(0, 5, 6)
    c_man = spline_natural_manual(xk, np.sin(xk)); cs = CubicSpline(xk, np.sin(xk), bc_type="natural")
    print("  coincide manual vs SciPy:", np.allclose(c_man[:-1], cs.c[1]))
    xk = np.linspace(0, 1, 11); xf = np.linspace(0, 1, 2000)
    cs = CubicSpline(xk, exacta(xk), bc_type="natural")
    print(f"  sin(pi x) en [0,1], 11 nodos (BC natural compatibles): error={np.max(np.abs(cs(xf)-exacta(xf))):.2e}")
