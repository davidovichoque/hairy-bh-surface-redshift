"""
Radial (l = 0) perturbations: master equation and growth rate of the unstable mode
(appendix "Perturbaciones radiales" of the paper; Anabalon & Deruelle 2013).

Gauge delta R = 0, p = e^{iEt} u(x)/R:
    d^2u/drho^2 + (E^2 - V_eff) u = 0,   drho = eta dx / f,
    V_eff = (Omega f / w0'^2) [ w0' phi0' V_phi - (f/(eta^2 Omega)) w0'^4
                                + (phi0'^2/2)(V/2 - 1/Omega) + w0'^2 (1/Omega - V/2 + V_phiphi) ],
    w0' = Omega'/(2 Omega),  phi0' = sqrt(nu^2-1)/x,  V(x) = -(f Omega)''/(eta^2 Omega^2),
    V_phi = V'(x)/phi0',  V_phiphi = V_phi'(x)/phi0'.

The potential is built symbolically (SymPy) from the closed forms of Omega and f and then
lambdified to NumPy.  The spectrum is obtained on a uniform rho grid with a second-order
finite-difference (tridiagonal) Hamiltonian; an unstable mode is a bound state E^2 = -Gamma^2 < 0,
growing as e^{Gamma t}.  A two-sided Numerov shooting is provided as an independent check.
"""
import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import brentq

_x, _nu, _eta, _al = sp.symbols('x nu eta alpha', positive=True)


def _build():
    Om = _nu**2*_x**(_nu-1)/(_eta**2*(_x**_nu-1)**2)
    f = _al*(1/(_nu**2-4) - _x**2/_nu**2*(1 + _x**(-_nu)/(_nu-2) - _x**_nu/(_nu+2))) + _x/Om
    phi0p = sp.sqrt(_nu**2-1)/_x
    w0p = sp.diff(Om, _x)/(2*Om)
    V = -sp.diff(f*Om, _x, 2)/(_eta**2*Om**2)
    Vp = sp.diff(V, _x)/phi0p
    Vpp = sp.diff(Vp, _x)/phi0p
    Veff = (Om*f/w0p**2)*(w0p*phi0p*Vp - f/(_eta**2*Om)*w0p**4 + phi0p**2/2*(V/2 - 1/Om) + w0p**2*(1/Om - V/2 + Vpp))
    return {'Veff': Veff, 'f': f, 'Om': Om, 'V': V}


_sym = _build()
Veff_np = sp.lambdify((_x, _nu, _eta, _al), _sym['Veff'], 'numpy')
Veff_mp = sp.lambdify((_x, _nu, _eta, _al), _sym['Veff'], 'mpmath')
f_np = sp.lambdify((_x, _nu, _eta, _al), _sym['f'], 'numpy')
Om_np = sp.lambdify((_x, _nu, _eta, _al), _sym['Om'], 'numpy')
V_np = sp.lambdify((_x, _nu, _eta, _al), _sym['V'], 'numpy')


def eta_from_xh(xh, nu, alpha):
    """eta such that f(x_h) = 0 (used for the Anabalon-Deruelle example, which fixes x_h and alpha)."""
    br = 1/(nu**2-4) - xh**2/nu**2*(1 + xh**(-nu)/(nu-2) - xh**nu/(nu+2))
    return np.sqrt(-alpha*br*nu**2/(xh**(2-nu)*(1-xh**nu)**2))


def xh_of(nu, eta, alpha, branch):
    g = lambda s: f_np(s, nu, eta, alpha)
    if branch == 'neg':
        xs = np.concatenate([1-np.logspace(-3, -0.3, 30), np.logspace(-0.4, -60, 1200)])
    else:
        xs = np.concatenate([1+np.logspace(-3, -0.3, 30), np.logspace(0.4, 60, 1200)])
    v = np.array([g(s) for s in xs])
    i = np.where(np.sign(v[:-1]) != np.sign(v[1:]))[0][0]
    return brentq(g, xs[i], xs[i+1], xtol=1e-300, rtol=1e-15)


def spectrum(nu, eta, alpha, branch='neg', Lh=None, Linf=None, N=400001, nmodes=3):
    """Lowest eigenvalues E^2 of the master equation on rho in [-Lh, Linf] (Dirichlet ends).

    Returns dict: xh, E2 (array of the lowest nmodes), rho, x(rho), Veff(rho), S (Simon integral),
    LT (Lieb-Thirring bound (1/2) int |Veff|_- drho) and n_minus (number of bound states among nmodes).
    """
    xh = xh_of(nu, eta, alpha, branch)
    sgn = 1.0 if branch == 'neg' else -1.0
    if branch == 'neg':
        xs = xh + (1-xh)*np.logspace(-12, -0.01, 3000)
    else:
        xs = 1 + (xh-1)*np.logspace(-12, -0.01, 3000)
    vs = Veff_np(xs, nu, eta, alpha)
    xm = xs[np.argmin(vs)]                                   # start the rho integration at the minimum
    if Linf is None: Linf = 400.0/eta
    if Lh is None: Lh = 400.0/eta
    rhs = lambda r, s: [sgn*f_np(s[0], nu, eta, alpha)/eta]
    sol_p = solve_ivp(rhs, [0, Linf], [xm], dense_output=True, rtol=1e-11, atol=1e-14, max_step=Linf/2000)
    sol_m = solve_ivp(rhs, [0, -Lh], [xm], dense_output=True, rtol=1e-11, atol=1e-14, max_step=Lh/2000)
    rho = np.linspace(-Lh, Linf, N)
    xr = np.where(rho >= 0, sol_p.sol(np.clip(rho, 0, None))[0], sol_m.sol(np.clip(rho, None, 0))[0])
    V = Veff_np(xr, nu, eta, alpha)
    fr = f_np(xr, nu, eta, alpha)
    V[~np.isfinite(V) | (fr <= 0)] = 0.0                      # beyond the numerically resolved horizon
    h = rho[1]-rho[0]
    w, v = eigh_tridiagonal(2/h**2 + V, -np.ones(N-1)/h**2, select='i', select_range=(0, nmodes-1))
    S = np.trapezoid(V, rho)
    LT = 0.5*np.trapezoid(np.abs(np.minimum(V, 0)), rho)
    return {'xh': xh, 'E2': w, 'vec': v, 'rho': rho, 'x': xr, 'Veff': V, 'h': h,
            'S': S, 'LT': LT, 'n_minus': int(np.sum(w < 0))}


def numerov_eigenvalue(rho, V, E2_lo, E2_hi):
    """Independent check: two-sided Numerov shooting matched at the potential minimum; root of the
    log-derivative mismatch in [E2_lo, E2_hi]."""
    h = rho[1]-rho[0]
    im = int(np.argmin(V))

    def mismatch(E2):
        c = 1 + h*h*(E2-V)/12
        u = np.zeros_like(rho); u[1] = 1e-10
        for n in range(1, im+1):
            u[n+1] = ((12-10*c[n])*u[n] - c[n-1]*u[n-1])/c[n+1]
            if abs(u[n+1]) > 1e100: u[:n+2] *= 1e-100
        ub = np.zeros_like(rho); ub[-2] = 1e-10
        for n in range(len(rho)-2, im-1, -1):
            ub[n-1] = ((12-10*c[n])*ub[n] - c[n+1]*ub[n+1])/c[n-1]
            if abs(ub[n-1]) > 1e100: ub[n-1:] *= 1e-100
        return (u[im+1]-u[im-1])/(2*h*u[im]) - (ub[im+1]-ub[im-1])/(2*h*ub[im])
    return brentq(mismatch, E2_lo, E2_hi, xtol=1e-8)


def poschl_teller_check(N=200001, L=30.0):
    """Control: V = -2 sech^2(rho) has the bound state E^2 = -1 exactly."""
    rho = np.linspace(-L, L, N); h = rho[1]-rho[0]
    V = -2/np.cosh(rho)**2
    w = eigh_tridiagonal(2/h**2 + V, -np.ones(N-1)/h**2, select='i', select_range=(0, 0))[0]
    return w[0]


def horizon_coefficient(nu, eta, alpha, xh, branch='neg'):
    """c_h in V_eff ~ c_h f near the horizon (sign decides whether the barrier next to the horizon is positive)."""
    x = xh*(1 + 1e-6) if branch == 'neg' else xh*(1 - 1e-6)
    return float(Veff_np(x, nu, eta, alpha)/f_np(x, nu, eta, alpha))
