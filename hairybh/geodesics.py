"""
Geodesics of the nu-family in the equatorial plane (units M = 1, mpmath at 30 digits).

Null geodesics (eq. geonull3):     (dx/dphi)^2 = [b^-2 - f(x)] / eta^2
Timelike geodesics (eq. pothairy1): E^2 - 1 = eta^2 J^2 (dx/dphi)^2 + U_eff(x),
                                   U_eff(x) = Omega f (1 + J^2/Omega) - 1
Photon sphere (eq. ec11):          x_0^nu = [alpha + eta^2 (2-nu)] / [alpha + eta^2 (2+nu)],  b_0 = 1/sqrt(f(x_0))
Deflection (eq. deflection):       Delta phi(b) = 2 int_{x_min}^{1} eta dx / sqrt(b^-2 - f) - pi
Crossing angle (eq. angle):        tan psi = r |dphi/dr|;  at the horizon tan psi_h = (b/r_h) e^{-delta(r_h)}

Orbits are obtained by direct quadrature of the first integral (tanh-sinh, adaptive) on a
logarithmic grid in x, as described in the appendix "Ecuaciones orbitales y metodo numerico".
"""
import mpmath as mp
from .solution import Omega, f, dOmega, r_of_x, x_of_r, e_minus_delta, Config

mp.mp.dps = 30


# ----------------------------------------------------------------------------
# photon sphere, shadow, Lyapunov exponent
# ----------------------------------------------------------------------------
def photon_sphere(c: Config):
    """x_0, r_0 and the critical impact parameter b_0 (shadow radius) of configuration c."""
    x0 = ((c.alpha + c.eta**2*(2-c.nu))/(c.alpha + c.eta**2*(2+c.nu)))**(1/c.nu)
    r0 = c.r(x0)
    b0 = 1/mp.sqrt(c.f(x0))
    return x0, r0, b0


def lyapunov(c: Config):
    """Coordinate-time Lyapunov exponent of the photon sphere and the orbital frequency.
    Closed form: lambda_L = Omega_c = sqrt(f(x_0)) = 1/b_0 for the whole family (abar = Omega_c/lambda_L = 1).
    Returned as (lambda_L from the general areal-gauge formula, Omega_c), so that abar can be checked."""
    x0, r0, b0 = photon_sphere(c)
    N = lambda s: c.N(s)
    F = lambda s: c.F(s)
    bc2 = r0**2/N(x0)

    def V(rr):                       # V(r) = F (1/N - b_c^2/r^2),  E = 1
        s = c.x(rr)
        return F(s)*(1/N(s) - bc2/rr**2)
    # second derivative by a 5-point stencil (V involves the numerical inversion x(r), so a
    # moderate step is more reliable than mpmath's extrapolated differentiation)
    h = r0*mp.mpf('1e-5')
    Vpp = (-V(r0+2*h) + 16*V(r0+h) - 30*V(r0) + 16*V(r0-h) - V(r0-2*h))/(12*h**2)
    tdot = 1/N(x0)
    lam = mp.sqrt(Vpp/(2*tdot**2))
    Omc = mp.sqrt(N(x0))/r0
    return lam, Omc


# ----------------------------------------------------------------------------
# null orbits
# ----------------------------------------------------------------------------
def _log_grid(xa, xb, n):
    return [xa*(xb/xa)**(mp.mpf(k)/n) for k in range(n+1)]


def turning_point(c: Config, b):
    """x_min with f(x_min) = b^-2 (exists for b > b_0), between the photon sphere and infinity."""
    x0, r0, b0 = photon_sphere(c)
    b = mp.mpf(b)
    if b <= b0:
        return None
    g = lambda s: c.f(s) - 1/b**2
    if c.branch == 'neg':
        lo, hi = x0, 1 - mp.mpf(10)**(-25)
    else:
        lo, hi = 1 + mp.mpf(10)**(-25), x0
    for _ in range(200):
        m = (lo+hi)/2
        if g(m)*g(lo) <= 0:
            hi = m
        else:
            lo = m
    return (lo+hi)/2


def null_orbit(c: Config, b, r_start=400, n=400, x_end=None, r_end=None):
    """Inward null ray with impact parameter b, integrated from r = r_start along phi = 0.

    Returns a list of (x, r, phi).  For b < b_0 the ray crosses the horizon and the quadrature
    continues inside it (x and phi stay good coordinates) down to x_end (default x_h/50) or r_end.
    For b > b_0 the ray turns at x_min and comes back out to r_start (the outgoing half is the
    mirror image; the square-root singularity is removed by x = x_min + (x_a - x_min) t^2).
    """
    b = mp.mpf(b)
    xs0 = c.x(r_start)
    integrand = lambda y: c.eta/mp.sqrt(1/b**2 - c.f(y))
    xmin = turning_point(c, b)
    pts = []
    phi = mp.mpf(0)
    if xmin is None:                                   # captured ray
        if x_end is None:
            x_end = c.x(r_end) if r_end is not None else (c.xh/50 if c.branch == 'neg' else c.xh*50)
        xs = _log_grid(xs0, x_end, n)
        for k in range(1, n+1):
            phi += abs(mp.quad(integrand, [xs[k-1], xs[k]]))
            pts.append((xs[k], c.r(xs[k]), phi))
        return pts
    # scattered ray: substitution x = xmin + (xs0 - xmin) t^2, t from 1 to 0
    ts = [mp.mpf(k)/n for k in range(n, -1, -1)]
    xt = lambda t: xmin + (xs0 - xmin)*t**2
    integrand_t = lambda t: 2*(xs0 - xmin)*t*c.eta/mp.sqrt(1/b**2 - c.f(xt(t)))
    for k in range(1, n+1):
        phi += abs(mp.quad(integrand_t, [ts[k-1], ts[k]]))
        pts.append((xt(ts[k]), c.r(xt(ts[k])), phi))
    phi_turn = phi
    inward = pts[:]
    for (x_, r_, p_) in reversed(inward[:-1]):          # outgoing half
        pts.append((x_, r_, 2*phi_turn - p_))
    return pts


def schwarzschild_null_orbit(b, r_start=400, n=400, r_end=None):
    """Same quadrature for Schwarzschild with M = 1: dphi/dr = 1/(r^2 sqrt(b^-2 - (1-2/r)/r^2))."""
    b = mp.mpf(b)
    b0 = 3*mp.sqrt(3)
    integrand = lambda r: 1/(r**2*mp.sqrt(1/b**2 - (1-2/r)/r**2))
    pts = []
    phi = mp.mpf(0)
    if b <= b0:
        r_end = mp.mpf(r_end) if r_end is not None else mp.mpf('0.05')
        rs = _log_grid(mp.mpf(r_start), r_end, n)
        for k in range(1, n+1):
            phi += abs(mp.quad(integrand, [rs[k-1], rs[k]]))
            pts.append((rs[k], rs[k], phi))
        return pts
    # turning point: r^2/(1-2/r) = b^2, largest root
    g = lambda r: 1/b**2 - (1-2/r)/r**2
    lo, hi = mp.mpf(3), mp.mpf(r_start)
    for _ in range(200):
        m = (lo+hi)/2
        if g(m) <= 0:
            lo = m
        else:
            hi = m
    rmin = (lo+hi)/2
    ts = [mp.mpf(k)/n for k in range(n, -1, -1)]
    rt = lambda t: rmin + (r_start - rmin)*t**2
    integrand_t = lambda t: 2*(r_start - rmin)*t/(rt(t)**2*mp.sqrt(g(rt(t))))
    for k in range(1, n+1):
        phi += abs(mp.quad(integrand_t, [ts[k-1], ts[k]]))
        pts.append((rt(ts[k]), rt(ts[k]), phi))
    phi_turn = phi
    inward = pts[:]
    for (x_, r_, p_) in reversed(inward[:-1]):
        pts.append((x_, r_, 2*phi_turn - p_))
    return pts


def xy(pts):
    """(r cos phi, r sin phi) of a list of (x, r, phi)."""
    return [(float(r*mp.cos(p)), float(r*mp.sin(p))) for (_, r, p) in pts]


def crossing_angle_horizon(c: Config, b):
    """tan psi_h = (b/r_h) e^{-delta(r_h)} (eq. angle); returns psi_h in degrees."""
    return float(mp.atan(mp.mpf(b)/c.rh*c.ed)*180/mp.pi)


def psi_along_null(c: Config, b, x):
    """Angle psi(r) between the ray and the radial direction at x: tan psi = r (dphi/dx)/(dr/dx)."""
    b = mp.mpf(b)
    dphidx = c.eta/mp.sqrt(abs(1/b**2 - c.f(x)))
    drdx = dOmega(x, c.nu, c.eta)/(2*c.r(x))
    return mp.atan(c.r(x)*dphidx/abs(drdx))


# ----------------------------------------------------------------------------
# deflection angle
# ----------------------------------------------------------------------------
def deflection(c: Config, b, n=40):
    """Delta phi(b) = 2 int_{x_min}^{1} eta dx/sqrt(b^-2 - f) - pi, with x = x_min + (1 - x_min) t^2."""
    b = mp.mpf(b)
    xmin = turning_point(c, b)
    if xmin is None:
        return None
    xt = lambda t: xmin + (1 - xmin)*t**2
    integrand_t = lambda t: 2*(1 - xmin)*t*c.eta/mp.sqrt(1/b**2 - c.f(xt(t)))
    ts = [mp.mpf(k)/n for k in range(n+1)]
    tot = mp.mpf(0)
    for k in range(1, n+1):
        tot += mp.quad(integrand_t, [ts[k-1], ts[k]])
    return 2*abs(tot) - mp.pi


def deflection_schwarzschild(b, n=40):
    """Same for Schwarzschild (M = 1): Delta phi = 2 int_{r_min}^inf dr/(r^2 sqrt(b^-2 - (1-2/r)/r^2)) - pi,
    with r = r_min + t^2 / (1 - t)^2 ... here simply r = r_min + s^2 on [0, S] plus the analytic tail."""
    b = mp.mpf(b)
    if b <= 3*mp.sqrt(3):
        return None
    g = lambda r: 1/b**2 - (1-2/r)/r**2
    lo, hi = mp.mpf(3), mp.mpf(10)**6
    for _ in range(300):
        m = (lo+hi)/2
        if g(m) <= 0:
            lo = m
        else:
            hi = m
    rmin = (lo+hi)/2
    # u = 1/r formulation is smoother: Delta phi = 2 int_0^{u_min} du / sqrt(b^-2 - u^2 (1-2u)) - pi
    umin = 1/rmin
    ut = lambda t: umin*(1 - t**2)             # t from 1 (u=0) to 0 (u=umin)
    integrand_t = lambda t: 2*umin*t/mp.sqrt(1/b**2 - ut(t)**2*(1-2*ut(t)))
    ts = [mp.mpf(k)/n for k in range(n+1)]
    tot = mp.mpf(0)
    for k in range(1, n+1):
        tot += mp.quad(integrand_t, [ts[k-1], ts[k]])
    return 2*abs(tot) - mp.pi


def strong_deflection_fit(c: Config, eps_list=(1e-5, 3e-5, 1e-4, 3e-4, 1e-3)):
    """Fit Delta phi = -abar ln(b/b_0 - 1) + bbar on b/b_0 - 1 in eps_list; returns (abar, bbar)."""
    x0, r0, b0 = photon_sphere(c)
    xs, ys = [], []
    for e in eps_list:
        e = mp.mpf(e)
        xs.append(mp.log(e)); ys.append(deflection(c, b0*(1+e)))
    n = len(xs)
    mx, my = sum(xs)/n, sum(ys)/n
    sxx = sum((u-mx)**2 for u in xs); sxy = sum((u-mx)*(v-my) for u, v in zip(xs, ys))
    slope = sxy/sxx
    return -slope, my - slope*mx


# ----------------------------------------------------------------------------
# timelike geodesics
# ----------------------------------------------------------------------------
def U_eff(c: Config, x, J):
    """U_eff(x) = Omega f (1 + J^2/Omega) - 1 (eq. pothairy1)."""
    J = mp.mpf(J)
    return c.N(x)*(1 + J**2/c.Omega(x)) - 1


def U_eff_schwarzschild(r, J):
    r, J = mp.mpf(r), mp.mpf(J)
    return (1-2/r)*(1+J**2/r**2) - 1


def U_extrema(c: Config, J, n=4000):
    """Local maximum and minimum of U_eff(x) for given J: returns ((U_max, r_max), (U_min, r_min)) or None entries.
    Scans a log grid between the horizon and infinity and polishes each extremum with findroot on dU/dx."""
    J = mp.mpf(J)
    U = lambda s: U_eff(c, s, J)
    if c.branch == 'neg':
        xs = [c.xh + (1 - c.xh)*mp.mpf(10)**(-10 + 10*mp.mpf(k)/n) for k in range(n)]
    else:
        xs = [1 + (c.xh - 1)*mp.mpf(10)**(-10 + 10*mp.mpf(k)/n) for k in range(n)]
    vals = [U(s) for s in xs]
    out = {'max': None, 'min': None}
    for k in range(1, n-1):
        if vals[k] > vals[k-1] and vals[k] > vals[k+1]:
            xe = mp.findroot(lambda s: mp.diff(U, s), xs[k])
            out['max'] = (U(xe), c.r(xe), xe)
        if vals[k] < vals[k-1] and vals[k] < vals[k+1]:
            xe = mp.findroot(lambda s: mp.diff(U, s), xs[k])
            out['min'] = (U(xe), c.r(xe), xe)
    return out


def timelike_orbit(c: Config, J, E2m1, r_start=40, n=600, x_end=None):
    """Infalling timelike orbit with angular momentum J and E^2 - 1 = E2m1 > U_max, from r = r_start.
    phi(x) = int eta J dx / sqrt(E^2 - 1 - U_eff(x)); continues through the horizon down to x_end."""
    J, E2m1 = mp.mpf(J), mp.mpf(E2m1)
    xs0 = c.x(r_start)
    if x_end is None:
        x_end = c.xh/50 if c.branch == 'neg' else c.xh*50
    integrand = lambda y: c.eta*J/mp.sqrt(E2m1 - U_eff(c, y, J))
    xs = _log_grid(xs0, x_end, n)
    pts, phi = [], mp.mpf(0)
    for k in range(1, n+1):
        phi += abs(mp.quad(integrand, [xs[k-1], xs[k]]))
        pts.append((xs[k], c.r(xs[k]), phi))
    return pts


def schwarzschild_timelike_orbit(J, E2m1, r_start=40, n=600, r_end=None):
    """dphi/dr = J/(r^2 sqrt(E^2 - (1-2/r)(1+J^2/r^2))), inward from r_start (M = 1)."""
    J, E2m1 = mp.mpf(J), mp.mpf(E2m1)
    r_end = mp.mpf(r_end) if r_end is not None else mp.mpf('0.05')
    integrand = lambda r: J/(r**2*mp.sqrt(E2m1 - U_eff_schwarzschild(r, J)))
    rs = _log_grid(mp.mpf(r_start), r_end, n)
    pts, phi = [], mp.mpf(0)
    for k in range(1, n+1):
        phi += abs(mp.quad(integrand, [rs[k-1], rs[k]]))
        pts.append((rs[k], rs[k], phi))
    return pts


def isco(c: Config):
    """Innermost stable circular orbit: U' = 0 and U'' = 0 simultaneously.
    With U = Omega f + J^2 f - 1:  J^2 = -(Omega f)'/f'  and  G(x) = (Omega f)'' f' - (Omega f)' f'' = 0.
    Returns dict with x_c, r_isco, J_c, E_isco, efficiency = 1 - E_isco."""
    Nf = lambda s: c.N(s)
    ff = lambda s: c.f(s)
    G = lambda s: mp.diff(Nf, s, 2)*mp.diff(ff, s) - mp.diff(Nf, s)*mp.diff(ff, s, 2)
    x0, r0, b0 = photon_sphere(c)
    # scan from the photon sphere outwards (ISCO lies outside the photon sphere)
    if c.branch == 'neg':
        grid = [x0 + (1 - x0)*mp.mpf(k)/400 for k in range(1, 400)]
    else:
        grid = [x0*(1 - mp.mpf(k)/400) + mp.mpf(k)/400 for k in range(1, 400)]
    prev = None
    xc = None
    for s in grid:
        v = G(s)
        if prev is not None and v*prev[1] < 0:
            xc = mp.findroot(G, (prev[0], s), solver='bisect')
            break
        prev = (s, v)
    if xc is None:
        return None
    J2 = -mp.diff(Nf, xc)/mp.diff(ff, xc)
    Jc = mp.sqrt(J2)
    E2 = 1 + U_eff(c, xc, Jc)
    return {'x_c': xc, 'r_isco': c.r(xc), 'J_c': Jc, 'E_isco': mp.sqrt(E2), 'efficiency': 1 - mp.sqrt(E2)}


# ----------------------------------------------------------------------------
# Janis-Newman-Winicour (alpha = 0 limit), same ansatz with eta = 1/(2M)
# ----------------------------------------------------------------------------
class JNW:
    """The alpha -> 0 limit of the family: f Omega = x exactly, gamma = 1/nu, M = 1/(2 eta)."""
    def __init__(self, nu):
        self.nu = mp.mpf(nu); self.eta = mp.mpf(1)/2; self.alpha = mp.mpf(0); self.branch = 'neg'
        self.xh = mp.mpf(0); self.rh = mp.mpf(0)

    def Omega(self, x): return Omega(x, self.nu, self.eta)
    def f(self, x): return mp.mpf(x)/self.Omega(x)
    def r(self, x): return r_of_x(x, self.nu, self.eta)
    def x(self, r): return x_of_r(r, self.nu, self.eta, 'neg')
    def N(self, x): return mp.mpf(x)
    def ed_x(self, x): return e_minus_delta(x, self.nu)
