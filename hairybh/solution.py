"""
Exact hairy black holes of the nu-family (Anabalon-Oliva / Anabalon-Astefanesei-Mann),
asymptotically flat, in units G_N = c = 1 and M = 1.

Action      I = (1/16 pi) int d^4x sqrt(-g) [R - (1/2)(d phi)^2 - V(phi)]
Metric      ds^2 = Omega(x) [ -f(x) dt^2 + eta^2 dx^2 / f(x) + dOmega_2^2 ]
Omega(x)    = nu^2 x^(nu-1) / (eta^2 (x^nu - 1)^2)
f(x)        = alpha [ 1/(nu^2-4) - (x^2/nu^2)(1 + x^(-nu)/(nu-2) - x^nu/(nu+2)) ] + x/Omega(x)
phi(x)      = l_nu^{-1} ln x,  l_nu^{-1} = sqrt(nu^2-1)
V(phi)      see `V_of_phi` (eq. pot1 of the paper)

Branches:  'neg'  alpha > 0, 0 < x < 1  (phi < 0);  'pos'  alpha < 0, x > 1 (phi > 0).
Mass:      M = +-(alpha + 3 eta^2)/(6 eta^3), so with M = 1 the dimensionless couplings are
           ahat = alpha M^2 = alpha and etahat = eta M = eta.

All functions work with mpmath at `DPS` digits (default 30), which is what the
manuscript used.  Everything is a function of (x, nu, eta, alpha); the horizon,
the areal radius and the surface redshift are derived quantities.
"""
import mpmath as mp

DPS = 30
mp.mp.dps = DPS


# ----------------------------------------------------------------------------
# parameters
# ----------------------------------------------------------------------------
def eta_of(ahat, branch):
    """eta M for given alpha M^2 on the chosen branch (M = 1).

    neg: 6 eta^3 - 3 eta^2 - ahat = 0   (ahat > 0)
    pos: 6 eta^3 + 3 eta^2 + ahat = 0   (ahat < 0, -(nu-1)^2(nu+2)/36 >= ahat is NOT required here:
         existence of the horizon is a separate condition, see `alpha_min`).
    """
    ahat = mp.mpf(ahat)
    if branch == 'neg':
        g = lambda e: 6*e**3 - 3*e**2 - ahat
        return mp.findroot(g, mp.mpf('0.5') + ahat/3)
    else:
        g = lambda e: 6*e**3 + 3*e**2 + ahat
        # the physical root is the largest positive one (eta -> 0 when ahat -> 0^-)
        return mp.findroot(g, mp.mpf('0.2'))


def alpha_min(nu, branch):
    """|alpha M^2| below which there is no horizon (critical mass).
    neg branch needs nu > 2:  ahat > (nu+1)^2 (nu-2)/36
    pos branch:              -ahat > (nu-1)^2 (nu+2)/36
    For the neg branch with 1 < nu < 2 the horizon exists for every ahat > 0 (returns 0)."""
    nu = mp.mpf(nu)
    if branch == 'neg':
        return (nu+1)**2*(nu-2)/36 if nu > 2 else mp.mpf(0)
    return (nu-1)**2*(nu+2)/36


def M_cri_over_M(ahat, nu, branch):
    """Critical mass in units of M:  sqrt(alpha_min/|ahat|) (0 if there is no critical mass)."""
    am = alpha_min(nu, branch)
    return mp.sqrt(am/abs(mp.mpf(ahat))) if am > 0 else mp.mpf(0)


# ----------------------------------------------------------------------------
# metric functions
# ----------------------------------------------------------------------------
def Omega(x, nu, eta):
    x, nu, eta = mp.mpf(x), mp.mpf(nu), mp.mpf(eta)
    return nu**2*x**(nu-1)/(eta**2*(x**nu-1)**2)


def f(x, nu, eta, alpha):
    x, nu, eta, alpha = mp.mpf(x), mp.mpf(nu), mp.mpf(eta), mp.mpf(alpha)
    return alpha*(1/(nu**2-4) - x**2/nu**2*(1 + x**(-nu)/(nu-2) - x**nu/(nu+2))) + x/Omega(x, nu, eta)


def dOmega(x, nu, eta):
    """Omega'(x), closed form."""
    x, nu, eta = mp.mpf(x), mp.mpf(nu), mp.mpf(eta)
    return Omega(x, nu, eta)*((nu-1)/x - 2*nu*x**(nu-1)/(x**nu-1))


def df(x, nu, eta, alpha):
    """f'(x) by high-precision numerical differentiation (closed forms are long)."""
    return mp.diff(lambda s: f(s, nu, eta, alpha), mp.mpf(x))


def phi_of_x(x, nu):
    return mp.sqrt(mp.mpf(nu)**2-1)*mp.log(mp.mpf(x))


def V_of_phi(phi, alpha, nu):
    """Scalar potential (eq. pot1), l_nu^{-1} = sqrt(nu^2-1)."""
    phi, alpha, nu = mp.mpf(phi), mp.mpf(alpha), mp.mpf(nu)
    l = 1/mp.sqrt(nu**2-1)
    return (2*alpha/nu**2)*((nu-1)/(nu+2)*mp.sinh(l*(nu+1)*phi)
                            - (nu+1)/(nu-2)*mp.sinh(l*(nu-1)*phi)
                            + 4*(nu**2-1)/(nu**2-4)*mp.sinh(l*phi))


def V_on_solution(x, nu, eta, alpha):
    """V evaluated on the solution through the field equation V = -(f Omega)''/(eta^2 Omega^2) (eq. e3)."""
    x = mp.mpf(x)
    d2 = mp.diff(lambda s: f(s, nu, eta, alpha)*Omega(s, nu, eta), x, 2)
    return -d2/(mp.mpf(eta)**2*Omega(x, nu, eta)**2)


# ----------------------------------------------------------------------------
# horizon and areal coordinate
# ----------------------------------------------------------------------------
def x_grid(branch, n_dec=50, per_dec=8):
    """Log grid along the branch: neg -> from 1^- down to 10^-n_dec; pos -> from 1^+ up to 10^n_dec."""
    if branch == 'neg':
        return ([1-mp.mpf(10)**(-3+mp.mpf(k)/8) for k in range(0, 24)]
                + [mp.mpf(10)**(-mp.mpf(k)/per_dec) for k in range(1, n_dec*per_dec)])
    return ([1+mp.mpf(10)**(-3+mp.mpf(k)/8) for k in range(0, 24)]
            + [mp.mpf(10)**(mp.mpf(k)/per_dec) for k in range(1, n_dec*per_dec)])


def x_h(nu, eta, alpha, branch, iters=140):
    """Outermost root of f(x) = 0 on the branch (event horizon). None if there is none."""
    g = lambda s: f(s, nu, eta, alpha)
    prev = None
    for s in x_grid(branch):
        v = g(s)
        if prev is not None and v*prev[1] < 0:
            lo, hi = prev[0], s
            glo = prev[1]
            for _ in range(iters):           # bisection: robust for x_h ~ 1e-5 ... 1e-30
                m = (lo+hi)/2
                gm = g(m)
                if gm*glo <= 0:
                    hi = m
                else:
                    lo, glo = m, gm
            return (lo+hi)/2
        prev = (s, v)
    return None


def r_of_x(x, nu, eta):
    """Areal radius r = sqrt(Omega)."""
    return mp.sqrt(Omega(x, nu, eta))


def x_of_r(r, nu, eta, branch, iters=200):
    """Invert r = sqrt(Omega(x)) on the branch (Omega is monotonic there)."""
    r = mp.mpf(r)
    target = 2*mp.log(r)
    if branch == 'neg':                       # Omega increases with x on (0,1)
        lo, hi = mp.mpf(10)**(-40), 1-mp.mpf(10)**(-25)
        for _ in range(iters):
            m = (lo+hi)/2
            if mp.log(Omega(m, nu, eta)) < target:
                lo = m
            else:
                hi = m
    else:                                     # Omega decreases with x on (1, inf)
        lo, hi = 1+mp.mpf(10)**(-25), mp.mpf(10)**40
        for _ in range(iters):
            m = mp.sqrt(lo*hi)
            if mp.log(Omega(m, nu, eta)) > target:
                lo = m
            else:
                hi = m
    return (lo+hi)/2


# ----------------------------------------------------------------------------
# canonical (areal) form  ds^2 = -e^{-2 delta} F dt^2 + dr^2/F + r^2 dOmega^2
# ----------------------------------------------------------------------------
def e_minus_delta(x, nu):
    """Surface-redshift function e^{-delta(r)} = eta Omega |dx/dr| (eq. delta-closed); depends only on (x, nu)."""
    x, nu = mp.mpf(x), mp.mpf(nu)
    return abs(2*nu*x**((nu-1)/2)/((x**nu-1)*((nu-1)/x - 2*nu*x**(nu-1)/(x**nu-1))))


def N_tt(x, nu, eta, alpha):
    """-g_tt = Omega f."""
    return Omega(x, nu, eta)*f(x, nu, eta, alpha)


def F_rr(x, nu, eta, alpha):
    """g^{rr} = F = f (dr/dx)^2/(eta^2 Omega) = f Omega'^2/(4 eta^2 Omega^2)."""
    return f(x, nu, eta, alpha)*dOmega(x, nu, eta)**2/(4*mp.mpf(eta)**2*Omega(x, nu, eta)**2)


def misner_sharp(x, nu, eta, alpha):
    """m(r) = (r/2)(1-F)."""
    r = r_of_x(x, nu, eta)
    return r/2*(1-F_rr(x, nu, eta, alpha))


# ----------------------------------------------------------------------------
# a configuration = everything derived from (ahat, nu, branch)
# ----------------------------------------------------------------------------
class Config:
    """All horizon data of a configuration in units of M.

    Attributes: ahat, nu, branch, eta, alpha (= ahat), xh, rh, ed (= e^{-delta(r_h)}),
    kappa, T (Hawking), S (= pi r_h^2), Delta_phi (= M - 2 T S), phih, Vh (= V(phi_h)).
    """
    def __init__(self, ahat, nu, branch):
        self.ahat = mp.mpf(ahat); self.nu = mp.mpf(nu); self.branch = branch
        self.alpha = self.ahat
        self.eta = eta_of(self.ahat, branch)
        self.xh = x_h(self.nu, self.eta, self.alpha, branch)
        if self.xh is None:
            raise ValueError('no horizon for ahat=%s nu=%s (%s branch)' % (ahat, nu, branch))
        self.rh = r_of_x(self.xh, self.nu, self.eta)
        self.ed = e_minus_delta(self.xh, self.nu)
        self.kappa = abs(df(self.xh, self.nu, self.eta, self.alpha))/(2*self.eta)
        self.T = self.kappa/(2*mp.pi)
        self.S = mp.pi*self.rh**2
        self.Delta_phi = 1 - 2*self.T*self.S
        self.phih = phi_of_x(self.xh, self.nu)
        self.Vh = V_of_phi(self.phih, self.alpha, self.nu)

    # convenience wrappers
    def Omega(self, x): return Omega(x, self.nu, self.eta)
    def f(self, x): return f(x, self.nu, self.eta, self.alpha)
    def r(self, x): return r_of_x(x, self.nu, self.eta)
    def x(self, r): return x_of_r(r, self.nu, self.eta, self.branch)
    def N(self, x): return N_tt(x, self.nu, self.eta, self.alpha)
    def F(self, x): return F_rr(x, self.nu, self.eta, self.alpha)
    def ed_x(self, x): return e_minus_delta(x, self.nu)

    def invariant_redshift(self):
        """e^{-delta(r_h)} from the invariant form 2 kappa r_h / (1 - r_h^2 V_h/2) (eq. invariant-redshift)."""
        return 2*self.kappa*self.rh/(1 - self.rh**2*self.Vh/2)

    def kappa_H(self):
        """Kodama-Hayward surface gravity kappa_H = F'(r_h)/2 = kappa / e^{-delta(r_h)}."""
        return self.kappa/self.ed

    def summary(self):
        return {k: float(getattr(self, k)) for k in
                ['ahat', 'nu', 'eta', 'xh', 'rh', 'ed', 'kappa', 'T', 'S', 'Delta_phi', 'phih', 'Vh']}

    def __repr__(self):
        return ('Config(ahat=%s, nu=%s, %s): eta=%.4f x_h=%.4g r_h=%.4f e^-delta=%.3g 4Mkappa=%.3f'
                % (mp.nstr(self.ahat, 4), mp.nstr(self.nu, 4), self.branch, float(self.eta), float(self.xh),
                   float(self.rh), float(self.ed), float(4*self.kappa)))


# the configurations of Table I of the paper
TABLE_I = {'A': (1.6e-3, 1.52, 'neg'), 'B': (0.985, 2.52, 'neg'), 'P': (-0.064, 1.76, 'pos')}


def config(name):
    return Config(*TABLE_I[name])


# ----------------------------------------------------------------------------
# curvature
# ----------------------------------------------------------------------------
def kretschmann(x, nu, eta, alpha):
    """Kretschmann scalar for ds^2 = -e^{2a} dt^2 + e^{2b} dr^2 + r^2 dOmega^2 with
    e^{2a} = N = Omega f and e^{-2b} = F, evaluated at x through the chain rule in r(x):
    K = 4 (a'' + a'^2 - a'b')^2 e^{-4b} + 8 (a'^2 + b'^2) e^{-4b}/r^2 + 4 (1-e^{-2b})^2/r^4  (primes = d/dr).
    With a = ln N / 2 and b = -ln F / 2 the combination is written in terms of N, F and their
    r-derivatives only, so that it is regular (and real) at the horizon:
    a'' + a'^2 - a' b' = N''/(2N) - N'^2/(4N^2) + N'F'/(4NF),  e^{-4b} = F^2."""
    x = mp.mpf(x)
    N = lambda s: N_tt(s, nu, eta, alpha)
    F = lambda s: F_rr(s, nu, eta, alpha)
    r = lambda s: r_of_x(s, nu, eta)
    rp, rpp = mp.diff(r, x), mp.diff(r, x, 2)
    Np, Npp = mp.diff(N, x), mp.diff(N, x, 2)
    Fp = mp.diff(F, x)
    N0, F0, rr = N(x), F(x), r(x)
    N_r = Np/rp
    N_rr = (Npp*rp - Np*rpp)/rp**3
    F_r = Fp/rp
    term = (N_rr/(2*N0) - N_r**2/(4*N0**2) + N_r*F_r/(4*N0*F0))*F0      # (a''+a'^2-a'b') e^{-2b}
    a_r2 = (N_r/(2*N0))**2*F0**2                                        # a'^2 e^{-4b}
    b_r2 = (F_r/(2*F0))**2*F0**2                                        # b'^2 e^{-4b}
    return 4*term**2 + 8*(a_r2 + b_r2)/rr**2 + 4*(1-F0)**2/rr**4
