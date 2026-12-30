"""
Thermodynamics of the nu-family in units M = 1.

kappa = |f'(x_h)|/(2 eta),  T = kappa/(2 pi),  S = pi r_h^2,
Smarr:   M = 2 T S + Delta_phi,
         Delta_phi = -(1/2) int_{r_h}^inf e^{-delta} r^2 V dr = (1/(2 eta)) [ (Omega f)' ]_{x_h}^{1^-},
First law:  dM = T dS + Psi_alpha d alpha,  Psi_alpha = (dM/d alpha)_S,  Delta_phi = -2 alpha Psi_alpha.

Scans along the family are parametrised by ahat = alpha M^2 at fixed nu and branch; every
dimensionless quantity depends on (ahat, nu) only.
"""
import mpmath as mp
from .solution import Config, Omega, f, x_h, eta_of, alpha_min, r_of_x, df

mp.mp.dps = 30


def Delta_phi_integral(c: Config):
    """Delta_phi from (1/(2 eta)) [ (Omega f)' ]_{x_h}^{1^-}; the x -> 1 limit is taken at 1 - 1e-12."""
    Nf = lambda s: Omega(s, c.nu, c.eta)*f(s, c.nu, c.eta, c.alpha)
    x1 = 1 - mp.mpf(10)**(-12) if c.branch == 'neg' else 1 + mp.mpf(10)**(-12)
    return (mp.diff(Nf, x1) - mp.diff(Nf, c.xh))/(2*c.eta)*(1 if c.branch == 'neg' else -1)


def M_of_eta(eta, alpha, branch):
    """Mass as a function of (eta, alpha): M = +-(alpha + 3 eta^2)/(6 eta^3)."""
    eta, alpha = mp.mpf(eta), mp.mpf(alpha)
    return (alpha + 3*eta**2)/(6*eta**3)*(1 if branch == 'neg' else -1)


def TS_of(eta, alpha, nu, branch):
    """(T, S, M) for the solution with parameters (eta, alpha), not normalised to M = 1."""
    xh = x_h(nu, eta, alpha, branch)
    if xh is None:
        return None
    rh = r_of_x(xh, nu, eta)
    kappa = abs(df(xh, nu, eta, alpha))/(2*mp.mpf(eta))
    return kappa/(2*mp.pi), mp.pi*rh**2, M_of_eta(eta, alpha, branch)


def first_law_check(c: Config, h=mp.mpf('1e-6')):
    """Numerical check of dM = T dS + Psi_alpha d alpha with alpha fixed and eta varied:
    (dM/d eta)_alpha  vs  T (dS/d eta)_alpha.  Returns (lhs, rhs, relative difference).
    Also returns Psi_alpha = (dM/d alpha)_S obtained from (dM/d alpha)_eta - T (dS/d alpha)_eta,
    and the Smarr combination -2 alpha Psi_alpha to compare with Delta_phi."""
    nu, al, br = c.nu, c.alpha, c.branch
    e0 = c.eta
    Mf = lambda e, a: M_of_eta(e, a, br)
    Sf = lambda e, a: TS_of(e, a, nu, br)[1]
    T = c.T
    dM_de = (Mf(e0+h, al) - Mf(e0-h, al))/(2*h)
    dS_de = (Sf(e0+h, al) - Sf(e0-h, al))/(2*h)
    ha = abs(al)*mp.mpf('1e-6') if al != 0 else mp.mpf('1e-8')
    dM_da = (Mf(e0, al+ha) - Mf(e0, al-ha))/(2*ha)
    dS_da = (Sf(e0, al+ha) - Sf(e0, al-ha))/(2*ha)
    Psi = dM_da - T*dS_da                      # (dM/d alpha)_S by the chain rule
    return {'dM_deta': dM_de, 'T_dS_deta': T*dS_de, 'rel': dM_de/(T*dS_de) - 1,
            'Psi_alpha': Psi, '-2 alpha Psi': -2*al*Psi, 'Delta_phi': c.Delta_phi}


def scan(nu, branch, log10_ahat=None, quiet=True):
    """Scan of horizon quantities along the family at fixed nu: returns a list of dicts with
    ahat, eta, xh, rh, ed, 4Mkappa (= T/T_Schw), Delta_phi.  The default grid is 10^{-4..2}
    in steps of 1/4 decade, starting at the critical value when there is one."""
    nu = mp.mpf(nu)
    if log10_ahat is None:
        log10_ahat = [-4 + mp.mpf(k)/4 for k in range(25)]
    am = alpha_min(nu, branch)
    out = []
    for la in log10_ahat:
        ah = mp.mpf(10)**la
        if am > 0 and ah < am*(1 + mp.mpf('1e-6')):
            ah = am*(1 + mp.mpf('1e-6'))
            if any(abs(o['ahat'] - ah) < 1e-20 for o in out):
                continue
        try:
            c = Config(ah if branch == 'neg' else -ah, nu, branch)
        except Exception as ex:          # no horizon / underflow
            if not quiet:
                print('skip', float(ah), ex)
            continue
        out.append({'ahat': ah, 'eta': c.eta, 'xh': c.xh, 'rh': c.rh, 'ed': c.ed,
                    '4Mkappa': 4*c.kappa, 'Delta_phi': c.Delta_phi, 'config': c})
    return out
