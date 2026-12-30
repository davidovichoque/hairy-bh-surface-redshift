"""Generate the notebooks of notebooks/ from source (run from the repository root:
python tools/build_notebooks.py).  The notebooks are then executed with
  jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
"""
import nbformat as nbf
import os

HEAD = """import sys, os, time, json
sys.path.insert(0, os.path.abspath('..'))
import numpy as np, mpmath as mp
import matplotlib.pyplot as plt
from hairybh import *
from hairybh import geodesics as G, thermo as TH, reference as R
from hairybh.plotstyle import COLORS
mp.mp.dps = 30
os.makedirs('../figures', exist_ok=True)
t_start = time.time()"""

FOOT = "print('elapsed %.1f s' % (time.time() - t_start))"

NB = {}

# ---------------------------------------------------------------------------------------------
NB['01_potential_and_redshift_function'] = [
('md', r"""# Figure 1: scalar potential and redshift function $-g_{tt}$

Panel (a): $-V(\phi)/|\alpha|$ as a function of $|\phi|$ for several $\nu$ (eq. pot1 of the paper); the dots mark $|\phi_h|$ for the configurations A, B and P of Table I.
Panels (b), (c): $-g_{tt}=\Omega f$ as a function of the areal radius $r=\sqrt{\Omega}$ along the negative branch ($\nu=1.52$) and the positive branch ($\nu=1.76$), compared with Schwarzschild.

Units: $G_N=c=1$, $M=1$; mpmath at 30 digits."""),
('code', HEAD),
('code', r"""# (a) potential
nus = [1.2, 1.52, 1.76, 1.8, 2.52]
phis = np.linspace(0.2, 12, 60)
Va = {nu: [float(-V_of_phi(-p, 1, nu)) for p in phis] for nu in nus}   # alpha = 1: -V/|alpha| as a function of |phi|
marks = {}
for name in 'ABP':
    c = config(name)
    marks[name] = (float(abs(c.phih)), float(-V_of_phi(-abs(c.phih), 1, c.nu)))
    print(name, c, ' |phi_h| = %.3f  M^2 V(phi_h) = %.3g' % (float(abs(c.phih)), float(c.Vh)))"""),
('code', r"""# (b), (c): -g_tt(r) for scans in ahat at fixed nu
def gtt_profile(ahat, nu, branch, rmax=60, n=200):
    c = Config(ahat, nu, branch)
    rs = np.exp(np.linspace(np.log(float(c.rh)), np.log(rmax), n))
    N = [float(c.N(c.x(r))) if r > float(c.rh)*(1+1e-12) else 0.0 for r in rs]
    return rs, np.maximum(N, 0), float(c.rh)

neg = {ah: gtt_profile(ah, 1.52, 'neg') for ah in [1.6e-3, 1e-2, 1e-1, 1, 10]}
pos = {ah: gtt_profile(ah, 1.76, 'pos') for ah in [-0.064, -0.1, -0.3, -1, -10]}
for ah, (rs, N, rh) in list(neg.items()) + list(pos.items()):
    print('ahat = %8.4g   r_h/M = %.4f' % (ah, rh))"""),
('code', r"""fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
for nu in [1.2, 1.52, 1.8, 2.52]:
    ax[0].semilogy(phis, Va[nu], color=COLORS[nu], label=r'$\nu=%.2f$' % nu)
ax[0].semilogy(phis, Va[1.76], color=COLORS[1.76], ls='--', label=r'$\nu=1.76$')
for k, (p, v) in marks.items():
    ax[0].plot(p, v, 'ko', ms=4); ax[0].annotate(k, (p, v), textcoords='offset points', xytext=(-8, 4), fontsize=8)
ax[0].set(xlabel=r'$|\phi|$', ylabel=r'$-V(\phi)/|\alpha|$', xlim=(0, 12), ylim=(1e-6, 1e9), title='(a) potential'); ax[0].legend()
for a, data, title in [(ax[1], neg, r'(b) negative branch, $\nu=1.52$'), (ax[2], pos, r'(c) positive branch, $\nu=1.76$')]:
    for ah, (rs, N, rh) in data.items():
        a.semilogx(rs, N, label=r'$\hat\alpha=%g$' % ah)
    rr = np.linspace(2, 60, 200); a.semilogx(rr, 1-2/rr, 'k--', label='Schwarzschild')
    a.set(xlabel=r'$r/M$', ylabel=r'$-g_{tt}$', xlim=(0.1, 60), ylim=(0, 1), title=title); a.legend()
plt.tight_layout(); plt.savefig('../figures/fig01_potential_gtt.png'); plt.show()"""),
('code', r"""# validation against the manuscript (pgfplots data, 4 significant figures)
ref = R.load()['figfig1']
for i, nu in enumerate([1.2, 1.52, 1.8, 2.52, 1.76]):
    R.compare('(a) nu=%.2f' % nu, phis, Va[nu], np.array(ref[0]['plots'][i]['pts']), log=True, tol=3e-3)
for i, ah in enumerate([1.6e-3, 1e-2, 1e-1, 1, 10]):
    rs, N, rh = neg[ah]; pts = np.array(ref[1]['plots'][i]['pts']); m = pts[:, 1] > 1e-3
    R.compare('(b) ahat=%g' % ah, rs, N, pts[m], tol=1e-2)
for i, ah in enumerate([-0.064, -0.1, -0.3, -1, -10]):
    rs, N, rh = pos[ah]; pts = np.array(ref[2]['plots'][i]['pts']); m = pts[:, 1] > 1e-3
    R.compare('(c) ahat=%g' % ah, rs, N, pts[m], tol=1e-2)
print('(deviations are dominated by the interpolation between the grid points of the two curves near the horizon)')"""),
('code', FOOT)]

# ---------------------------------------------------------------------------------------------
NB['02_horizon_scan_and_thermodynamics'] = [
('md', r"""# Figures "rh-delta-scan" and "T-Delta-scan": horizon radius, surface redshift, temperature and $\Delta_\phi$ along the family

For each $\nu$ and branch we scan $\hat\alpha=\alpha M^2$ and compute
$r_h/2M$, $e^{-\delta(r_h)}$ (eq. delta-closed), $4M\kappa=T/T_{\rm Schw}$ with $\kappa=|f'(x_h)|/2\eta$, and $\Delta_\phi=M-2TS$ (Smarr relation).
Panel (c) of the first figure is the radial-infall region: the exact boundary $e^{-\delta(r_h)}b_0/r_h=0.1$ and the analytic estimate (eq. region)
$$\hat\alpha_*(\nu)=\frac{4-\nu^2}{4\nu^2}\Big[\frac{0.1(\nu-1)M}{b_{\rm JNW}(\nu)}\Big]^{2-\nu}.$$
The first law $dM=TdS+\Psi_\alpha d\alpha$ and $\Delta_\phi=-2\alpha\Psi_\alpha$ are checked numerically for the three configurations of Table I."""),
('code', HEAD),
('code', r"""branches = [(1.2, 'neg'), (1.52, 'neg'), (1.8, 'neg'), (2.52, 'neg'), (1.52, 'pos'), (1.76, 'pos')]
scans = {}
for nu, br in branches:
    am = alpha_min(nu, br)
    if am > 0:   # branches with a critical mass: 20 points from the critical value to 10^2
        grid = [mp.log10(am*(1 + mp.mpf('2.5e-5'))) + (2 - mp.log10(am))*mp.mpf(k)/19 for k in range(20)]
    else:
        grid = None
    scans[(nu, br)] = TH.scan(nu, br, grid)
    print(nu, br, len(scans[(nu, br)]), 'points')"""),
('code', r"""def lab(nu, br): return r'$\nu=%.2f$' % nu + (r', $\phi>0$' if br == 'pos' else '')
def style(nu, br): return dict(color=COLORS[nu], ls='--' if br == 'pos' else '-')
cA = config('A')
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
for (nu, br), sc in scans.items():
    ah = [float(o['ahat']) for o in sc]
    ax[0].loglog(ah, [float(o['rh'])/2 for o in sc], label=lab(nu, br), **style(nu, br))
    ax[1].loglog(ah, [float(o['ed']) for o in sc], label=lab(nu, br), **style(nu, br))
ax[1].plot(float(cA.ahat), float(cA.ed), 'ko')
ax[0].set(xlabel=r'$\hat\alpha=\alpha M^2$', ylabel=r'$r_h/2M$', title='(a)'); ax[0].legend()
ax[1].set(xlabel=r'$\hat\alpha=\alpha M^2$', ylabel=r'$e^{-\delta(r_h)}$', title='(b)')
plt.tight_layout(); plt.savefig('../figures/fig02a_rh_delta_scan.png'); plt.show()"""),
('code', r"""# (c) radial-infall region: exact boundary e^{-delta(r_h)} b0/r_h = 0.1 and the analytic estimate (eq. region)
def ratio(ahat, nu):
    c = Config(ahat, nu, 'neg'); x0, r0, b0 = G.photon_sphere(c)
    return c.ed*b0/c.rh
def exact_boundary(nu, lo=-6, hi=0):
    g = lambda la: mp.log(ratio(mp.mpf(10)**la, nu)) - mp.log(mp.mpf('0.1'))
    lo, hi = mp.mpf(lo), mp.mpf(hi)
    for _ in range(40):
        m = (lo+hi)/2
        if g(m) < 0: lo = m
        else: hi = m
    return mp.mpf(10)**((lo+hi)/2)
def b_jnw(nu):
    j = G.JNW(nu); x0 = ((2-j.nu)/(2+j.nu))**(1/j.nu); return 1/mp.sqrt(j.f(x0))
def analytic_boundary(nu):
    nu = mp.mpf(nu); return (4-nu**2)/(4*nu**2)*(mp.mpf('0.1')*(nu-1)/b_jnw(nu))**(2-nu)
nus_c = [1.05 + 0.05*k for k in range(18)]
ex = [float(exact_boundary(nu)) for nu in nus_c]
an = [float(analytic_boundary(nu)) for nu in nus_c]
for nu, e, a in zip(nus_c, ex, an): print('nu=%.2f  exact alpha_* = %.4g   eq.(region) = %.4g' % (nu, e, a))"""),
('code', r"""fig, ax = plt.subplots(figsize=(5, 3.8))
ax.semilogy(nus_c, ex, 'r-', label=r'exact: $e^{-\delta(r_h)}b_0/r_h=0.1$')
ax.fill_between(nus_c, 1e-3, ex, color='red', alpha=0.12, label=r'$\psi_h<6^\circ$ for all $b<b_0$')
ax.semilogy(nus_c, an, 'b--', label='eq. (region)')
ax.plot(1.52, 1.6e-3, 'ko'); ax.set(xlabel=r'$\nu$', ylabel=r'$\hat\alpha_*$', ylim=(1e-3, 0.2), title='(c) radial-infall region, negative branch'); ax.legend()
plt.tight_layout(); plt.savefig('../figures/fig02c_infall_region.png'); plt.show()"""),
('code', r"""fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
for (nu, br), sc in scans.items():
    ah = [float(o['ahat']) for o in sc]
    ax[0].loglog(ah, [float(o['4Mkappa']) for o in sc], label=lab(nu, br), **style(nu, br))
    ax[1].loglog(ah, [float(o['Delta_phi']) for o in sc], label=lab(nu, br), **style(nu, br))
ax[0].plot(float(cA.ahat), float(4*cA.kappa), 'ko'); ax[1].plot(float(cA.ahat), float(cA.Delta_phi), 'ko')
ax[0].set(xlabel=r'$\hat\alpha$', ylabel=r'$4M\kappa=T/T_{\rm Schw}$', title='(a)'); ax[0].legend()
ax[1].set(xlabel=r'$\hat\alpha$', ylabel=r'$\Delta_\phi/M$', title='(b)')
plt.tight_layout(); plt.savefig('../figures/fig11_T_Delta_scan.png'); plt.show()"""),
('code', r"""# first law and Smarr relation for the configurations of Table I
for name in 'ABP':
    c = config(name); fl = TH.first_law_check(c)
    print('%s: (dM/deta)_alpha = %.10f   T (dS/deta)_alpha = %.10f   rel. diff = %.1e' % (name, float(fl['dM_deta']), float(fl['T_dS_deta']), float(fl['rel'])))
    print('    Psi_alpha = %.6f   -2 alpha Psi_alpha = %.10f   Delta_phi = M - 2TS = %.10f   integral form = %.10f'
          % (float(fl['Psi_alpha']), float(fl['-2 alpha Psi']), float(c.Delta_phi), float(TH.Delta_phi_integral(c))))"""),
('code', r"""# validation against the manuscript curves
ref = R.load()
order = [(1.2, 'neg'), (1.52, 'neg'), (1.8, 'neg'), (2.52, 'neg'), (1.52, 'pos'), (1.76, 'pos')]
for i, key in enumerate(order):
    sc = scans[key]; ah = [float(o['ahat']) for o in sc]
    k0 = 1 if alpha_min(*key) > 0 else 0      # the first point of a critical-mass curve depends on the offset from the critical value
    R.compare('r_h/2M      ' + lab(*key), ah, [float(o['rh'])/2 for o in sc], np.array(ref['fig:rh-delta-scan'][0]['plots'][i]['pts'])[k0:], log=True, tol=3e-3)
    R.compare('e^-delta    ' + lab(*key), ah, [float(o['ed']) for o in sc], np.array(ref['fig:rh-delta-scan'][1]['plots'][i]['pts'])[k0:], log=True, tol=3e-2)
    R.compare('4M kappa    ' + lab(*key), ah, [float(o['4Mkappa']) for o in sc], np.array(ref['fig:T-Delta-scan'][0]['plots'][i]['pts'])[k0:], log=True, tol=3e-2)
    R.compare('Delta_phi   ' + lab(*key), ah, [float(o['Delta_phi']) for o in sc], np.array(ref['fig:T-Delta-scan'][1]['plots'][i]['pts'])[k0:], log=True, tol=3e-3)
R.compare('alpha_* exact', nus_c, ex, np.array(ref['fig:rh-delta-scan'][2]['plots'][0]['pts']), tol=3e-3)
R.compare('alpha_* analytic', nus_c, an, np.array(ref['fig:rh-delta-scan'][2]['plots'][3]['pts']), tol=3e-3)
print('(the first point of each critical-mass curve is excluded: it depends on the offset from the critical value)')"""),
('code', FOOT)]

# ---------------------------------------------------------------------------------------------
NB['03_kretschmann'] = [
('md', r"""# Figure "kretschmann": curvature outside the horizon

Kretschmann scalar $R_{\mu\nu\rho\sigma}R^{\mu\nu\rho\sigma}$ in the canonical form $ds^2=-e^{2a}dt^2+e^{2b}dr^2+r^2d\Omega^2$, $e^{2a}=\Omega f$, $e^{-2b}=F$,
$$K=4\,(a''+a'^2-a'b')^2e^{-4b}+\frac{8\,(a'^2+b'^2)\,e^{-4b}}{r^2}+\frac{4\,(1-e^{-2b})^2}{r^4},$$
evaluated through the chain rule in $r(x)=\sqrt{\Omega}$ (see `hairybh.solution.kretschmann`). For Schwarzschild $K=48M^2/r^6$."""),
('code', HEAD),
('code', r"""curves = {}
for name in 'AB':
    c = config(name)
    rs = np.exp(np.linspace(np.log(float(c.rh)), np.log(13.0), 120))
    K = []
    for r in rs:
        x = c.x(r) if r > float(c.rh)*(1+1e-10) else c.xh*(1 + mp.mpf('1e-9'))
        K.append(float(kretschmann(x, c.nu, c.eta, c.alpha)))
    curves[name] = (rs, np.array(K))
    print(name, 'r_h = %.4f   M^4 K(r_h) = %.4g   curvature radius K^(-1/4) = %.2e M' % (float(c.rh), K[0], K[0]**-0.25))
# sanity check: Schwarzschild limit of the same routine (nu -> 1 is singular in the parametrisation; use large ahat instead)
c = Config(1e4, 1.52, 'neg'); x = c.x(3.0)
print('ahat=1e4 (almost Schwarzschild): M^4 K(3M) = %.5f   48/3^6 = %.5f' % (float(kretschmann(x, c.nu, c.eta, c.alpha)), 48/3**6))"""),
('code', r"""fig, ax = plt.subplots(figsize=(6, 4))
ax.loglog(*curves['A'], color='tab:red', label=r'$(\hat\alpha,\nu)=(1.6\times10^{-3},1.52)$')
ax.loglog(*curves['B'], color='tab:orange', label=r'$(\hat\alpha,\nu)=(0.985,2.52)$')
rr = np.exp(np.linspace(np.log(2), np.log(30), 50)); ax.loglog(rr, 48/rr**6, 'k--', label=r'Schwarzschild, $48M^2/r^6$')
ax.set(xlabel=r'$r/M$', ylabel=r'$M^4 R_{\mu\nu\rho\sigma}R^{\mu\nu\rho\sigma}$'); ax.legend()
plt.tight_layout(); plt.savefig('../figures/fig03_kretschmann.png'); plt.show()"""),
('code', r"""for i, name in enumerate('AB'):
    R.compare('Kretschmann ' + name, *curves[name], R.curve('fig:kretschmann', 0, i), log=True, tol=2e-2)"""),
('code', FOOT)]

# ---------------------------------------------------------------------------------------------
NB['04_effective_potential_timelike'] = [
('md', r"""# Figures "Potential1" and "Ueff-compare": effective potential of massive particles

$$\bar{\mathcal{E}}^2-1=\eta^2\Omega^2\dot x^2+U_{\rm eff}(x),\qquad U_{\rm eff}=\Omega f\Big(1+\frac{\bar{\mathcal{J}}^2}{\Omega}\Big)-1$$
as a function of the areal radius $r=\sqrt\Omega$, with its extrema (regions I-III), and compared with Schwarzschild $U=(1-2M/r)(1+\bar{\mathcal{J}}^2/r^2)-1$ of the same mass."""),
('code', HEAD),
('code', r"""def U_profile(c, J, rmax, n=400):
    rs = np.exp(np.linspace(np.log(float(c.rh)), np.log(rmax), n))
    U = [float(G.U_eff(c, c.x(r), J)) if r > float(c.rh)*(1+1e-10) else -1.0 for r in rs]
    return rs, np.array(U)
cA, cP = config('A'), config('P')
prof = {('A', 5): U_profile(cA, 5, 100), ('P', 1): U_profile(cP, 1, 30),
        ('A', 3.5): U_profile(cA, 3.5, 42), ('P', 3.5): U_profile(cP, 3.5, 42), ('P', 5): U_profile(cP, 5, 42)}
ext = {}
for (name, J) in [('A', 5), ('P', 1), ('A', 3.5), ('P', 3.5), ('P', 5)]:
    c = cA if name == 'A' else cP
    e = G.U_extrema(c, J); ext[(name, J)] = e
    print('%s, J=%.1f: U_max = %.4f at r = %.3f M ;  U_min = %.4f at r = %.2f M' % (name, J, float(e['max'][0]), float(e['max'][1]), float(e['min'][0]), float(e['min'][1])))"""),
('code', r"""fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
for a, (name, J), xlim, ylim in [(ax[0], ('A', 5), (0.1, 100), (-0.3, 0.6)), (ax[1], ('P', 1), (0.1, 30), (-0.5, 0.8))]:
    rs, U = prof[(name, J)]; c = cA if name == 'A' else cP; e = ext[(name, J)]
    a.semilogx(rs, U, 'r-'); a.axvline(float(c.rh), color='gray', ls='--')
    a.axhline(float(e['max'][0]), color='b', ls='--'); a.axhline(float(e['min'][0]), color='b', ls='--')
    a.text(xlim[1]*0.3, float(e['max'][0])+0.05, 'I', fontsize=9); a.text(xlim[1]*0.3, (float(e['max'][0])+float(e['min'][0]))/2, 'II', fontsize=9); a.text(xlim[1]*0.3, float(e['min'][0])-0.08, 'III', fontsize=9)
    a.set(xlabel=r'$r/M$', ylabel=r'$U_{\rm eff}$', xlim=xlim, ylim=ylim, title=r'%s: $\hat\alpha=%g$, $\nu=%.2f$, $\bar{\mathcal{J}}/M=%g$' % (name, float(c.ahat), float(c.nu), J))
plt.tight_layout(); plt.savefig('../figures/fig05_Ueff_regions.png'); plt.show()"""),
('code', r"""fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
rsch = np.exp(np.linspace(np.log(2), np.log(40), 120))
for a, name, ylim in [(ax[0], 'A', (-1, 1.2)), (ax[1], 'P', (-1, 40))]:
    c = cA if name == 'A' else cP
    for J, col in [(3.5, 'tab:red'), (5, 'tab:blue')]:
        rs, U = prof[(name, J)] if (name, J) in prof else U_profile(c, J, 42)
        a.semilogx(rs, U, color=col, label=r'hairy, $\bar{\mathcal{J}}/M=%g$' % J)
        a.semilogx(rsch, [float(G.U_eff_schwarzschild(r, J)) for r in rsch], color=col, ls='--', label=r'Schwarzschild, $\bar{\mathcal{J}}/M=%g$' % J)
    a.set(xlabel=r'$r/M$', ylabel=r'$U_{\rm eff}$', xlim=(0.1, 42), ylim=ylim, title='%s: $r_h/M=%.3f$' % (name, float(c.rh)))
ax[1].legend(); plt.tight_layout(); plt.savefig('../figures/fig06_Ueff_compare.png'); plt.show()"""),
('code', r"""ref = R.load()
R.compare('Potential1 (a) A J=5', *prof[('A', 5)], np.array(ref['Potential1'][0]['plots'][0]['pts'])[1:], rel=False, tol=3e-3)
R.compare('Potential1 (b) P J=1', *prof[('P', 1)], np.array(ref['Potential1'][1]['plots'][0]['pts'])[1:], rel=False, tol=3e-3)
R.compare('Ueff-compare (a) A J=3.5', *prof[('A', 3.5)], np.array(ref['fig:Ueff-compare'][0]['plots'][0]['pts'])[1:], rel=False, tol=3e-3)
R.compare('Ueff-compare (a) A J=5', *prof[('A', 5)], np.array(ref['fig:Ueff-compare'][0]['plots'][2]['pts'])[1:], rel=False, tol=3e-3)
# the P barrier rises to U ~ 36 within 0.1 M of the horizon, so evaluate the exact U_eff at the manuscript abscissae
R.compare('Potential1 (b) P J=1', *prof[('P', 1)], np.array(ref['Potential1'][1]['plots'][0]['pts'])[1:], fn=lambda r: G.U_eff(cP, cP.x(r), 1), rel=False, tol=3e-3)
R.compare('Ueff-compare (b) P J=3.5', *prof[('P', 3.5)], np.array(ref['fig:Ueff-compare'][1]['plots'][0]['pts'])[1:], fn=lambda r: G.U_eff(cP, cP.x(r), 3.5), rel=False, tol=5e-2)
R.compare('Ueff-compare (b) P J=5', *prof[('P', 5)], np.array(ref['fig:Ueff-compare'][1]['plots'][2]['pts'])[1:], fn=lambda r: G.U_eff(cP, cP.x(r), 5), rel=False, tol=5e-2)
print('(absolute deviations; on the steep side of the P barrier dU/dr ~ 10^3, so the 4-digit rounding of r in the manuscript data gives |dU| ~ 0.04 at U ~ 13)')"""),
('code', FOOT)]

# ---------------------------------------------------------------------------------------------
NB['05_timelike_orbit'] = [
('md', r"""# Figure "tl-J02": infalling timelike geodesic of configuration A

Quadrature of the first integral $\varphi(x)=\int\eta\bar{\mathcal{J}}\,dx/\sqrt{\bar{\mathcal{E}}^2-1-U_{\rm eff}(x)}$ from $r=40M$ with $\bar{\mathcal{J}}=5M$ and $\bar{\mathcal{E}}^2-1=0.39$ (just above $U_{\max}=0.389$), compared with the Schwarzschild orbit of the same $M$, $\bar{\mathcal{E}}$, $\bar{\mathcal{J}}$.
The crossing angle at the horizon is $\tan\psi_h=(\bar{\mathcal{J}}/\bar{\mathcal{E}}\,r_h)\,e^{-\delta(r_h)}$ (eq. angle)."""),
('code', HEAD),
('code', r"""cA = config('A'); J, E2m1 = 5, mp.mpf('0.39')
e = G.U_extrema(cA, J); print('U_max = %.5f at r = %.3f M' % (float(e['max'][0]), float(e['max'][1])))
orb = G.timelike_orbit(cA, J, E2m1, r_start=40, n=500)
sch = G.schwarzschild_timelike_orbit(J, E2m1, r_start=40, n=300, r_end=0.3)
ph_h = [p for (x, r, p) in orb if r <= cA.rh][0]
print('azimuth at the horizon: phi_h = %.4f rad' % float(ph_h))
psi_h = float(mp.atan(J/mp.sqrt(1+E2m1)/cA.rh*cA.ed)*180/mp.pi)
r2 = [p for (x, r, p) in sch if r <= 2][0]
psi_s = float(mp.atan(mp.mpf(J)/mp.sqrt(1+E2m1)/2)*180/mp.pi)
print('psi_h (hairy, eq. angle) = %.4f deg ;  Schwarzschild psi(2M) = %.2f deg' % (psi_h, psi_s))"""),
('code', r"""xyA = np.array(G.xy(orb)); xyS = np.array(G.xy(sch))
th = np.linspace(0, 2*np.pi, 200)
fig, ax = plt.subplots(1, 2, figsize=(10, 4.6))
ax[0].plot(2*np.cos(th), 2*np.sin(th), 'k-', label='$2M$'); ax[0].plot(float(cA.rh)*np.cos(th), float(cA.rh)*np.sin(th), 'r-', label='$r_h=0.231M$')
ax[0].plot(xyA[:, 0], xyA[:, 1], 'b-', label='hairy (A)'); ax[0].plot(xyS[:, 0], xyS[:, 1], 'b--', label='Schwarzschild')
ax[0].set(xlim=(-7, 7), ylim=(-7, 7), aspect='equal', xlabel='$x/M$', ylabel='$y/M$', title=r'(a) $\bar{\mathcal{J}}=5M$, $\bar{\mathcal{E}}^2-1=0.39$'); ax[0].legend(loc='upper left')
# (b) horizon detail: the orbit follows the radial line through its entry point
m = xyA[:, 0]**2 + xyA[:, 1]**2 < 0.8**2
ax[1].plot(float(cA.rh)*np.cos(th), float(cA.rh)*np.sin(th), 'r-', label='$r_h=0.231M$')
ax[1].plot(xyA[m, 0], xyA[m, 1], 'b-', label='hairy (A)')
xe, ye = float(cA.rh*mp.cos(ph_h)), float(cA.rh*mp.sin(ph_h)); ax[1].plot([0, 2.3*xe], [0, 2.3*ye], color='gray', ls='--', label='radial line through the entry point')
ax[1].set(xlim=(-0.6, 0.6), ylim=(-0.9, 0.3), aspect='equal', xlabel='$x/M$', ylabel='$y/M$', title='(b) horizon detail'); ax[1].legend(loc='upper left')
plt.tight_layout(); plt.savefig('../figures/fig07_timelike_orbit.png'); plt.show()"""),
('code', r"""# validation: azimuth phi(r) along the manuscript orbit (its points are (x, y); compare phi at the same r)
ref = R.curve('fig:tl-J02', 0, 2); rr = np.hypot(ref[:, 0], ref[:, 1]); pr = np.unwrap(np.arctan2(ref[:, 1], ref[:, 0]))
ro = np.array([float(r) for (_, r, _) in orb]); po = np.array([float(p) for (_, _, p) in orb])
m = rr > float(cA.rh)*1.001
pi_ = np.interp(-rr[m], -ro, po)
print('max |phi - phi_manuscript| along the orbit (r > r_h): %.2e rad' % np.max(np.abs(pi_ - pr[m])))"""),
('code', FOOT)]

# ---------------------------------------------------------------------------------------------
NB['06_null_orbits'] = [
('md', r"""# Figures "null-orbits" and "orbit-zoom": exact null geodesics

Quadrature of eq. geonull3, $\varphi(x)=\int\eta\,dx/\sqrt{b^{-2}-f(x)}$, from $r=400M$: captured rays ($b<b_0$) cross the horizon radially in the areal plane for configuration A, scattered rays ($b>b_0$) turn at $f(x_{\min})=b^{-2}$. Panels (c), (d): configuration P of the positive branch, which crosses the horizon like Schwarzschild."""),
('code', HEAD),
('code', r"""cA, cP = config('A'), config('P')
for c, name in [(cA, 'A'), (cP, 'P')]:
    x0, r0, b0 = G.photon_sphere(c); print('%s: b_0 = %.4f M, r_h = %.4f M, psi_h(b=b_0/2) = %.4f deg' % (name, float(b0), float(c.rh), G.crossing_angle_horizon(c, b0/2)))
rays = {}
rays['A2.5'] = G.null_orbit(cA, 2.5, n=300); rays['S2.5'] = G.schwarzschild_null_orbit(2.5, n=200, r_end=0.3)
rays['A7.5'] = G.null_orbit(cA, 7.5, n=250)
rays['P0.75'] = G.null_orbit(cP, 0.75, n=300); rays['P1.0'] = G.null_orbit(cP, 1.0, n=250)
print('elapsed %.1f s' % (time.time() - t_start))"""),
('code', r"""th = np.linspace(0, 2*np.pi, 200)
fig, ax = plt.subplots(2, 2, figsize=(10, 10))
panels = [(ax[0, 0], ['A2.5', 'S2.5'], cA, r'(a) negative branch, $b=2.5M<b_0$', 7), (ax[0, 1], ['A7.5'], cA, r'(b) negative branch, $b=7.5M>b_0$', 14),
          (ax[1, 0], ['P0.75'], cP, r'(c) positive branch, $b=0.75M<b_0$', 13), (ax[1, 1], ['P1.0'], cP, r'(d) positive branch, $b=1.0M>b_0$', 14)]
for a, keys, c, title, L in panels:
    a.plot(2*np.cos(th), 2*np.sin(th), 'k-', label='$2M$'); a.plot(float(c.rh)*np.cos(th), float(c.rh)*np.sin(th), 'r-', label='$r_h=%.3fM$' % float(c.rh))
    for k in keys:
        p = np.array(G.xy(rays[k])); a.plot(p[:, 0], p[:, 1], 'b--' if k.startswith('S') else 'b-', label=('Schwarzschild' if k.startswith('S') else 'ray') + ', $b=%sM$' % k[1:])
    a.set(xlim=(-L, L), ylim=(-L, L), aspect='equal', xlabel='$x/M$', ylabel='$y/M$', title=title); a.legend(loc='upper left')
plt.tight_layout(); plt.savefig('../figures/fig08_null_orbits.png'); plt.show()"""),
('code', r"""# orbit-zoom: horizon detail of the b = 2.5 M ray of configuration A
p = np.array(G.xy(rays['A2.5'])); ph_h = [ph for (x, r, ph) in rays['A2.5'] if r <= cA.rh][0]
fig, ax = plt.subplots(figsize=(4.5, 4.5))
ax.plot(float(cA.rh)*np.cos(th), float(cA.rh)*np.sin(th), 'r-', label='$r_h=0.231M$')
m = p[:, 0]**2 + p[:, 1]**2 < 0.75**2; ax.plot(p[m, 0], p[m, 1], 'b-', label='hairy ray, $b=2.5M$')
xe, ye = float(cA.rh*mp.cos(ph_h)), float(cA.rh*mp.sin(ph_h)); ax.plot([0, 2.3*xe], [0, 2.3*ye], color='gray', ls='--', label='radial line through the entry point')
ax.set(xlim=(-0.3, 0.6), ylim=(-0.1, 0.8), aspect='equal', xlabel='$x/M$', ylabel='$y/M$'); ax.legend(loc='upper left')
plt.tight_layout(); plt.savefig('../figures/fig04_orbit_zoom.png'); plt.show()
print('entry azimuth phi_h = %.5f rad; psi_h = %.4f deg (eq. angle)' % (float(ph_h), G.crossing_angle_horizon(cA, 2.5)))"""),
('code', r"""# validation: azimuth as a function of r against the manuscript rays (inward half only for scattered rays)
def check(key, fig, axis, plot, c):
    ref = R.curve(fig, axis, plot); rr = np.hypot(ref[:, 0], ref[:, 1]); pr = np.unwrap(np.arctan2(ref[:, 1], ref[:, 0]))
    ro = np.array([float(r) for (_, r, _) in rays[key]]); po = np.array([float(p) for (_, _, p) in rays[key]])
    imin = int(np.argmin(ro)); ro, po = ro[:imin+1], po[:imin+1]
    n = int(np.argmin(rr)) + 1; rr, pr = rr[:n], pr[:n]
    m = rr >= ro.min()
    print('%-6s max |phi - phi_manuscript| = %.2e rad over %d points' % (key, np.max(np.abs(np.interp(-rr[m], -ro, po) - pr[m])), m.sum()))
check('A2.5', 'fig:null-orbits', 0, 2, cA); check('S2.5', 'fig:null-orbits', 0, 3, None)
check('A7.5', 'fig:null-orbits', 1, 2, cA); check('P0.75', 'fig:null-orbits', 2, 2, cP); check('P1.0', 'fig:null-orbits', 3, 2, cP)"""),
('code', FOOT)]

# ---------------------------------------------------------------------------------------------
NB['07_jnw_limit'] = [
('md', r"""# Figure "jnw-orbit": the $\alpha\to0$ limit is the Janis-Newman-Winicour naked singularity

For $\alpha=0$ the ansatz gives $f\Omega=x$ exactly and the metric is JNW with $\gamma=1/\nu$, $M=1/2\eta$ (eq. jnw). The null ray with $b=2.5M$ in JNW ($\gamma=1/1.52$) and in configuration A are integrated from $r=400M$ along the same initial direction.
Panel (b): angle $\psi(r)$ between the ray and the radial direction, $\tan\psi=r\,|d\varphi/dr|$, outside and inside the horizon of A."""),
('code', HEAD),
('code', r"""cA = config('A'); jnw = G.JNW(1.52); b = 2.5
rayA = G.null_orbit(cA, b, n=300, x_end=cA.xh/50)
rayJ = G.null_orbit(jnw, b, n=300, x_end=mp.mpf('1e-12'))
def phi_at(pts, r):
    rs = [float(p[1]) for p in pts]; ph = [float(p[2]) for p in pts]
    return np.interp(-r, -np.array(rs), np.array(ph))
for r in [3, 1, 0.5, 0.3, float(cA.rh)]:
    print('r = %.4f M: phi_JNW = %.6f   phi_A = %.6f   diff = %.1e rad' % (r, phi_at(rayJ, r), phi_at(rayA, r), phi_at(rayJ, r)-phi_at(rayA, r)))
print('elapsed %.1f s' % (time.time() - t_start))"""),
('code', r"""def psi_deg(c, pts):
    return np.array([(float(r), float(G.psi_along_null(c, b, x)*180/mp.pi)) for (x, r, p) in pts])
psJ = psi_deg(jnw, rayJ); psA = psi_deg(cA, rayA)
out = psA[psA[:, 0] > float(cA.rh)]; inn = psA[psA[:, 0] < float(cA.rh)]
th = np.linspace(0, 2*np.pi, 150)
fig, ax = plt.subplots(1, 2, figsize=(10, 4.4))
pJ = np.array(G.xy(rayJ)); pA = np.array(G.xy(rayA))
ax[0].plot(float(cA.rh)*np.cos(th), float(cA.rh)*np.sin(th), 'r-', label='$r_h=0.231M$ (hairy horizon)')
ax[0].plot(pJ[:, 0], pJ[:, 1], color='gray', lw=3, label=r'JNW, $\gamma=1/1.52$'); ax[0].plot(pA[:, 0], pA[:, 1], 'b-', label='hairy, A')
ax[0].set(xlim=(-0.5, 2.5), ylim=(-0.2, 2.5), aspect='equal', xlabel='$x/M$', ylabel='$y/M$', title='(a) orbits, $b=2.5M$'); ax[0].legend(loc='upper right')
ax[1].loglog(psJ[:, 0], psJ[:, 1], color='gray', lw=3, label='JNW'); ax[1].loglog(out[:, 0], out[:, 1], 'b-', label='hairy, outside $r_h$'); ax[1].loglog(inn[:, 0], inn[:, 1], 'b--', label='hairy, inside $r_h$')
ax[1].axvline(float(cA.rh), color='r'); ax[1].set(xlim=(0.03, 3), ylim=(1e-5, 100), xlabel='$r/M$', ylabel=r'$\psi(r)$ [deg]', title='(b) angle with the radial direction'); ax[1].legend(loc='lower right')
plt.tight_layout(); plt.savefig('../figures/fig09_jnw_orbit.png'); plt.show()"""),
('code', r"""# validation
ref = R.curve('fig:jnw-orbit', 1, 0); R.compare('psi(r) JNW', psJ[:, 0], psJ[:, 1], ref, log=True, tol=1e-2)
ref = R.curve('fig:jnw-orbit', 1, 1); R.compare('psi(r) hairy outside', out[:, 0], out[:, 1], ref, log=True, tol=1e-2)
ref = R.curve('fig:jnw-orbit', 1, 2); R.compare('psi(r) hairy inside', inn[:, 0], inn[:, 1], ref, log=True, tol=1e-2)
# psi ~ x inside: check the power law psi ∝ r^{2/(nu-1)} (eq. angle-jnw)
k = np.polyfit(np.log(inn[-20:, 0]), np.log(inn[-20:, 1]), 1)[0]; print('inner slope d ln psi / d ln r = %.3f   (2/(nu-1) = %.3f)' % (k, 2/0.52))"""),
('code', FOOT)]

# ---------------------------------------------------------------------------------------------
NB['08_observational_map'] = [
('md', r"""# Figure "obs-map": shadow radius, ISCO and radiative efficiency along the family

$b_0$ from the photon sphere (eq. ec11), the ISCO from $U'_{\rm eff}=U''_{\rm eff}=0$, and the binding energy $1-\bar{\mathcal{E}}_{\rm ISCO}$, along the same scans as the horizon figure, with the EHT 68% band for M87$^*$, $4.31\le b_0/M\le6.08$. Dotted lines: Schwarzschild $6M$ and $5.72\%$."""),
('code', HEAD),
('code', r"""branches = [(1.2, 'neg'), (1.52, 'neg'), (1.8, 'neg'), (2.52, 'neg'), (1.52, 'pos'), (1.76, 'pos')]
obs = {}
for nu, br in branches:
    am = alpha_min(nu, br)
    grid = [mp.log10(am*(1 + mp.mpf('2.5e-5'))) + (2 - mp.log10(am))*mp.mpf(k)/15 for k in range(16)] if am > 0 else [-4 + mp.mpf(k)/2 for k in range(13)]
    rows = []
    for o in TH.scan(nu, br, grid):
        c = o['config']; x0, r0, b0 = G.photon_sphere(c); i = G.isco(c)
        rows.append((float(o['ahat']), float(b0), float(i['r_isco']) if i else np.nan, float(i['efficiency']) if i else np.nan))
    obs[(nu, br)] = np.array(rows); print(nu, br, len(rows), 'points')
print('elapsed %.1f s' % (time.time() - t_start))"""),
('code', r"""def lab(nu, br): return r'$\nu=%.2f$' % nu + (r', $\phi>0$' if br == 'pos' else '')
def style(nu, br): return dict(color=COLORS[nu], ls='--' if br == 'pos' else '-')
fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
ax[0].axhspan(4.31, 6.08, color='gray', alpha=0.25, label='EHT 68%')
for key, a in obs.items():
    ax[0].semilogx(a[:, 0], a[:, 1], label=lab(*key), **style(*key)); ax[1].semilogx(a[:, 0], a[:, 2], **style(*key)); ax[2].semilogx(a[:, 0], a[:, 3], **style(*key))
ax[1].axhline(6, color='k', ls=':'); ax[2].axhline(1-np.sqrt(8/9), color='k', ls=':')
ax[0].set(xlabel=r'$\hat\alpha$', ylabel='$b_0/M$', ylim=(0, 7), title='(a) shadow radius'); ax[0].legend(fontsize=7)
ax[1].set(xlabel=r'$\hat\alpha$', ylabel=r'$r_{\rm ISCO}/M$', ylim=(0, 7), title='(b) ISCO radius')
ax[2].set(xlabel=r'$\hat\alpha$', ylabel=r'$1-\bar{\mathcal{E}}_{\rm ISCO}$', ylim=(0.04, 1.2), yscale='log', title='(c) radiative efficiency')
plt.tight_layout(); plt.savefig('../figures/fig10_obs_map.png'); plt.show()"""),
('code', r"""# JNW limits of the negative branch (alpha -> 0) and validation
for nu in [1.2, 1.52, 1.8]:
    j = G.JNW(nu); x0 = ((2-j.nu)/(2+j.nu))**(1/j.nu); print('nu=%.2f: b_JNW = %.4f M' % (nu, float(1/mp.sqrt(j.f(x0)))))
ref = R.load()['fig:obs-map']
for i, key in enumerate(branches):
    a = obs[key]
    R.compare('b_0       ' + lab(*key), a[:, 0], a[:, 1], np.array(ref[0]['plots'][3+i]['pts'])[1:], log=True, tol=3e-3)
    R.compare('r_ISCO    ' + lab(*key), a[:, 0], a[:, 2], np.array(ref[1]['plots'][i]['pts'])[1:], log=True, tol=3e-3)
    R.compare('efficiency' + lab(*key), a[:, 0], a[:, 3], np.array(ref[2]['plots'][i]['pts'])[1:], log=True, tol=3e-3)"""),
('code', FOOT)]

# ---------------------------------------------------------------------------------------------
NB['09_tables'] = [
('md', r"""# Tables I and II: reference configurations and deflection angles

Table I collects, for Schwarzschild and the configurations A, B, P, the horizon data ($x_h$, $r_h$, $e^{-\delta(r_h)}$, $4M\kappa$), the photon sphere and shadow, the crossing angles $\psi_h$ for $b=b_0/2,\,b_0$, the strong-deflection coefficient $\bar a$, the ISCO block and the extrema of $U_{\rm eff}$.
Table II gives the deflection angle (eq. deflection) for configuration A and for Schwarzschild. We also verify the invariant form of the surface redshift, $e^{-\delta(r_h)}=2\kappa r_h/[1-\tfrac12 r_h^2V(\phi_h)]=\kappa/\kappa_H$, and the strong-deflection fit $\bar a=1$, $\bar b$."""),
('code', HEAD),
('code', r"""rows = {}
for name in 'ABP':
    c = config(name); x0, r0, b0 = G.photon_sphere(c); lam, Omc = G.lyapunov(c); i = G.isco(c)
    d = {'branch': c.branch, 'ahat': c.ahat, 'nu': c.nu, 'eta': c.eta, 'M_cri/M': M_cri_over_M(c.ahat, c.nu, c.branch), 'x_h': c.xh, 'r_h/M': c.rh,
         'e^-delta(r_h)': c.ed, 'invariant form': c.invariant_redshift(), 'kappa/kappa_H': c.kappa/c.kappa_H(), '4M kappa': 4*c.kappa, 'x_0': x0, 'r_0/M': r0, 'b_0/M': b0, 'b_0/r_h': b0/c.rh,
         'psi_h(b0/2) deg': G.crossing_angle_horizon(c, b0/2), 'psi_h(b0) deg': G.crossing_angle_horizon(c, b0), 'abar = Omega_c/lambda_L': Omc/lam,
         'x_c': i['x_c'], 'r_ISCO/M': i['r_isco'], 'J_c/M': i['J_c'], '1-E_ISCO': i['efficiency']}
    if name == 'A':
        e = G.U_extrema(c, 5); d.update({'J (timelike figs)': 5, 'U_max, r_max': (e['max'][0], e['max'][1]), 'U_min, r_min': (e['min'][0], e['min'][1])})
    rows[name] = d
import pandas as pd
def fmt(v):
    if isinstance(v, tuple): return ', '.join(fmt(u) for u in v)
    try: return '%.4g' % float(v)
    except Exception: return str(v)
tab = pd.DataFrame({k: {kk: fmt(vv) for kk, vv in d.items()} for k, d in rows.items()})
tab['Schwarzschild'] = pd.Series({'r_h/M': '2', 'e^-delta(r_h)': '1', '4M kappa': '1', 'r_0/M': '3', 'b_0/M': fmt(3*np.sqrt(3)), 'b_0/r_h': fmt(3*np.sqrt(3)/2), 'r_ISCO/M': '6', 'J_c/M': fmt(np.sqrt(12)), '1-E_ISCO': fmt(1-np.sqrt(8/9)), 'abar = Omega_c/lambda_L': '1',
                                   'psi_h(b0/2) deg': fmt(np.degrees(np.arctan(3*np.sqrt(3)/4))), 'psi_h(b0) deg': fmt(np.degrees(np.arctan(3*np.sqrt(3)/2)))})
tab[['Schwarzschild', 'A', 'B', 'P']].fillna('--')"""),
('code', r"""# Table II: deflection angles (radians) for configuration A and Schwarzschild
cA = config('A'); bs = [5.0, 5.2, 5.5, 6, 8, 10, 20, 100]
t2 = pd.DataFrame({'b/M': bs, 'hairy A': [float(G.deflection(cA, b)) for b in bs],
                   'Schwarzschild': [float(G.deflection_schwarzschild(b)) if b > 3*np.sqrt(3) else np.nan for b in bs], '4M/b': [4/b for b in bs]})
print(t2.to_string(index=False, float_format=lambda v: '%.4g' % v))
# weak-field check: Delta phi = 4M/b + (M^2/b^2)[15 pi/4 - pi (nu-1)/(2 (1+k)^2)] with k = 2 M eta - 1
k = 2*cA.eta - 1; c2 = 15*mp.pi/4 - mp.pi*(cA.nu-1)/(2*(1+k)**2)
for b in [20, 100]:
    print('b = %3d: numerical %.6f   weak-field series %.6f   Schwarzschild series %.6f' % (b, float(G.deflection(cA, b)), float(4/mp.mpf(b) + c2/b**2), float(4/mp.mpf(b) + 15*mp.pi/4/b**2)))"""),
('code', r"""# strong-deflection limit: Delta phi = -abar ln(b/b0 - 1) + bbar, fit on b/b0 - 1 in [1e-5, 1e-3]
for name in 'ABP':
    c = config(name); ab, bb = G.strong_deflection_fit(c); print('%s: abar = %.4f   bbar = %.4f' % (name, float(ab), float(bb)))
j = G.JNW(1.52); x0j = ((2-j.nu)/(2+j.nu))**(1/j.nu); b0j = 1/mp.sqrt(j.f(x0j))
# deflection in exact JNW through the same quadrature (alpha = 0 member of the family)
def defl_jnw(b, n=40):
    g = lambda s: j.f(s) - 1/mp.mpf(b)**2; lo, hi = x0j, 1 - mp.mpf(10)**(-25)
    for _ in range(200):
        m_ = (lo+hi)/2
        if g(m_)*g(lo) <= 0: hi = m_
        else: lo = m_
    xmin = (lo+hi)/2; xt = lambda t: xmin + (1-xmin)*t**2
    I = lambda t: 2*(1-xmin)*t*j.eta/mp.sqrt(1/mp.mpf(b)**2 - j.f(xt(t)))
    return 2*abs(sum(mp.quad(I, [mp.mpf(q)/n, mp.mpf(q+1)/n]) for q in range(n))) - mp.pi
eps = [1e-5, 3e-5, 1e-4, 3e-4, 1e-3]; xs_ = np.log(eps); ys_ = [float(defl_jnw(b0j*(1+e))) for e in eps]
sl, ic = np.polyfit(xs_, ys_, 1); print('JNW gamma=1/1.52: abar = %.4f   bbar = %.4f   (b_JNW = %.4f M)' % (-sl, ic, float(b0j)))
print('Schwarzschild bbar = ln[216(7-4 sqrt3)] - pi = %.4f' % float(mp.log(216*(7-4*mp.sqrt(3))) - mp.pi))"""),
('code', FOOT)]

# ---------------------------------------------------------------------------------------------
NB['10_radial_instability'] = [
('md', r"""# Appendix D and Table III: master equation of radial perturbations and growth rates

$$\frac{d^2u}{d\rho^2}+(E^2-V_{\rm eff})u=0,\qquad d\rho=\frac{\eta\,dx}{f},$$
with $V_{\rm eff}$ of eq. (D3) built symbolically in `hairybh.instability`. The lowest eigenvalue $E^2=-\Gamma^2$ is obtained by diagonalising the second-order finite-difference operator on a uniform $\rho$ grid; controls: Pöschl-Teller potential, three grids for configuration A, two-sided Numerov shooting, and the Anabalón-Deruelle example ($\alpha=1$, $\nu=1.7$, $x_h=10^{-3}$).

Here $E$ denotes the frequency of the mode ($p=e^{iEt}u/R$), not the energy per unit mass of section III."""),
('code', HEAD + "\nfrom hairybh import instability as I\nimport warnings; warnings.filterwarnings('ignore')"),
('code', r"""# the potential of configuration A, and its two asymptotic behaviours
cA = config('A'); nv, ev, av = 1.52, float(cA.eta), 1.6e-3
res = I.spectrum(nv, ev, av, 'neg', Lh=100/ev, Linf=400/ev, N=400001)
print('c_h = V_eff/f near the horizon: %.4g' % I.horizon_coefficient(nv, ev, av, res['xh']))
for e in [1e-2, 1e-3, 1e-4]:
    print('x = 1 - %g: V_eff/(x-1)^3 = %.6f   alpha - eta^2 = %.6f' % (e, I.Veff_np(1-e, nv, ev, av)/(-e)**3, av - ev**2))
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
ax[0].plot(res['rho']*ev, res['Veff'], 'r-'); ax[0].set(xlim=(-40, 60), ylim=(-0.5, 2), xlabel=r'$\eta\rho$', ylabel=r'$V_{\rm eff}/\eta^2$ (A)')
ax[1].plot(res['rho']*ev, res['vec'][:, 0]/np.max(np.abs(res['vec'][:, 0])), 'b-'); ax[1].set(xlim=(-40, 60), xlabel=r'$\eta\rho$', ylabel='unstable mode $u(\\rho)$')
plt.tight_layout(); plt.savefig('../figures/figD_Veff_mode_A.png'); plt.show()"""),
('code', r"""# controls
print('Poschl-Teller V = -2 sech^2: E^2 = %.10f (exact -1)' % I.poschl_teller_check())
for N, Lh, Linf in [(200001, 60, 200), (400001, 100, 400), (800001, 100, 800)]:
    r = I.spectrum(nv, ev, av, 'neg', Lh=Lh/ev, Linf=Linf/ev, N=N)
    print('A, grid (N, eta L_h, eta L_inf) = (%d, %d, %d): E^2 M^2 = %.8f  Gamma M = %.5f  S M = %.4f  LT = %.4f' % (N, Lh, Linf, r['E2'][0], np.sqrt(-r['E2'][0]), r['S'], r['LT']))
print('Numerov matching for A: E^2 = %.7f' % I.numerov_eigenvalue(res['rho'], res['Veff'], -0.09, -0.06))
# Anabalon-Deruelle footnote example: alpha = 1, nu = 1.7, x_h = 1e-3  (their units; m = (alpha + 3 eta^2)/(6 eta^3))
ev2 = I.eta_from_xh(1e-3, 1.7, 1.0); m2 = (1 + 3*ev2**2)/(6*ev2**3)
r2 = I.spectrum(1.7, ev2, 1.0, 'neg', Lh=100/ev2, Linf=400/ev2, N=400001)
print('AD example: eta^2 = %.3f (AD: 17.3)   S = %.4f (AD: 5)   E^2 = %.5f   |E| = %.4f   Gamma m = %.4f   Numerov: E^2 = %.5f'
      % (ev2**2, r2['S'], r2['E2'][0], np.sqrt(-r2['E2'][0]), np.sqrt(-r2['E2'][0])*m2, I.numerov_eigenvalue(r2['rho'], r2['Veff'], -4.6, -4.2)))
print('elapsed %.1f s' % (time.time() - t_start))"""),
('code', r"""# Table III
cases = [('A', 1.52, 1.6e-3, 'neg'), ('B', 2.52, 0.985, 'neg'), ('P', 1.76, -0.064, 'pos'),
         ('', 1.52, 1e-3, 'neg'), ('', 1.52, 1e-2, 'neg'), ('', 1.52, 0.1, 'neg'), ('', 1.52, 1.0, 'neg'), ('', 1.52, 10.0, 'neg'),
         ('', 1.2, 1e-3, 'neg'), ('', 1.2, 0.1, 'neg'), ('', 1.8, 1e-2, 'neg'), ('', 1.8, 0.1, 'neg')]
import pandas as pd
rows = []
for name, nu, ah, br in cases:
    c = Config(ah, nu, br); e = float(c.eta)
    r = I.spectrum(nu, e, ah, br, Lh=80/e, Linf=500/e, N=400001)
    Gam = np.sqrt(-r['E2'][0])
    rows.append({'': name, 'nu': nu, 'ahat': ah, 'Gamma M': Gam, 'tau/M': 1/Gam, 'S M': r['S'], 'LT bound': r['LT'], 'n_-': r['n_minus'], 'c_h': I.horizon_coefficient(nu, e, ah, r['xh'], br),
                 'other modes E^2': ', '.join('%.3g' % w for w in r['E2'][1:] if w < 0)})
t3 = pd.DataFrame(rows); print(t3.to_string(index=False, float_format=lambda v: '%.4g' % v))
print('elapsed %.1f s' % (time.time() - t_start))"""),
('code', FOOT)]


def build(only=None):
    here = os.path.dirname(os.path.abspath(__file__)); root = os.path.dirname(here)
    for name, cells in NB.items():
        if only and not any(name.startswith(o) for o in only):
            continue
        nb = nbf.v4.new_notebook()
        nb.metadata = {'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'},
                       'language_info': {'name': 'python'}}
        nb.cells = [nbf.v4.new_markdown_cell(src) if kind == 'md' else nbf.v4.new_code_cell(src) for kind, src in cells]
        path = os.path.join(root, 'notebooks', name + '.ipynb')
        nbf.write(nb, path)
        print('wrote', path)


if __name__ == '__main__':
    import sys
    build(sys.argv[1:] or None)      # optional prefixes, e.g. "04" to rebuild only one notebook
