# hairy-bh-surface-redshift

Companion code and notebooks of

> W. Ccuiro, D. Choque, G. Valdivia-Mera,
> *Surface redshift of hairy black holes: horizon invariants, radial infall and the Janis–Newman–Winicour limit*
> (revised version of [arXiv:2111.04800](https://arxiv.org/abs/2111.04800)).

Every figure and table of the paper is regenerated here from the exact solution, and each
notebook ends with a check against the data embedded in the manuscript's own `pgfplots`
figures (`data/manuscript_figures.json`), so the reproduction can be verified point by point.

## Contents

| Path | What it does |
| --- | --- |
| `hairybh/solution.py` | The ν-family: `Ω(x)`, `f(x)`, `V(φ)`, horizon `x_h`, areal radius, surface-redshift function `e^{-δ}`, Killing and Kodama–Hayward surface gravities, Misner–Sharp mass, Kretschmann scalar. `Config(ahat, nu, branch)` collects the horizon data of one configuration; `config('A'|'B'|'P')` gives those of Table I. |
| `hairybh/geodesics.py` | Photon sphere and shadow, Lyapunov exponent, null and timelike orbits by quadrature of the first integrals, crossing angle at the horizon, deflection angle and strong-deflection fit, ISCO, effective potentials, the JNW (α = 0) limit. |
| `hairybh/thermo.py` | Temperature, entropy, Smarr relation `M = 2TS + Δ_φ`, first law `dM = T dS + Ψ_α dα`, scans along the family. |
| `hairybh/instability.py` | Master equation of radial perturbations with `V_eff` built symbolically (eq. D3), finite-difference spectrum, Numerov check, Pöschl–Teller control. |
| `hairybh/reference.py` | Loads the manuscript curves and reports the deviation of the regenerated ones. |
| `notebooks/01_potential_and_redshift_function.ipynb` | Fig. 1: potential and `−g_tt(r)`. |
| `notebooks/02_horizon_scan_and_thermodynamics.ipynb` | Figs. "rh-delta-scan" (a–c) and "T-Delta-scan"; first-law check. |
| `notebooks/03_kretschmann.ipynb` | Fig. "kretschmann". |
| `notebooks/04_effective_potential_timelike.ipynb` | Figs. "Potential1" and "Ueff-compare". |
| `notebooks/05_timelike_orbit.ipynb` | Fig. "tl-J02". |
| `notebooks/06_null_orbits.ipynb` | Figs. "null-orbits" and "orbit-zoom". |
| `notebooks/07_jnw_limit.ipynb` | Fig. "jnw-orbit". |
| `notebooks/08_observational_map.ipynb` | Fig. "obs-map". |
| `notebooks/09_tables.ipynb` | Tables I and II, invariant form of `e^{-δ(r_h)}`, strong-deflection coefficients. |
| `notebooks/10_radial_instability.ipynb` | Appendix D and Table III. |
| `figures/` | PNG output of the notebooks. |
| `data/manuscript_figures.json` | Curves of the published figures (extracted from the LaTeX source). |
| `tools/build_notebooks.py` | Regenerates the notebooks from source. |

## Conventions

`G_N = c = 1`, `M = 1`. Action `I = (1/16π) ∫ √−g [R − ½(∂φ)² − V(φ)]`, metric
`ds² = Ω(x)[−f dt² + η² dx²/f + dΩ²]`, `Ω = ν² x^{ν−1}/(η²(x^ν−1)²)`, `φ = √(ν²−1) ln x`.
Negative branch: `α > 0`, `0 < x < 1`; positive branch: `α < 0`, `x > 1`.
Dimensionless couplings `ahat = α M²`, `etahat = η M`; with `M = 1` these are `alpha` and `eta` in the code.
The solution is evaluated with `mpmath` at 30 digits (the horizon of the radial-infall configurations sits at
`x_h ~ 10^{-5}` and below); the eigenvalue problem of the instability is solved in double precision.

## Running

```
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb      # or open them in Jupyter
```

Approximate run times on one core: notebooks 01–05, 08, 09 under a minute each; 06 and 07 (null orbits at 30 digits)
a few minutes; 10 (twelve eigenvalue problems on 4·10⁵-point grids) about five minutes.

## Citation

If you use this code, please cite the paper above. Code: MIT license (see `LICENSE`).
