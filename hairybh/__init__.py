"""hairybh: exact hairy black holes of the nu-family (Anabalon-Oliva), their geodesics,
thermodynamics and radial instability.  Companion code of

  W. Ccuiro, D. Choque, G. Valdivia-Mera,
  "Surface redshift of hairy black holes: horizon invariants, radial infall and the
   Janis-Newman-Winicour limit" (revised version of arXiv:2111.04800).

Units G_N = c = 1 and M = 1 throughout.
"""
from .solution import (Config, config, TABLE_I, eta_of, alpha_min, M_cri_over_M, Omega, f, dOmega, df,
                       phi_of_x, V_of_phi, V_on_solution, x_h, r_of_x, x_of_r, e_minus_delta, N_tt, F_rr,
                       misner_sharp, kretschmann)
from . import geodesics, thermo, instability, reference
