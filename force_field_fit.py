"""
Computational chemistry / materials: potential energy surface calibration and molecular geometry optimization

A two-stage example showing the division of labor between two solver families in
`unconstrain`:
  (a) Force-field parameter fitting -- residual structure -> nonlinear_least_square.gauss_newton
      Invert Morse potential parameters D, a, r0 from "DFT / experimental" energy points.
  (b) Geometry optimization -- energy function -> newton.classic / trust_region.steihaug_CG
      Locate the equilibrium bond length (energy minimum) on the fitted surface.

This is also the deterministic optimization kernel inside ML interatomic potential
(MLIP) / active-learning sampling workflows.
"""
import numpy as np
from optimtool.base import sp
import optimtool.unconstrain as ou

# ---------------- 1. Synthetic reference energy points ----------------
D_T, A_T, R_T = 4.0, 1.8, 1.5
rng = np.random.default_rng(0)
r_ref = np.linspace(0.95, 3.1, 18)
E_ref = D_T * (1 - np.exp(-A_T * (r_ref - R_T)))**2 - D_T + rng.normal(0, 0.015, r_ref.size)

# ---------------- 2. (a) Symbolize residuals and fit the parameters ----------------
D, a, r0 = sp.symbols('D a r0', positive=True, real=True)
r = sp.symbols('r', real=True)

def morse(ri):
    return D * (1 - sp.exp(-a * (ri - r0)))**2 - D

funcr = sp.Matrix([morse(float(ri)) - float(Ei) for ri, Ei in zip(r_ref, E_ref)])
args = sp.Matrix([D, a, r0])
x0 = [2.5, 1.2, 1.25]

x, it = ou.nonlinear_least_square.gauss_newton(funcr, args, x0, draw=False, epsilon=1e-8)
D_h, a_h, r0_h = [float(v) for v in x]
print("[gauss_newton] iters={} D={:.4f} a={:.4f} r0={:.4f}".format(it, D_h, a_h, r0_h))
print("                true  D={:.4f} a={:.4f} r0={:.4f}".format(D_T, A_T, R_T))
print("                RMSE={:.5f}".format(
    np.sqrt(np.mean([float((morse(float(ri)) - float(Ei)).subs(dict(zip(args, x))))**2
                     for ri, Ei in zip(r_ref, E_ref)]))))

# ---------------- 3. (b) Geometry optimization on the fitted surface ----------------
V = morse(r).subs(dict(zip(args, x)))   # only one symbolic variable, r, remains
f = sp.Matrix([V])
for name, solver in [("newton.classic", ou.newton.classic),
                     ("trust_region.steihaug_CG", ou.trust_region.steihaug_CG)]:
    xr, itr = solver(f, sp.Matrix([r]), [1.7], draw=False, epsilon=1e-8)
    print("[{}] r_eq={:.5f} (true {:.4f})  iters={}".format(name, float(xr[0]), R_T, itr))
