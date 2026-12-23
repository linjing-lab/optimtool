"""
Materials informatics: Birch-Murnaghan equation-of-state calibration

A classic calibration problem in materials surrogate models / high-throughput
computing: recover (E0, V0, B0, B0') from energy-volume data points, where B0 is
the bulk modulus.
Variables: E0, V0, b=B0/100 (scaled to improve conditioning), B0'
Solvers: levenberg_marquardt (residuals) vs newton_quasi.L_BFGS (equivalent scalar objective)
"""
import numpy as np
from optimtool.base import sp
import optimtool.unconstrain as ou

# ---------------- 1. Synthetic E-V data ----------------
E0_T, V0_T, B0_T, BP_T = -10.0, 20.0, 120.0, 4.0
rng = np.random.default_rng(7)
V_ref = np.linspace(16.0, 26.0, 16)

def bm3(V, E0, V0, B0, Bp):
    eta = (V0 / V)**(2.0 / 3.0)
    return E0 + 9.0 * V0 * B0 / 16.0 * (
        (eta - 1)**3 * Bp + (eta - 1)**2 * (6 - 4 * eta))

E_ref = bm3(V_ref, E0_T, V0_T, B0_T, BP_T) + rng.normal(0, 0.004, V_ref.size)

# ---------------- 2. Symbolize the residuals ----------------
E0, V0, b, Bp = sp.symbols('E0 V0 b Bp', real=True)
args = sp.Matrix([E0, V0, b, Bp])          # b = B0 / 100

def eos(Vi):
    eta = (V0 / Vi)**(sp.Rational(2, 3))
    return E0 + 9.0 * V0 * (100 * b) / 16.0 * (
        (eta - 1)**3 * Bp + (eta - 1)**2 * (6 - 4 * eta))

res = sp.Matrix([eos(float(Vi)) - float(Ei) for Vi, Ei in zip(V_ref, E_ref)])
x0 = [-9.0, 18.5, 0.9, 3.0]

x, it = ou.nonlinear_least_square.levenberg_marquardt(
    res, args, x0, draw=False, epsilon=1e-9)
print("[levenberg_marquardt] iters={}  E0={:.4f}  V0={:.4f}  B0={:.2f}  B0'={:.3f}"
      .format(it, float(x[0]), float(x[1]), 100 * float(x[2]), float(x[3])))
print("                       true: E0={:.4f}  V0={:.4f}  B0={:.2f}  B0'={:.3f}"
      .format(E0_T, V0_T, B0_T, BP_T))

# Equivalent scalar objective (1/2 * sum r^2) handed to a quasi-Newton method
# to compare convergence behavior
f = sp.Matrix([sp.Rational(1, 2) * (res.T * res)[0]])
y, ity = ou.newton_quasi.L_BFGS(f, args, x0, draw=False, epsilon=1e-8)
print("[L_BFGS]              iters={}  E0={:.4f}  V0={:.4f}  B0={:.2f}  B0'={:.3f}"
      .format(ity, float(y[0]), float(y[1]), 100 * float(y[2]), float(y[3])))
