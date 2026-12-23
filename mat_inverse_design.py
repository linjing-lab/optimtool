"""
Materials inverse design with a continuous relaxation of multi-objective scores

Isomorphic to the existing protein-sequence design script (protopt) and to the
binder-design scoring objective: replace a discrete object -- here the alloy
composition -- by a continuous logit vector, push it through a softmax to get a
point on the simplex, then optimize a differentiable surrogate score plus
softplus-like smooth-hinge penalties and an entropy regularizer. Nothing is sampled,
nothing is discrete: the whole design loop is one unconstrained minimization.

  x_i(z) = softmax(z_1..z_K), with z_K = 0 fixed to remove shift invariance

Surrogate property model (a quadratic "cluster expansion" with pair interactions):
  E(x) = sum_i a_i*x_i + sum_{i<j} b_ij*x_i*x_j
Target: E(x) -> E_TARGET.

Objective:
  (E(x) - E_TARGET)^2                       property matching
  + w_cost * hinge(C(x) - C_MAX)             cost / raw-material budget
  + w_rare * hinge(x_rare - X_MAX)           cap on a critical element
  - w_ent * H(x)                            entropy: favours multi-element mixing
  + w_reg * sum(z_i^2)                      logit prior: fixes the softmax temperature
                                           and keeps exp(z) well conditioned

Variables: z_1..z_{K-1} (4 logits for a 5-element alloy)
Solvers: gradient_descent.barzilar_borwein / newton_quasi.L_BFGS /
         newton_quasi.bfgs, with multi-start restarts for local optima
"""
import itertools
import warnings
import numpy as np
from optimtool.base import sp
import optimtool.unconstrain as ou

K = 5
ELEMENTS = ["Fe", "Ni", "Co", "Cr", "Mo"]
rng = np.random.default_rng(42)
A = rng.uniform(-2.0, 2.0, K)                       # linear (site) contributions
B = rng.uniform(-3.0, 3.0, (K, K))                  # pair interactions
B = np.triu(B, 1)
COST = np.array([1.0, 2.4, 3.1, 1.3, 6.0])         # relative raw-material cost
E_TARGET, C_MAX, X_MAX = 0.8, 2.6, 0.30
RARE_IDX = 4                                        # Mo is the critical element
W_COST, W_RARE, W_ENT, TAU, W_REG = 2.0, 2.0, 0.05, 0.05, 0.01

# ---------------- 1. Logits -> softmax on the simplex ----------------
z = sp.symbols('z0:4', real=True)                   # z_K = 0 fixed
logits = sp.Matrix([*z, 0.0])
exps = sp.Matrix([sp.exp(zi) for zi in logits])
Z = sum(exps)
x = sp.Matrix([ei / Z for ei in exps])

def softplus(q):
    # A numerically stable, softplus-like smooth hinge. The literal
    # log(1+exp(q/tau))*tau gets rewritten by sympy into log(c*exp(linear)),
    # whose inner exponential overflows once the logits drift; the sqrt form
    # has the same saturating behaviour and a sigmoid-shaped derivative
    # 0.5*(1 + q/sqrt(q^2+tau^2)) without any overflow.
    return (sp.sqrt(q**2 + TAU**2) + q) / 2

# ---------------- 2. Differentiable surrogate score + penalties ----------------
E = sum(float(A[i]) * x[i] for i in range(K))
E += sum(float(B[i, j]) * x[i] * x[j]
         for i, j in itertools.combinations(range(K), 2))
C = sum(float(COST[i]) * x[i] for i in range(K))
H = -sum(xi * sp.log(xi + 1e-12) for xi in x)      # Shannon entropy

f = sp.Matrix([
    (E - E_TARGET)**2
    + W_COST * softplus(C - C_MAX)
    + W_RARE * softplus(x[RARE_IDX] - X_MAX)
    - W_ENT * H
    + W_REG * sum(zi**2 for zi in z)
])
args = sp.Matrix([*z])

fn = sp.lambdify(args, sp.Matrix([E, C, H]), 'numpy')

def solve_quietly(solver, start, eps=1e-9):
    # Wolfe line search can occasionally push a logit far enough that exp(z)
    # overflows; that only produces warnings, so silence them locally.
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return solver(f, args, start, draw=False, epsilon=eps)

def objective_value(y):
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(sp.lambdify(args, f, 'numpy')(*y)[0][0])
print("Variables (logits): {}, softmax atoms: {}, target E={:.3f}, C_max={:.2f}"
      .format(len(args), K, E_TARGET, C_MAX))

# ---------------- 3. Solver comparison from a common start ----------------
x0 = [0.0, 0.0, 0.0, 0.0]                         # uniform composition
for name, solver in [("gradient_descent.barzilar_borwein",
                      ou.gradient_descent.barzilar_borwein),
                     ("newton_quasi.L_BFGS", ou.newton_quasi.L_BFGS),
                     ("newton_quasi.bfgs", ou.newton_quasi.bfgs)]:
    y, it = solve_quietly(solver, x0)
    props = np.asarray(fn(*y), dtype=float).ravel()
    xv = np.asarray(sp.lambdify(args, x, 'numpy')(*y), dtype=float).ravel()
    print("[{}] iters={:3d}  E={:+.4f}  C={:.3f}  H={:.3f}  Mo={:.3f}"
          .format(name, it, float(props[0]), float(props[1]), float(props[2]),
                  xv[RARE_IDX]))

# ---------------- 4. Multi-start restarts (check for local optima) ----------------
# Full BFGS is the most robust of the family here: all restarts converge.
print("\nMulti-start bfgs (8 restarts):")
best = None
for seed in range(8):
    start = list(np.random.default_rng(seed).uniform(-1.0, 1.0, len(args)))
    y, it = solve_quietly(ou.newton_quasi.bfgs, start)
    val = objective_value(y)
    if np.isfinite(val) and (best is None or val < best[0]):
        best = (val, y, it)
    print("  seed={}  iters={:3d}  f={:.6f}".format(seed, it, val))

val, y, it = best
props = np.asarray(fn(*y), dtype=float).ravel()
xv = np.asarray(sp.lambdify(args, x, 'numpy')(*y), dtype=float).ravel()
print("\nBest design: f={:.6f}, E={:+.4f} (target {:.3f}), C={:.3f} (cap {:.2f})"
      .format(val, float(props[0]), E_TARGET, float(props[1]), C_MAX))
print("Composition: " + ", ".join("{}={:.3f}".format(e, q)
                                 for e, q in zip(ELEMENTS, xv)))
print("Sum(x)={:.6f}, Mo={:.3f} (cap {:.2f}), entropy={:.3f}"
      .format(xv.sum(), xv[RARE_IDX], X_MAX, float(props[2])))
