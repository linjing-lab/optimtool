"""
Statistical physics / maximum-entropy modeling: infer interaction parameters from observed statistics

Statistical potentials for biological sequences (DCA/Potts), cluster expansions
for materials, and maximum-entropy models of neural / ecological networks all
reduce to the same task: infer energy-function parameters from observed
statistics (the inverse Ising problem).
Here a 4-spin 1D Ising chain lets us write the partition function explicitly,
giving a differentiable negative log-likelihood that second-order, quasi-Newton
and trust-region methods can maximize (adding a prior yields MAP).

  E(s) = -J*sum(s_i*s_{i+1}) - h*sum(s_i)
  f(J,h) = log Z(J,h) - J*m1_obs - h*m2_obs + 0.05*(J^2+h^2)

The variables J, h are naturally unconstrained; the objective is convex but its
conditioning degrades with coupling strength, making it a good test for
curvature-based algorithms.
Solvers: newton.classic / newton_quasi.L_BFGS / trust_region.steihaug_CG
"""
import itertools
import numpy as np
from optimtool.base import sp
import optimtool.unconstrain as ou

# ---------------- 1. Generate observed statistics from the "true system" ----------------
J_T, H_T = 0.6, -0.2
N = 4
states = list(itertools.product([-1, 1], repeat=N))

def stats(s):
    return (sum(s[i] * s[i + 1] for i in range(N - 1)), sum(s))

def energy(s, J, H):
    return -J * stats(s)[0] - H * stats(s)[1]

# Finite-sample approximation: expectations under the true distribution plus
# a small sampling perturbation
w = np.array([np.exp(-energy(s, J_T, H_T)) for s in states])
w /= w.sum()
m1_obs = float(sum(p * stats(s)[0] for p, s in zip(w, states))) + 0.03
m2_obs = float(sum(p * stats(s)[1] for p, s in zip(w, states))) - 0.02

# ---------------- 2. Symbolize the partition function and negative log-likelihood ----------------
J, H = sp.symbols('J H', real=True)
Z = sum(sp.exp(-energy(s, J, H)) for s in states)
f = sp.Matrix([sp.log(Z) - J * m1_obs - H * m2_obs + 0.05 * (J**2 + H**2)])
args = sp.Matrix([J, H])
x0 = [0.0, 0.0]

print("Partition-function terms: {}, observed statistics: m1={:.4f}, m2={:.4f}"
      .format(len(Z.as_ordered_terms()), m1_obs, m2_obs))
for name, solver in [("newton.classic", ou.newton.classic),
                     ("newton_quasi.L_BFGS", ou.newton_quasi.L_BFGS),
                     ("trust_region.steihaug_CG", ou.trust_region.steihaug_CG)]:
    x, it = solver(f, args, x0, draw=False, epsilon=1e-8)
    print("[{}] iters={:3d}  J={:.4f} (true {:.4f})  h={:.4f} (true {:.4f})  f={:.5f}"
          .format(name, it, float(x[0]), J_T, float(x[1]), H_T,
                  float(sp.lambdify(args, f, 'numpy')(*x)[0][0])))
