"""
Optimal control / trajectory design

Direct transcription (collocation) of a finite-horizon control problem. The
control sequence AND the state trajectory are both treated as free variables,
and the dynamics enter the objective as a quadratic penalty on the defect
residuals. This turns an equality-constrained problem into a plain unconstrained
one -- the same penalty trick used throughout `optimtool.constrain`, but here
written symbolically so curvature-based solvers can exploit the sparse local
structure.

Plant (double integrator with smooth nonlinear drag), t = 0..T-1:
  p_{t+1} = p_t + dt*v_t
  v_{t+1} = v_t + dt*(u_t - c*tanh(v_t))
Initial state (p_0, v_0) fixed. Terminal goal: p_T = P_GOAL, v_T = 0 (soft landing).

Objective:
  0.5*w_goal*((p_T-P_GOAL)^2 + v_T^2)
  + 0.5*w_ctrl*sum(u_t^2)
  + 0.5*w_dyn*sum(defect_p^2 + defect_v^2)

Variables: u_0..u_{T-1}, p_1..p_T, v_1..v_T  (3*T variables, here 24)
Solvers: newton.classic (penalty-continuation sweep) vs newton_quasi.L_BFGS
"""
import numpy as np
from optimtool.base import sp
import optimtool.unconstrain as ou

T, DT, DRAG = 8, 0.15, 0.3
P_GOAL = 1.0
W_GOAL, W_CTRL = 10.0, 0.002

# ---------------- 1. Symbolic variables ----------------
u = sp.symbols('u0:8', real=True)      # controls u_0 .. u_{T-1}
p = sp.symbols('p1:9', real=True)      # positions p_1 .. p_T
v = sp.symbols('v1:9', real=True)      # velocities v_1 .. v_T
args = sp.Matrix([*u, *p, *v])
P0, V0 = 0.0, 0.0
p_all = [P0, *p]
v_all = [V0, *v]

# ---------------- 2. Dynamics defects, terminal goal, control effort ----------------
defects = []
for t in range(T):
    defects.append(p_all[t + 1] - p_all[t] - DT * v_all[t])
    defects.append(v_all[t + 1] - v_all[t] - DT * (u[t] - DRAG * sp.tanh(v_all[t])))

f_goal = sp.Rational(1, 2) * W_GOAL * ((p[-1] - P_GOAL)**2 + v[-1]**2)
f_ctrl = sp.Rational(1, 2) * W_CTRL * sum(ut**2 for ut in u)
f_dyn = sp.Rational(1, 2) * sum(d**2 for d in defects)

def objective(w_dyn):
    return sp.Matrix([f_goal + f_ctrl + w_dyn * f_dyn])

x0 = [0.0] * (3 * T)   # all-zero initial guess: flat trajectory, no control

print("Variables: {}, dynamics defects: {}, symbolic objective terms: {}"
      .format(len(args), len(defects),
              len(objective(10000.0)[0].as_ordered_terms())))

# ---------------- 3. Penalty continuation: coarse solve, then tighten ----------------
# Newton handles this sparse, nearly quadratic problem in a handful of steps.
x = list(x0)
for w_dyn in [100.0, 1000.0, 10000.0]:
    x, it = ou.newton.classic(objective(w_dyn), args, list(x),
                              draw=False, epsilon=1e-9)
    sub = dict(zip(args, x))
    dyn_rms = float(np.sqrt(np.mean([float(d.subs(sub))**2 for d in defects])))
    print("[newton.classic continuation] w_dyn={:6.0f} iters={:3d}  dyn_RMS={:.2e}"
          .format(w_dyn, it, dyn_rms))

# ---------------- 4. Solver comparison at a moderate penalty level ----------------
# The large penalty weight makes the Hessian badly conditioned; first-order
# methods need orders of magnitude more iterations to reach the same point.
# (Non-monotone BB gradient descent is even slower here and needs
# preconditioning or continuation -- a good reason to use curvature.)
W_CMP = 1000.0                  # moderate penalty: both solvers reach the same point
for name, solver in [("newton.classic", ou.newton.classic),
                     ("newton_quasi.L_BFGS", ou.newton_quasi.L_BFGS)]:
    # A fresh symbolic objective per solver avoids any expression-cache effects.
    with np.errstate(all="ignore"):
        y, ity = solver(objective(W_CMP), args, x0, draw=False, epsilon=1e-9)
    yv = np.asarray(y, dtype=float)
    if not (np.all(np.isfinite(yv)) and np.max(np.abs(yv)) < 1e6):
        print("[{}] diverged (line-search overflow)".format(name))
        continue
    sub = dict(zip(args, y))
    dyn_rms = float(np.sqrt(np.mean([float(d.subs(sub))**2 for d in defects])))
    print("[{}] iters={:4d}  p_T={:.4f} (goal {:.2f})  v_T={:.4f}  "
          "dyn_RMS={:.2e}  sum(u^2)={:.3f}"
          .format(name, ity, float(p[-1].subs(sub)), P_GOAL,
                  float(v[-1].subs(sub)), dyn_rms,
                  float(sum(ut**2 for ut in u).subs(sub))))

# ---------------- 5. Inspect the optimized trajectory ----------------
sub = dict(zip(args, x))
print("\nOptimized trajectory (t, p, v, u):")
for t in range(T):
    print("  {:2d}  p={:+.4f}  v={:+.4f}  u={:+.4f}"
          .format(t, float(p_all[t].subs(sub) if t > 0 else P0),
                  float(v_all[t].subs(sub) if t > 0 else V0),
                  float(u[t].subs(sub))))
print("  {:2d}  p={:+.4f}  v={:+.4f}"
      .format(T, float(p[-1].subs(sub)), float(v[-1].subs(sub))))
