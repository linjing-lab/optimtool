"""
Scientific machine learning: physics-informed basis functions and ODE parameter inversion

Model:  du/dt = -k*u + A*sin(w*t),  u(0)=u0   (A, w, u0 known, k to recover)
Variables:  c0..c4 (tanh basis coefficients) + k
Solvers: optimtool.unconstrain.nonlinear_least_square.{gauss_newton, levenberg_marquardt}
"""
import numpy as np
from optimtool.base import sp
import optimtool.unconstrain as ou

# ---------------- 1. Generate "experimental observations" (ground truth + noise) ----------------
K_TRUE, A, W, U0 = 1.3, 2.0, 1.1, 0.5

def rhs(t, u):
    return -K_TRUE * u + A * np.sin(W * t)

def rk4(t_end, n=4000):
    ts = np.linspace(0.0, t_end, n + 1)
    us = np.zeros(n + 1)
    us[0] = U0
    h = ts[1] - ts[0]
    for i in range(n):
        k1 = rhs(ts[i], us[i])
        k2 = rhs(ts[i] + h / 2, us[i] + h * k1 / 2)
        k3 = rhs(ts[i] + h / 2, us[i] + h * k2 / 2)
        k4 = rhs(ts[i] + h, us[i] + h * k3)
        us[i + 1] = us[i] + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    return ts, us

ts, us = rk4(3.2)
t_obs = np.array([0.15, 0.55, 1.05, 1.60, 2.20, 2.90])
y_obs = np.interp(t_obs, ts, us) + np.array([0.004, -0.006, 0.005, -0.003, 0.004, -0.005])

# ---------------- 2. Symbolize solution, physics residuals, objective residual vector ----------------
t = sp.symbols('t', real=True)
c = sp.symbols('c0:5', real=True)
k = sp.symbols('k', real=True)
centers = [0.2, 0.9, 1.6, 2.3, 3.0]
scale = 0.7

u = c[0] + sum(c[j] * sp.tanh((t - centers[j]) / scale) for j in range(5))
dudt = sp.diff(u, t)

residuals = []
for ti, yi in zip(t_obs, y_obs):                      # data residuals
    residuals.append(u.subs(t, float(ti)) - float(yi))
for tc in np.linspace(0.0, 3.2, 16):                  # equation residuals at collocation points (PINN core)
    residuals.append(sp.sqrt(2.0) * (
        dudt.subs(t, float(tc)) + k * u.subs(t, float(tc)) - A * sp.sin(W * float(tc))))
residuals.append(3.0 * (u.subs(t, 0) - U0))           # initial-condition residual
residuals += [0.02 * cj for cj in c[1:]]              # weak regularization for well-posedness

funcr = sp.Matrix(residuals)
args = sp.Matrix([*c, k])
x0 = [0.1] * 5 + [0.6]
print("Residual shape: {} x 1, variables: {}".format(funcr.shape[0], len(args)))

# ---------------- 3. Solve and compare ----------------
for name, solver in [("gauss_newton", ou.nonlinear_least_square.gauss_newton),
                     ("levenberg_marquardt", ou.nonlinear_least_square.levenberg_marquardt)]:
    x, it = solver(funcr, args, x0, draw=False, epsilon=1e-8)
    k_hat = float(x[-1])
    err = np.sqrt(np.mean([
        float((u.subs(t, float(ti)) - float(yi)).subs(dict(zip([*c, k], x)))) ** 2
        for ti, yi in zip(ts[::200], np.interp(ts[::200], ts, us))]))
    print("[{}] iters={:3d}  k_hat={:.4f} (true {:.4f})  RMSE={:.5f}"
          .format(name, it, k_hat, K_TRUE, err))
