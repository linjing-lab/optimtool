# -*- coding: utf-8 -*-
"""
mo_solver.py -- Multi-objective optimization with optimtool
============================================================
This module uses optimtool's gradient-based solvers
as the "scalarized subproblem engine" and builds a
full multi-objective framework on top of it:

    OT-εAD (optimtool-backed Epsilon-constraint with Adaptive Decomposition)

    1. Symbolic layer : sympy builds the objective vector F(x); a
                        sigmoid-Box parameterization removes box constraints
    2. Scalarization  : weighted sum / smooth augmented Tchebycheff /
                        epsilon-constraint augmented Lagrangian
    3. Engine layer    : optimtool.unconstrain BB nonmonotone gradient and
                        L-BFGS solvers, guarded by a cross-platform timeout
                        (SIGALRM on POSIX, daemon thread on Windows)
    4. Sweep layer     : epsilon slices on normalized f1 + multi-start +
                        neighborhood warm start
    5. Archive layer   : non-dominated sorting, deduplication, adaptive
                        gap refinement
    6. Assessment      : IGD / hypervolume / front-segment coverage

Why epsilon-constraint instead of weighted sum
---------------------------------------------
Weighted sum can only reach the supporting points of the convex hull of
the objective space; it loses entire regions on non-convex, disconnected,
or highly multimodal fronts (ZDT2/ZDT3/ZDT4). Epsilon-constraint cuts one
objective into slices and minimizes the other on each slice, advancing
uniformly along the f1 axis and covering every connected component of a
disconnected front. Non-dominated sorting then removes solutions that
land in concave / dominated regions.
"""

from __future__ import annotations

import os
import signal
import sys
import threading
import time
import warnings
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import sympy as sp

from optimtool.unconstrain import gradient_descent, newton_quasi

warnings.filterwarnings("ignore")


# --------------------------------------------------------------------------- #
# Cross-platform timeout support
# --------------------------------------------------------------------------- #
# SIGALRM / setitimer are POSIX-only: on Windows `signal.SIGALRM` does not
# exist, so the original engine raised AttributeError before any solver ran.
# Strategy:
#   * POSIX + main thread : keep the hard SIGALRM timeout (interrupts the
#                           running kernel, no leftover work)
#   * Windows / non-main  : soft timeout via a daemon worker thread; on
#                           timeout the result is discarded and the call is
#                           counted as a failure (the daemon thread finishes
#                           on its own and never blocks interpreter exit)
_HAS_SIGALRM = hasattr(signal, "SIGALRM") and hasattr(signal, "setitimer")
_ON_WINDOWS = os.name == "nt"

if _ON_WINDOWS:
    # cp936/GBK consoles (and redirected stdout) cannot encode 'ε', '→',
    # '—' etc.; make printing safe instead of raising UnicodeEncodeError.
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError, OSError):
            pass


# --------------------------------------------------------------------------- #
# 1. Symbolic modeling layer
# --------------------------------------------------------------------------- #
class SymbolicMOP:
    """Turn a box-constrained continuous MOP into a symbolic form optimtool
    can consume directly.

    x_i = sigmoid(y_i) maps x in [0,1]^n to unconstrained y in R^n,
    so optimtool's **unconstrained** solvers remain applicable (its
    constrained module is very expensive with high-dimensional symbolic
    Hessians).
    """

    def __init__(self, n: int = 10, problem: str = "ZDT3"):
        self.n = n
        self.problem = problem
        self.y = sp.symbols(f"y0:{n}")
        self.args = sp.Matrix(self.y)
        X = [1 / (1 + sp.exp(-v)) for v in self.y]
        self.X = X
        f1 = X[0]
        g = 1 + 9 / (n - 1) * sum(X[1:])
        if problem == "ZDT3":
            h = 1 - sp.sqrt(f1 / g) - (f1 / g) * sp.sin(10 * sp.pi * f1)
        elif problem == "ZDT2":
            h = 1 - (f1 / g) ** 2
        elif problem == "ZDT1":
            h = 1 - sp.sqrt(f1 / g)
        elif problem == "ZDT4":
            # multimodality of ZDT4 comes from g; the Pareto front equals
            # ZDT1's but there are many local fronts
            g = 1 + 10 * (n - 1) + sum(
                xi ** 2 - 10 * sp.cos(4 * sp.pi * xi) for xi in X[1:]
            )
            h = 1 - sp.sqrt(f1 / g)
        else:
            raise ValueError(f"unknown problem: {problem}")
        self.F = sp.Matrix([f1, g * h])
        self.f1, self.f2 = self.F[0], self.F[1]
        self._Fnum = sp.lambdify(self.args, self.F, modules="numpy")

    # ---- space transforms ----
    @staticmethod
    def to_x(y: Sequence[float]) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.asarray(y, dtype=float)))

    @staticmethod
    def to_y(x: Sequence[float]) -> np.ndarray:
        x = np.clip(np.asarray(x, dtype=float), 1e-6, 1 - 1e-6)
        return np.log(x / (1 - x))

    def evaluate(self, y: Sequence[float]) -> np.ndarray:
        """Return (f1, f2) in objective space."""
        v = np.asarray(self._Fnum(*[float(t) for t in y])).ravel()
        return np.array([float(v[0]), float(v[1])])

    def evaluate_batch(self, Y: np.ndarray) -> np.ndarray:
        return np.array([self.evaluate(y) for y in np.atleast_2d(Y)])

    # ---- scalarizations (return sympy expressions for optimtool) ----
    def scalarize(self, kind: str, **kw) -> sp.Expr:
        f1, f2 = self.f1, self.f2
        if kind == "ws":  # weighted sum (baseline)
            w = kw["w"]
            return w * f1 + (1 - w) * f2
        if kind == "atch":  # smooth augmented Tchebycheff
            w, z, beta, rho = kw["w"], kw["z"], kw.get("beta", 40.0), kw.get("rho", 0.05)
            a1 = (f1 - z[0]) / max(kw["scale"][0], 1e-9) * w
            a2 = (f2 - z[1]) / max(kw["scale"][1], 1e-9) * (1 - w)
            # log-sum-exp smoothed max, so sympy can build jacobian/hessian
            lse = sp.log(sp.exp(beta * a1) + sp.exp(beta * a2)) / beta
            return lse + rho * (a1 + a2)
        if kind == "ec":  # augmented Lagrangian for epsilon-constraint
            eps, lam, rho = kw["eps"], kw["lam"], kw["rho"]
            s1, s2 = kw.get("scale", (1.0, 1.0))
            c = (f1 - eps) / s1
            return f2 / s2 + lam * c + 0.5 * rho * c ** 2
        raise ValueError(f"unknown scalarization: {kind}")


# --------------------------------------------------------------------------- #
# 2. Engine layer: unified wrapper around optimtool solvers
# --------------------------------------------------------------------------- #
class _Timeout(Exception):
    pass


def _alarm(_sig, _frm):
    raise _Timeout()


class OTEngine:
    """Wrap optimtool single-objective solvers with timeout protection.

    Supported kernels:
      'bb'    -> optimtool.unconstrain.gradient_descent.barzilar_borwein
                 (Barzilai-Borwein nonmonotone gradient descent, only needs
                  a symbolic jacobian, fast)
      'lbfgs' -> optimtool.unconstrain.newton_quasi.L_BFGS
                 (limited-memory BFGS, more accurate, used for polishing)

    `solve` has the same contract on every platform: it returns None and
    increments `failures` on timeout or kernel error. POSIX uses a hard
    SIGALRM timeout; Windows (where SIGALRM does not exist) uses a soft
    daemon-thread timeout.
    """

    def __init__(self, mop: SymbolicMOP, timeout: float = 4.0):
        self.mop = mop
        self.timeout = timeout
        self.calls = 0
        self.iterations = 0
        self.failures = 0
        self.by_kernel = {"bb": 0, "lbfgs": 0}
        self._kernels = {
            "bb": (gradient_descent.barzilar_borwein, dict(epsilon=1e-7, method="Grippo", M=20)),
            "lbfgs": (newton_quasi.L_BFGS, dict(epsilon=1e-7, method="wolfe", m=8)),
        }

    # ---- kernel invocation with platform-specific timeout -------------------
    def _call_kernel(self, fn, expr, x0, kwargs):
        return fn(sp.Matrix([expr]), self.mop.args, x0, draw=False, **kwargs)

    def _solve_with_alarm(self, fn, expr, x0, kwargs):
        """POSIX: hard timeout, raised inside the running kernel."""
        old = signal.signal(signal.SIGALRM, _alarm)
        signal.setitimer(signal.ITIMER_REAL, self.timeout)
        try:
            return self._call_kernel(fn, expr, x0, kwargs)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, old)

    def _solve_with_thread(self, fn, expr, x0, kwargs):
        """Windows / non-main thread: soft timeout on a daemon worker."""
        box: dict = {}

        def target():
            try:
                box["res"] = self._call_kernel(fn, expr, x0, kwargs)
            except BaseException as exc:      # relay to the calling thread
                box["exc"] = exc

        t = threading.Thread(target=target, name="OTEngine-kernel", daemon=True)
        t.start()
        t.join(self.timeout)
        if t.is_alive():
            raise _Timeout()
        if "exc" in box:
            raise box["exc"]
        return box["res"]

    def solve(self, expr: sp.Expr, y0: Sequence[float], kernel: str = "bb") -> np.ndarray | None:
        fn, kwargs = self._kernels[kernel]
        x0 = [float(v) for v in y0]  # optimtool's p2t requires python float/int
        use_alarm = _HAS_SIGALRM and threading.current_thread() is threading.main_thread()
        try:
            if use_alarm:
                res = self._solve_with_alarm(fn, expr, x0, kwargs)
            else:
                res = self._solve_with_thread(fn, expr, x0, kwargs)
        except Exception:
            self.failures += 1
            return None
        self.calls += 1
        self.iterations += int(res[1])
        self.by_kernel[kernel] += 1
        return np.asarray(res[0], dtype=float).ravel()


# --------------------------------------------------------------------------- #
# 3. Archive layer
# --------------------------------------------------------------------------- #
def nondominated(F: np.ndarray, tol: float = 1e-9) -> np.ndarray:
    """Non-dominated sorting + dedup; returns a boolean mask on the input
    array (vectorized 2-objective implementation)."""
    F = np.asarray(F, dtype=float)
    n = len(F)
    if n == 0:
        return np.zeros(0, dtype=bool)
    _, idx = np.unique(np.round(F, 10), axis=0, return_index=True)
    U = F[idx]
    le = (U[None, :, :] <= U[:, None, :] + tol).all(axis=2)
    lt = (U[None, :, :] < U[:, None, :] - tol).any(axis=2)
    dom = (le & lt).any(axis=1)
    keep = np.zeros(n, dtype=bool)
    keep[idx[~dom]] = True
    return keep


def hypervolume_2d(F: np.ndarray, ref: Sequence[float] = (1.1, 1.1)) -> float:
    P = F[(F[:, 0] < ref[0]) & (F[:, 1] < ref[1])]
    if len(P) == 0:
        return 0.0
    P = P[np.lexsort((P[:, 1], P[:, 0]))]
    hv, cur_f2 = 0.0, ref[1]
    for a, b in P:
        if b < cur_f2:
            hv += (ref[0] - a) * (cur_f2 - b)
            cur_f2 = b
    return float(hv)


def igd(F: np.ndarray, ref: np.ndarray, scale: Sequence[float]) -> float:
    if len(F) == 0:
        return float("inf")
    A = np.asarray(F) / np.asarray(scale)
    R = np.asarray(ref) / np.asarray(scale)
    d = np.sqrt(((R[:, None, :] - A[None, :, :]) ** 2).sum(axis=2))
    return float(d.min(axis=1).mean())


def reference_front(problem: str = "ZDT3", m: int = 6000) -> np.ndarray:
    """Analytic Pareto front of ZDT1/2/3 (f2 curve at g=1, filtered by
    non-dominated sorting)."""
    t = np.linspace(0, 1, m)
    if problem == "ZDT3":
        f2 = 1 - np.sqrt(t) - t * np.sin(10 * np.pi * t)
    elif problem == "ZDT2":
        f2 = 1 - t ** 2
    elif problem in ("ZDT1", "ZDT4"):
        f2 = 1 - np.sqrt(t)
    else:
        raise ValueError(problem)
    F = np.column_stack([t, f2])
    return F[nondominated(F)]


def front_segments(ref: np.ndarray, gap: float = 0.012) -> list[tuple[float, float]]:
    """Split the reference front into connected components by gaps in f1."""
    f1 = np.sort(ref[:, 0])
    cuts = np.where(np.diff(f1) > gap)[0]
    idx = np.concatenate([[0], cuts + 1, [len(f1)]])
    return [(float(f1[idx[i]]), float(f1[idx[i + 1] - 1])) for i in range(len(idx) - 1)]


def segment_coverage(F: np.ndarray, segs: list[tuple[float, float]], ref: np.ndarray,
                     tol: float = 0.05, scale=(1.0, 1.0)) -> tuple[int, list[int]]:
    hits = []
    for k, (a, b) in enumerate(segs):
        R = ref[(ref[:, 0] >= a - 1e-9) & (ref[:, 0] <= b + 1e-9)]
        if len(R) == 0 or len(F) == 0:
            hits.append(0)
            continue
        A = np.asarray(F) / np.asarray(scale)
        B = np.asarray(R) / np.asarray(scale)
        d = np.sqrt(((B[:, None, :] - A[None, :, :]) ** 2).sum(axis=2))
        # count solutions lying near this segment (not reference points hit)
        hits.append(int((d.min(axis=0) < tol).sum()))
    return sum(1 for h in hits if h > 0), hits


# --------------------------------------------------------------------------- #
# 4. Main algorithm
# --------------------------------------------------------------------------- #
@dataclass
class OTResult:
    name: str
    F: np.ndarray                      # non-dominated solutions (objective space)
    Y: np.ndarray                      # decision variables (y space)
    history: list[dict] = field(default_factory=list)
    elapsed: float = 0.0
    metrics: dict = field(default_factory=dict)


class OTEpsilonAD:
    """OT-εAD: adaptive epsilon-constraint decomposition based on optimtool.

    Parameters
    ----------
    n_slices      : number of initial epsilon slices
    n_starts      : multi-start count per slice
    alm_outer     : outer augmented-Lagrangian iterations
    refine_rounds : rounds of adaptive gap refinement
    polish        : whether to polish solutions with L-BFGS
    """

    def __init__(self, mop: SymbolicMOP, n_slices: int = 34, n_starts: int = 3,
                 alm_outer: int = 3, refine_rounds: int = 2,
                 polish: bool = True, seed: int = 42, timeout: float = 4.0,
                 verbose: bool = True):
        self.mop = mop
        self.n_slices = n_slices
        self.n_starts = n_starts
        self.alm_outer = alm_outer
        self.refine_rounds = refine_rounds
        self.polish = polish
        self.rng = np.random.default_rng(seed)
        self.engine = OTEngine(mop, timeout=timeout)
        self.verbose = verbose
        self._pool: list[np.ndarray] = []       # all scalarized solutions (y)
        self._eps_done: set[float] = set()

    # ---------- start generation ----------
    def _starts(self, eps: float, warm: np.ndarray | None) -> list[np.ndarray]:
        n, rng = self.mop.n, self.rng
        out = []
        if warm is not None:
            out.append(np.asarray(warm, dtype=float).copy())
        # stratified coverage of f1: place x1 near eps and in other valleys
        ys = self.mop.to_y(np.clip(eps, 0.01, 0.99))
        base = np.full(n, -2.0)              # other vars near 0 (Pareto set g -> 1)
        base[0] = ys
        out.append(base)
        while len(out) < self.n_starts:
            x1 = rng.uniform(0.01, 0.99)
            v = rng.uniform(-4.0, 0.5, size=n)
            v[0] = self.mop.to_y([x1])[0]
            out.append(v)
        return out

    # ---------- one epsilon subproblem: ALM + optimtool kernel ----------
    def _solve_slice(self, eps: float, warm: np.ndarray | None,
                     scale=(1.0, 1.0)) -> np.ndarray | None:
        best, best_viol = None, np.inf
        for y0 in self._starts(eps, warm):
            lam, rho, y = 0.0, 4.0, np.asarray(y0, dtype=float)
            for _ in range(self.alm_outer):
                expr = self.mop.scalarize("ec", eps=eps, lam=lam, rho=rho, scale=scale)
                yn = self.engine.solve(expr, y, kernel="bb")
                if yn is None:
                    break
                y = yn
                F = self.mop.evaluate(y)
                viol = abs(F[0] - eps)
                if viol < 1e-3:
                    break
                lam += rho * (F[0] - eps) / scale[0]
                rho *= 2.0
            if not np.all(np.isfinite(y)):
                continue
            F = self.mop.evaluate(y)
            score = F[1] / scale[1] + 5.0 * abs(F[0] - eps) / scale[0]
            if score < best_viol:
                best_viol, best = score, y.copy()
            self._pool.append(y.copy())
        return best

    # ---------- main flow ----------
    def run(self, scale=(1.0, 1.0), eps_range=(0.002, 0.999)) -> OTResult:
        t0 = time.time()
        eps_list = list(np.linspace(eps_range[0], eps_range[1], self.n_slices))
        warm = None
        hist = []
        for rnd in range(self.refine_rounds + 1):
            new_eps = [e for e in eps_list if round(float(e), 6) not in self._eps_done]
            for e in new_eps:
                warm = self._solve_slice(float(e), warm, scale)
                self._eps_done.add(round(float(e), 6))
            if self.verbose:
                print(f"  [OT-εAD] round {rnd}: slices={len(new_eps)} "
                      f"pool={len(self._pool)} calls={self.engine.calls}")
            if rnd == self.refine_rounds:
                break
            # adaptive refinement: insert slices at large f1 gaps of the
            # current non-dominated front
            FF = self.mop.evaluate_batch(np.array(self._pool))
            mask = nondominated(FF)
            f1s = np.sort(FF[mask, 0])
            if len(f1s) > 3:
                gaps = np.diff(f1s)
                thr = max(2.0 * np.median(gaps[gaps > 0]) if np.any(gaps > 0) else 0.1, 0.02)
                cand = np.where(gaps > thr)[0]
                cand = cand[np.argsort(-gaps[cand])][:8]
                for i in cand:
                    eps_list.append(float((f1s[i] + f1s[i + 1]) / 2))
            hist.append({"round": rnd, "slices": len(self._eps_done),
                         "pool": len(self._pool), "calls": self.engine.calls})

        Y = np.array(self._pool)
        FF = self.mop.evaluate_batch(Y)
        mask = nondominated(FF)
        Y, FF = Y[mask], FF[mask]

        # L-BFGS polishing: refine non-dominated solutions with optimtool's
        # quasi-Newton solver
        if self.polish and len(Y):
            z = FF.min(axis=0)
            # uniform sampling along f1 to bound quasi-Newton call count
            order = np.argsort(FF[:, 0])
            pick = order[np.linspace(0, len(order) - 1,
                                     min(24, len(order)), dtype=int)]
            for i in pick:
                w = float(np.clip((FF[i, 0] - z[0]) / max(np.ptp(FF[:, 0]), 1e-9), 0.02, 0.98))
                expr = self.mop.scalarize("atch", w=w, z=tuple(z), scale=scale,
                                          beta=30.0, rho=0.02)
                yn = self.engine.solve(expr, Y[i], kernel="lbfgs")
                if yn is not None:
                    self._pool.append(yn.copy())
            Y = np.array(self._pool)
            FF = self.mop.evaluate_batch(Y)
            mask = nondominated(FF)
            Y, FF = Y[mask], FF[mask]

        res = OTResult(name="OT-εAD (ALM + optimtool BB/L-BFGS)", F=FF, Y=Y,
                       history=hist, elapsed=time.time() - t0)
        if self.verbose:
            print(f"  [OT-εAD] done: {len(FF)} non-dominated, "
                  f"optimtool calls={self.engine.calls}, iters={self.engine.iterations}, "
                  f"failures={self.engine.failures}, {res.elapsed:.1f}s")
        return res


def weighted_sum_baseline(mop: SymbolicMOP, n_w: int = 41, n_starts: int = 3,
                          seed: int = 7, timeout: float = 4.0) -> OTResult:
    """Comparison baseline: same optimtool kernel, weighted-sum scalarization
    only."""
    t0 = time.time()
    rng = np.random.default_rng(seed)
    eng = OTEngine(mop, timeout=timeout)
    pool = []
    for w in np.linspace(0, 1, n_w):
        expr = mop.scalarize("ws", w=float(w))
        for _ in range(n_starts):
            v = rng.uniform(-4.0, 0.5, size=mop.n)
            v[0] = mop.to_y([rng.uniform(0.01, 0.99)])[0]
            y = eng.solve(expr, v, kernel="bb")
            if y is not None:
                pool.append(y)
    Y = np.array(pool)
    FF = mop.evaluate_batch(Y)
    mask = nondominated(FF)
    res = OTResult("Weighted sum (same optimtool kernel)", FF[mask], Y[mask],
                   elapsed=time.time() - t0)
    print(f"  [WS baseline] {len(res.F)} non-dominated, "
          f"optimtool calls={eng.calls}, {res.elapsed:.1f}s")
    return res
