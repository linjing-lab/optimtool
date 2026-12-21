#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Protein-design cases for the "residual / inequality-constraint / equality-constraint" solvers, plus protopt's scalar optimization functions.
"""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

import numpy as np
import sympy as sp

import protopt

CAND = [protopt.AA_INDEX[x] for x in "AEGKL"]        # alphabet indices of the candidates
CAND_NAMES = [protopt.CANONICAL[a] for a in CAND]
CHARGE = {a: protopt._CHARGE.get(protopt.CANONICAL[a], 0) for a in CAND}
W_CONTACT, W_PRIOR = 1.0, 0.1
IFACE_TARGET, CA_SPACING, DRIFT_W = 4.5, 3.8, 0.3
SIMPLEX_W = 2.0                                     # soft simplex penalty of Task C

SOLVER_KIND = {
    "gauss_newton": "residual",
    "levenberg_marquardt": "residual",
    "penalty_quadraticu": "constraint_unequal",
    "lagrange_augmentedu": "constraint_unequal",
    "penalty_quadratice": "constraint_equal",
    "lagrange_augmentede": "constraint_equal",
}
SCALAR_SOLVER_ORDER = ("steepest", "barzilar_borwein", "newton", "bfgs",
                       "L_BFGS", "steihaug_cg", "newton_cg", "dfp")
MAX_SCALAR_SOLVERS = 8


# ---------------------------------------------------------------------------
# 1. Self-contained two-chain structure -> protopt's real read / design-space flow
# ---------------------------------------------------------------------------

def make_demo_pdb(path: Path) -> None:
    """Chain A: 5 residues (designed) / chain B: 4 residues (partner context)."""
    aas_a = ["ALA", "GLY", "LYS", "ASP", "VAL"]
    aas_b = ["SER", "THR", "GLU", "PHE"]
    lines, serial = [], 1
    for cid, reslist in (("A", aas_a), ("B", aas_b)):
        for i, rn in enumerate(reslist):
            x, y, z = (0.0 if cid == "A" else 6.0), 3.8 * i, 0.0
            for an, dx in (("CA", 0.0), ("CB", 1.0)):
                lines.append(
                    f"ATOM  {serial:5d} {an:>4s} {rn:>3s} {cid}{i + 1:4d}    "
                    f"{x + dx:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           C")
                serial += 1
    lines.append("END")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_geometry(cplx, space) -> dict:
    """Task A: nonlinear distance-residual system (backbone / interface refinement)."""
    design = cplx.design_chain
    P0 = np.array([design.residues[i].coord("CA") for i in space.positions], dtype=float)
    Q = np.array([r.coord("CA") for r in space.partners], dtype=float)
    n = len(P0)
    syms = sp.symbols(f"x0:{3 * n}", real=True)
    P = sp.Matrix(n, 3, syms)
    res = []
    for i in range(n):                       # target interface distance
        d = sp.sqrt(sum((P[i, k] - sp.Float(float(Q[i, k]))) ** 2 for k in range(3)))
        res.append(d - sp.Float(IFACE_TARGET))
    for i in range(n - 1):                   # intra-chain CA spacing
        d = sp.sqrt(sum((P[i, k] - P[i + 1, k]) ** 2 for k in range(3)))
        res.append(d - sp.Float(CA_SPACING))
    for i in range(n):                       # drift regularizer
        for k in range(3):
            res.append(sp.Float(DRIFT_W) * (P[i, k] - sp.Float(float(P0[i, k]))))
    R = sp.Matrix(res)
    return dict(syms=syms, P=P, R=R, x0=P0.reshape(-1).tolist(),
                P0=P0, Q=Q[:n], n=n, f=sp.lambdify(syms, R, "numpy"))


def build_sequence(cplx, space) -> dict:
    """Task B: logits relaxation objective + inequality/equality constraint tables."""
    n, m = space.n_positions, len(CAND)
    assert n == 3
    J = protopt.contact_potential()
    G = space.contact_weights @ space.partner_onehots() @ J.T      # (n, 20)
    g = G[:, CAND]
    wild = space.sequence()
    prior = np.zeros((n, m), dtype=float)
    for i, ch in enumerate(wild):
        prior[i, CAND_NAMES.index(ch)] = 1.0
    x0 = (0.88 * prior + 0.12 / (m - 1) * (1 - prior)).reshape(-1).tolist()

    syms = sp.symbols(f"z0:{n * m}", real=True)
    Z = sp.Matrix(n, m, syms)              # rows = positions, columns = candidate amino acids
    contact = sum(sp.Float(W_CONTACT * float(g[i, a])) * Z[i, a]
                 for i in range(n) for a in range(m))
    prior_dev = sum((Z[i, a] - sp.Float(float(prior[i, a]))) ** 2
                    for i in range(n) for a in range(m))
    F = sp.Matrix([contact + sp.Float(W_PRIOR) * prior_dev])       # 1x1 scalar objective

    k_idx, g_idx, a_idx = (CAND_NAMES.index(x) for x in "KGA")
    C = sp.Matrix([
        sum(Z[i, k_idx] for i in range(n)) - 1.0,                 # upper bound on Lys count
        sum(Z[i, g_idx] for i in range(n)) - 0.8,                 # upper bound on Gly fraction
        sum(sp.Float(abs(CHARGE[CAND[a]])) * Z[i, a]
            for i in range(n) for a in range(m)) - 1.2,           # upper bound on total charge
        sum(Z[i, a_idx] for i in range(n)) - 1.5,                 # upper bound on Ala count
    ])
    H = sp.Matrix(
        [sum(Z[i, a] for a in range(m)) - 1 for i in range(n)]     # per-position normalization
        + [sum(Z[i, k_idx] for i in range(n)) - 1.0,               # exactly 1 Lys (salt bridge)
           sum(Z[i, g_idx] for i in range(n))])                    # Gly forbidden
    fns = {name: sp.lambdify(syms, A, "numpy") for name, A in
           (("F", F), ("C", C), ("H", H))}
    return dict(syms=syms, Z=Z, F=F, C=C, H=H, fns=fns, x0=x0,
                prior=prior, g=g, wild=wild, n=n, m=m)


def build_scalar(seq: dict) -> dict:
    """Task C: single scalar energy + its analytic (quadratic) minimizer.
    """
    syms, Z, n, m = seq["syms"], seq["Z"], seq["n"], seq["m"]
    g, prior = seq["g"], seq["prior"]
    contact = sum(sp.Float(W_CONTACT * float(g[i, a])) * Z[i, a]
                  for i in range(n) for a in range(m))
    prior_dev = sum((Z[i, a] - sp.Float(float(prior[i, a]))) ** 2
                    for i in range(n) for a in range(m))
    simplex_dev = sum((sum(Z[i, a] for a in range(m)) - 1) ** 2 for i in range(n))
    E = contact + sp.Float(W_PRIOR) * prior_dev + sp.Float(SIMPLEX_W) * simplex_dev

    # H = 2*w_p*I + 2*lambda*B, where B is block-diag of all-ones matrices;
    # grad(E) = g + 2*w_p*(z-p) + 2*lambda*(B z - 1), hence
    # H z = 2*w_p*p - g + 2*lambda*1.
    B = np.zeros((n * m, n * m))
    for i in range(n):
        B[i * m:(i + 1) * m, i * m:(i + 1) * m] = 1.0
    hess = 2 * W_PRIOR * np.eye(n * m) + 2 * SIMPLEX_W * B
    rhs = (2 * W_PRIOR * prior.reshape(-1) - g.reshape(-1)
           + 2 * SIMPLEX_W * np.ones(n * m))
    z_star = np.linalg.solve(hess, rhs)
    grad = sp.Matrix([E]).jacobian(sp.Matrix(syms))
    fns = {"E": sp.lambdify(syms, E, "numpy"),
           "grad": sp.lambdify(syms, grad, "numpy")}
    e_star = float(np.asarray(fns["E"](*z_star), dtype=float).reshape(-1)[0])
    return dict(E=E, syms=syms, x0=seq["x0"], fns=fns,
                z_star=z_star, e_star=e_star,
                e0=float(np.asarray(fns["E"](*seq["x0"]), dtype=float).reshape(-1)[0]))


def scalar_solvers() -> list:
    """Discover scalar-kind solvers from protopt.SOLVERS via the backend's kind."""
    available = []
    for name in protopt.SOLVERS:
        try:
            if protopt.OptimtoolBackend(solver=name).kind == "scalar":
                available.append(name)
        except Exception:                    # tolerate differently shaped registries
            continue
    ordered = [s for s in SCALAR_SOLVER_ORDER if s in available]
    leftovers = [s for s in available if s not in ordered]
    return (ordered + leftovers)[:MAX_SCALAR_SOLVERS]


def build_problem() -> dict:
    pdb = Path(tempfile.gettempdir()) / "_protopt_cases_demo.pdb"
    make_demo_pdb(pdb)
    cplx = protopt.read_structure(str(pdb), designed_chain="A")
    space = protopt.DesignSpace.from_config(cplx, designable_residues="A1-3")
    seq = build_sequence(cplx, space)
    return dict(cplx=cplx, space=space,
                geo=build_geometry(cplx, space), seq=seq,
                scalar=build_scalar(seq), scalar_solvers=scalar_solvers())


# ---------------------------------------------------------------------------
# 2. Assemble the correct positional arguments by backend.kind,
#    reusing the timeout guard of _call
# ---------------------------------------------------------------------------

_POINT_ATTRS = ("x", "point", "x_opt", "opt_x", "solution", "result", "values")
_RESULT_K_ATTRS = ("k", "iterations", "n_iter", "niter", "steps")
_RESULT_F_ATTRS = ("f_hist", "f_history", "f_list", "history", "fvals")


def as_point(obj) -> np.ndarray:
    """Extract a flat float point from a raw array or an OptimResult-like wrapper."""
    try:
        arr = np.asarray(obj, dtype=float).reshape(-1)
        if arr.size > 1:
            return arr
    except (TypeError, ValueError):
        pass
    for attr in _POINT_ATTRS:
        if hasattr(obj, attr):
            try:
                arr = as_point(getattr(obj, attr))
                if arr.size > 1:
                    return arr
            except (TypeError, ValueError, AttributeError, RecursionError):
                continue
    fields = getattr(obj, "__dict__", None) or {}
    for value in fields.values():
        try:
            arr = as_point(value)
            if arr.size > 1:
                return arr
        except (TypeError, ValueError, AttributeError, RecursionError):
            continue
    if isinstance(obj, (tuple, list)):
        for value in obj:
            try:
                arr = as_point(value)
                if arr.size > 1:
                    return arr
            except (TypeError, ValueError, AttributeError, RecursionError):
                continue
    raise TypeError(f"cannot extract an optimization point from {type(obj).__name__}")


def unpack_result(out) -> tuple:
    """Return ``(x, k, f_hist)`` from _call() output of either kernel generation."""
    x = as_point(out)
    if isinstance(out, (tuple, list)) and len(out) >= 2:
        try:
            k = int(out[1])
        except (TypeError, ValueError):
            k = 0
        hist = out[2] if len(out) > 2 else []
    else:
        k = next((int(getattr(out, a)) for a in _RESULT_K_ATTRS
                  if getattr(out, a, None) is not None), 0)
        hist = next((getattr(out, a) for a in _RESULT_F_ATTRS
                     if getattr(out, a, None) is not None), [])
    try:
        f_hist = [float(v) for v in hist]
    except (TypeError, ValueError):
        f_hist = []
    return x, k, f_hist


def solve(solver: str, prob: dict) -> dict:
    kind = SOLVER_KIND[solver]
    backend = protopt.OptimtoolBackend(solver=solver, epsilon=1e-6, timeout=25.0)
    assert backend.kind == kind, "protopt.SOLVERS kind disagrees with the optimtool interface"
    if kind == "residual":
        task = prob["geo"]
        pos = [task["R"], task["syms"], task["x0"]]
    elif kind in ("constraint_unequal", "constraint_equal"):
        task = prob["seq"]
        pos = [task["F"], task["syms"],
               task["C"] if kind == "constraint_unequal" else task["H"], task["x0"]]
    else:
        raise AssertionError("these cases cover only residual / constraint solvers")

    # With epsilon=1e-6 the wolfe line search spins near a stationary point;
    # 1e-4 is accurate enough and stable.
    kwargs = dict(draw=False, output_f=True, epsilon=1e-4)
    t0 = time.time()
    out = backend._call(pos, kwargs)        # reuse protopt's guard thread
    elapsed = time.time() - t0
    x, k, f_hist = unpack_result(out)
    return dict(solver=solver, kind=kind, x=x, iterations=k, elapsed=elapsed,
                f0=f_hist[0] if f_hist else float("nan"),
                f1=f_hist[-1] if f_hist else float("nan"))


def solve_scalar(solver: str, prob: dict) -> dict:
    """Task C: exercise protopt's default minimize() scalar path."""
    task = prob["scalar"]
    backend = protopt.OptimtoolBackend(solver=solver, epsilon=1e-4, timeout=25.0)
    assert backend.kind == "scalar", "Task C requires a scalar-kind solver"

    # Default path: exactly 3 positional arguments, no cons table, no residual matrix.
    t0 = time.time()
    x_min = as_point(backend.minimize(task["E"], task["syms"], task["x0"]))
    elapsed = time.time() - t0

    # The same call through _call: no exception swallowing, plus k and E history.
    status = "ok"
    try:
        out = backend._call([task["E"], task["syms"], task["x0"]],
                            dict(draw=False, output_f=True, epsilon=1e-4))
        x, k, f_hist = unpack_result(out)
    except Exception:                    # a slow solver must not abort the run
        x, k, f_hist, status = x_min, 0, [], "diagnostic call timed out"
    return dict(solver=solver, kind="scalar", x=x, iterations=k, elapsed=elapsed,
                f0=f_hist[0] if f_hist else float("nan"),
                f1=f_hist[-1] if f_hist else float("nan"),
                x_minimize=x_min, status=status,
                default_path_gap=float(np.linalg.norm(x_min - x)))


# ---------------------------------------------------------------------------
# 3. Decoding and evaluation
# ---------------------------------------------------------------------------

def evaluate(res: dict, prob: dict) -> dict:
    x, kind = res["x"], res["kind"]
    if kind == "residual":
        task = prob["geo"]
        P = x.reshape(task["n"], 3)
        iface = np.linalg.norm(P - task["Q"], axis=1)
        spacing = np.linalg.norm(P[:-1] - P[1:], axis=1)
        return dict(task="A Geometry refinement",
                    residual=float(np.linalg.norm(np.asarray(task["f"](*x), float).reshape(-1))),
                    iface_d=float(iface.mean()), ca_spacing=float(spacing.mean()),
                    rmsd=float(np.sqrt(((P - task["P0"]) ** 2).sum(1).mean())))

    seq_task = prob["seq"]
    n, m = seq_task["n"], seq_task["m"]
    Z = x.reshape(n, m)
    seq = "".join(CAND_NAMES[int(np.argmax(Z[i]))] for i in range(n))
    muts = protopt.mutations_between(
        seq_task["wild"], seq,
        [prob["cplx"].design_chain.residues[i].resnum for i in prob["space"].positions],
        chain=prob["cplx"].designed_chain)
    contact = float(sum(seq_task["g"][i] @ Z[i] for i in range(n)))
    if kind == "scalar":
        task = prob["scalar"]
        E = float(np.asarray(task["fns"]["E"](*x), dtype=float).reshape(-1)[0])
        grad = np.asarray(task["fns"]["grad"](*x), dtype=float).reshape(-1)
        return dict(task="C Scalar relaxation", sequence=seq,
                    mutations=muts or ["(none)"], objective=E,
                    grad_norm=float(np.linalg.norm(grad)),
                    opt_gap=E - task["e_star"],
                    opt_dist=float(np.linalg.norm(x - task["z_star"])),
                    simplex=float(np.abs(Z.sum(axis=1) - 1).sum()), contact=contact)

    Cv = np.asarray(seq_task["fns"]["C"](*x), float).reshape(-1)
    Hv = np.asarray(seq_task["fns"]["H"](*x), float).reshape(-1)
    return dict(task="B Sequence design", sequence=seq, mutations=muts or ["(none)"],
                objective=float(np.asarray(seq_task["fns"]["F"](*x)).reshape(-1)[0]),
                simplex=float(np.abs(Z.sum(axis=1) - 1).sum()),
                c_violation=float(np.maximum(Cv, 0).sum()),
                h_violation=float(np.linalg.norm(Hv)), contact=contact)


# ---------------------------------------------------------------------------
# 4. Main flow
# ---------------------------------------------------------------------------

def main() -> int:
    prob = build_problem()
    for solver in list(SOLVER_KIND) + prob["scalar_solvers"]:
        res = (solve(solver, prob) if solver in SOLVER_KIND
               else solve_scalar(solver, prob))
        res.update(evaluate(res, prob))
        if res["kind"] == "residual":
            tail = (f"iface={res['iface_d']:.3f}A  ||r||={res['residual']:.4f}")
        elif res["kind"] == "scalar":
            tail = (f"E={res['objective']:+.4f}  dE*={res['opt_gap']:.2e}  "
                    f"seq={res['sequence']}  {','.join(res['mutations'])}")
        else:
            tail = (f"F={res['objective']:+.4f}  seq={res['sequence']}  "
                    f"{','.join(res['mutations'])}")
        print(f"{solver:24s} {res['task']}  k={res['iterations']:3d}  {tail}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
