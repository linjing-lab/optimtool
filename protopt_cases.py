#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Protein-design cases driven by the real structures in ``protopt_inputs/``.

Three layers of examples, all built on the same symbolic machinery:

  A  Geometry refinement  - nonlinear distance-residual system (gauss_newton /
                            levenberg_marquardt)
  B  Sequence design      - logits relaxation + inequality / equality cons tables
                            (penalty_quadratic*, lagrange_augmented*)
  C  Scalar relaxation    - single energy + analytic quadratic minimizer
                            (all 8 scalar-kind optimtool kernels)

The structures come from ``protopt_inputs/`` (10 PDB / mmCIF files,
one per design type), so both readers, multi-chain / DNA / HETATM assemblies,
residue specs, fixed motifs, exclusions and design-type presets are exercised.
If the directory is absent the original self-contained 5+4 demo PDB is used.

Command line
------------
  python protopt_cases.py
  python protopt_cases.py --inputs-dir protopt_inputs --output-dir runs/cases
  python protopt_cases.py --tour-only
  python protopt_cases.py --case binder.pdb --print-config
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import sympy as sp

# Allow running from an arbitrary cwd: protopt.py lives next to this script and
# the optimtool package may sit in a cloned repo subdirectory.
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import protopt

# ---------------------------------------------------------------------------
# Constants (defaults of the original self-contained demo)
# ---------------------------------------------------------------------------

CAND = [protopt.AA_INDEX[x] for x in "AEGKL"]        # alphabet indices of the candidates
CAND_NAMES = [protopt.CANONICAL[a] for a in CAND]
CHARGE = {a: protopt._CHARGE.get(protopt.CANONICAL[a], 0) for a in CAND}
W_CONTACT, W_PRIOR = 1.0, 0.1
IFACE_TARGET, CA_SPACING, DRIFT_W = 4.5, 3.8, 0.3
SIMPLEX_W = 2.0                                     # soft simplex penalty of Task C
BASE_CANDIDATES = "AEGKL"
MAX_CANDIDATES = 8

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

STRUCTURE_SUFFIXES = (".pdb", ".cif", ".mmcif")

# One structure per design type: filename -> (design_type, designed_chain,
# designable_residues, fixed_residues, omit_amino_acids, per_residue_omissions,
# what the file demonstrates).
INPUT_CASES: "dict[str, tuple]" = {
    "demo_complex.pdb": ("full_redesign", "A", "A1-3", "", "", None,
                         "bundled demo: two protein chains + DNA + ATP/ZN/HOH"),
    "demo_complex.cif": ("constraint_solver", "A", "A1-3", "", "", None,
                         "same assembly through the mmCIF reader"),
    "2BEG.pdb": ("mcmc_annealing", "A", "A1-3", "", "", None,
                 "three protein chains, longest annealing schedule"),
    "binder.pdb": ("interface_binder", "A", "A20-23", "A23", "CP", None,
                   "A20-45 interface window + frozen motif + Cys/Pro excluded"),
    "enzyme.pdb": ("motif_scaffold", "A", "A10-12", "A10,A12", "", None,
                   "catalytic H/D/E/S motif frozen by fixed_residues"),
    "1ABC.pdb": ("composition_bias", "A", "A1-3", "", "", None,
                 "DNA chain and HETATM context (PDB reader)"),
    "core.pdb": ("hydrophobic_core", "A", "A5-8", "", "",
                 {"A5,A9": "DEKR", "A12-14": "P"},
                 "hydrophobic window + per-residue omission table"),
    "complex.pdb": ("charge_optimization", "A", "A1-3", "", "", None,
                    "ligand / ion / water context"),
    "loop.pdb": ("loop_remodel", "A", "A30-33", "", "", None,
                 "A30-42 loop window"),
    "1ABC.cif": ("residual_solver", "B", "B1-3", "", "", None,
                 "mmCIF with --designed-chain B"),
}

MATRIX_STRUCTURE = "demo_complex.pdb"      # full 14-solver regression on this one


# ---------------------------------------------------------------------------
# 1. Input discovery
# ---------------------------------------------------------------------------

def default_inputs_dir() -> Path:
    env = os.environ.get("protopt_inputs")
    if env:
        return Path(env)
    for p in (_HERE / "protopt_inputs",
              _HERE.parent / "protopt_inputs",
              Path("/data/workspace/protopt_inputs")):
        if p.is_dir():
            return p
    return _HERE / "protopt_inputs"


def discover_inputs(inputs_dir: Path) -> "list[Path]":
    """Every PDB / mmCIF structure shipped in the example-input bundle."""
    if not inputs_dir.is_dir():
        return []
    return sorted(p for p in inputs_dir.iterdir()
                  if p.is_file() and p.suffix.lower() in STRUCTURE_SUFFIXES)


def case_spec(filename: str) -> dict:
    """Map a discovered structure onto one of the documented design scenarios."""
    dt, chain, designable, fixed, omit, omissions, note = INPUT_CASES.get(
        filename, ("full_redesign", None, "", "", "", None, "unlisted structure"))
    return dict(design_type=dt, designed_chain=chain,
                designable_residues=designable, fixed_residues=fixed,
                omit_amino_acids=omit, per_residue_omissions=omissions, note=note)


def make_demo_pdb(path: Path) -> None:
    """Fallback: chain A 5 residues (designed) / chain B 4 residues (partner)."""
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


# ---------------------------------------------------------------------------
# 2. Problem builders (generalised to arbitrary windows / alphabets)
# ---------------------------------------------------------------------------

def candidate_alphabet(wild: str, max_size: int = MAX_CANDIDATES) -> "list[str]":
    """Candidate letters = the window's wild-type letters, then the base set.

    Keeping the wild letters first guarantees ``prior`` is representable for
    any input structure, while the base set keeps the symbol count bounded.
    """
    letters = list(dict.fromkeys(list(wild) + list(BASE_CANDIDATES)))
    return [c for c in letters[:max_size] if c in protopt.AA_INDEX]


def build_geometry(cplx, space) -> dict:
    """Task A: nonlinear distance-residual system (backbone / interface refinement)."""
    design = cplx.design_chain
    P0 = np.array([design.residues[i].coord("CA") for i in space.positions], dtype=float)
    partners = []
    for r in space.partners:
        c = r.coord("CA")
        if c is None:
            c = r.coord()
        if c is not None:
            partners.append(c)
    Q = np.array(partners, dtype=float)
    n = len(P0)
    # Target partner for each design position: cycle over real partner residues
    # so a window longer than the partner chain is still well defined.
    Q_target = (np.array([Q[i % len(Q)] for i in range(n)], dtype=float)
                if len(Q) else P0 + np.array([IFACE_TARGET, 0.0, 0.0]))
    syms = sp.symbols(f"x0:{3 * n}", real=True)
    P = sp.Matrix(n, 3, syms)
    res = []
    for i in range(n):                       # target interface distance
        d = sp.sqrt(sum((P[i, k] - sp.Float(float(Q_target[i, k]))) ** 2 for k in range(3)))
        res.append(d - sp.Float(IFACE_TARGET))
    for i in range(n - 1):                   # intra-chain CA spacing
        d = sp.sqrt(sum((P[i, k] - P[i + 1, k]) ** 2 for k in range(3)))
        res.append(d - sp.Float(CA_SPACING))
    for i in range(n):                       # drift regularizer
        for k in range(3):
            res.append(sp.Float(DRIFT_W) * (P[i, k] - sp.Float(float(P0[i, k]))))
    R = sp.Matrix(res)
    return dict(syms=syms, P=P, R=R, x0=P0.reshape(-1).tolist(),
                P0=P0, Q=Q_target, n=n, f=sp.lambdify(syms, R, "numpy"))


def build_sequence(cplx, space, max_candidates: int = MAX_CANDIDATES) -> dict:
    """Task B: logits relaxation objective + inequality/equality constraint tables."""
    n = space.n_positions
    wild = space.sequence()
    cand_names = candidate_alphabet(wild, max_candidates)
    m = len(cand_names)
    cand = [protopt.AA_INDEX[c] for c in cand_names]
    charge = {a: protopt._CHARGE.get(protopt.CANONICAL[a], 0) for a in cand}
    J = protopt.contact_potential()
    G = space.contact_weights @ space.partner_onehots() @ J.T      # (n, 20)
    g = G[:, cand]
    prior = np.zeros((n, m), dtype=float)
    for i, ch in enumerate(wild):
        prior[i, cand_names.index(ch)] = 1.0
    x0 = (0.88 * prior + 0.12 / max(1, m - 1) * (1 - prior)).reshape(-1).tolist()

    syms = sp.symbols(f"z0:{n * m}", real=True)
    Z = sp.Matrix(n, m, syms)              # rows = positions, columns = candidates
    contact = sum(sp.Float(W_CONTACT * float(g[i, a])) * Z[i, a]
                 for i in range(n) for a in range(m))
    prior_dev = sum((Z[i, a] - sp.Float(float(prior[i, a]))) ** 2
                    for i in range(n) for a in range(m))
    F = sp.Matrix([contact + sp.Float(W_PRIOR) * prior_dev])       # 1x1 scalar objective

    def idx(letter: str) -> int:
        return cand_names.index(letter) if letter in cand_names else 0

    k_idx, g_idx, a_idx = (idx(x) for x in "KGA")
    scale = max(1.0, n / 3.0)             # bounds grow with the design window
    C = sp.Matrix([
        sum(Z[i, k_idx] for i in range(n)) - 1.0 * scale,        # upper bound on Lys count
        sum(Z[i, g_idx] for i in range(n)) - 0.8 * scale,        # upper bound on Gly fraction
        sum(sp.Float(abs(charge[cand[a]])) * Z[i, a]
            for i in range(n) for a in range(m)) - 1.2 * scale,  # upper bound on total charge
        sum(Z[i, a_idx] for i in range(n)) - 1.5 * scale,        # upper bound on Ala count
    ])
    H = sp.Matrix(
        [sum(Z[i, a] for a in range(m)) - 1 for i in range(n)]    # per-position normalization
        + [sum(Z[i, k_idx] for i in range(n)) - 1.0 * scale,      # salt bridge
           sum(Z[i, g_idx] for i in range(n))])                   # Gly forbidden
    fns = {name: sp.lambdify(syms, A, "numpy") for name, A in
           (("F", F), ("C", C), ("H", H))}
    return dict(syms=syms, Z=Z, F=F, C=C, H=H, fns=fns, x0=x0,
                prior=prior, g=g, wild=wild, n=n, m=m,
                cand=cand, cand_names=cand_names, charge=charge)


def build_scalar(seq: dict) -> dict:
    """Task C: single scalar energy + its analytic (quadratic) minimizer."""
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


def build_problem(path=None, spec=None, max_candidates: int = MAX_CANDIDATES) -> dict:
    """Build all three tasks from a real example structure (or the fallback PDB)."""
    spec = dict(spec or {})
    if path is None:
        pdb = Path(tempfile.gettempdir()) / "_protopt_cases_demo.pdb"
        make_demo_pdb(pdb)
        cplx = protopt.read_structure(str(pdb), designed_chain="A")
        space = protopt.DesignSpace.from_config(cplx, designable_residues="A1-3")
        name = "_protopt_cases_demo.pdb (fallback)"
    else:
        path = Path(path)
        cplx = protopt.read_structure(str(path), designed_chain=spec.get("designed_chain"))
        space = protopt.DesignSpace.from_config(
            cplx,
            fixed_residues=spec.get("fixed_residues", ""),
            designable_residues=spec.get("designable_residues", ""),
            omit_amino_acids=spec.get("omit_amino_acids", ""),
            per_residue_omissions=spec.get("per_residue_omissions"))
        name = path.name
    seq = build_sequence(cplx, space, max_candidates=max_candidates)
    return dict(name=name, cplx=cplx, space=space, spec=spec,
                geo=build_geometry(cplx, space), seq=seq,
                scalar=build_scalar(seq), scalar_solvers=scalar_solvers())


# ---------------------------------------------------------------------------
# 3. Solver adapters (reuse protopt's timeout guard of _call)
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
# 4. Decoding and evaluation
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
    names = seq_task["cand_names"]
    seq = "".join(names[int(np.argmax(Z[i]))] for i in range(n))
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


def decode_design(z: np.ndarray, space, active) -> str:
    """Decode continuous logits back into the design-window sequence string."""
    chars = list(space.sequence())
    for i in active:
        banned = {protopt.AA_INDEX[a] for a in space.omissions.get(i, set())
                  if a in protopt.AA_INDEX}
        order = sorted(range(protopt.N_AA), key=lambda a: -z[i, a])
        pick = next((a for a in order if a not in banned), order[0])
        chars[i] = protopt.CANONICAL[pick]
    return "".join(chars)


# ---------------------------------------------------------------------------
# 5. Catalogue, full solver matrix, and the input tour
# ---------------------------------------------------------------------------

def print_catalogue(paths, inputs_dir: Path) -> None:
    """Exercise read_structure / read_pdb / read_mmcif / Complex.summary."""
    print(f"== Example inputs: {inputs_dir} ({len(paths)} structures) ==")
    for p in paths:
        cplx = protopt.read_structure(str(p))
        # Explicit reader as well, to show both code paths are live.
        explicit = (protopt.read_mmcif(str(p)) if p.suffix.lower() in (".cif", ".mmcif")
                    else protopt.read_pdb(str(p)))
        s = cplx.summary()
        kinds = ",".join(f"{k}:{v}" for k, v in sorted(s["residue_counts"].items()))
        chains = ",".join(f"{k}={v['seq'][:8]}({v['n_protein']})"
                          for k, v in s["chains"].items())
        spec = case_spec(p.name)
        print(f"  {p.name:20s} reader={'mmCIF' if p.suffix.lower() in ('.cif', '.mmcif') else 'PDB':5s} "
              f"atoms={s['n_atoms']:3d} kinds={kinds:42s} chains={chains:52s} "
              f"explicit_ok={explicit.summary()['n_atoms'] == s['n_atoms']}")
        print(f"  {'':20s} -> design_type={spec['design_type']:20s} "
              f"designed_chain={spec['designed_chain']} "
              f"window={spec['designable_residues'] or '(whole chain)':10s} {spec['note']}")


def run_solver_matrix(prob: dict) -> "list[dict]":
    """Original 14-solver regression, now on a real example structure."""
    print(f"\n== Solver matrix on {prob['name']} "
          f"(window={prob['space'].sequence()}, "
          f"candidates={''.join(prob['seq']['cand_names'])}) ==")
    rows = []
    for solver in list(SOLVER_KIND) + prob["scalar_solvers"]:
        res = (solve(solver, prob) if solver in SOLVER_KIND
               else solve_scalar(solver, prob))
        res.update(evaluate(res, prob))
        rows.append(res)
        if res["kind"] == "residual":
            tail = (f"iface={res['iface_d']:.3f}A  ||r||={res['residual']:.4f}")
        elif res["kind"] == "scalar":
            tail = (f"E={res['objective']:+.4f}  dE*={res['opt_gap']:.2e}  "
                    f"seq={res['sequence']}  {','.join(res['mutations'])}")
        else:
            tail = (f"F={res['objective']:+.4f}  seq={res['sequence']}  "
                    f"{','.join(res['mutations'])}")
        print(f"{solver:24s} {res['task']}  k={res['iterations']:3d}  {tail}")
    return rows


def run_input_tour(paths, output_dir: Path, timeout: float = 20.0) -> "list[dict]":
    """One design scenario per input structure, driven by DESIGN_TYPES presets.

    Each case goes through load_config -> CompositeObjective -> DesignSpace ->
    OptimtoolBackend.minimize_objective -> mutations_between -> with_sequence ->
    write_ca_pdb / write_structure, so the whole public surface is exercised
    on every bundled structure rather than on a single toy PDB.
    """
    print("\n== Input tour: one design type per structure ==")
    out = protopt.ensure_dir(output_dir)
    rows = []
    for p in paths:
        spec = case_spec(p.name)
        cfg = protopt.load_config(design_type=spec["design_type"])
        objective = protopt.CompositeObjective(
            cfg.get("objectives"),
            term_kwargs=cfg.get("objective_term_kwargs") or {})
        cplx = protopt.read_structure(str(p), designed_chain=spec["designed_chain"])
        space = protopt.DesignSpace.from_config(
            cplx,
            fixed_residues=spec["fixed_residues"],
            designable_residues=spec["designable_residues"],
            omit_amino_acids=spec["omit_amino_acids"],
            per_residue_omissions=spec["per_residue_omissions"])
        active = space.designable_indices() or list(range(space.n_positions))
        ctx = objective.context(space, active)
        backend = protopt.OptimtoolBackend(solver=str(cfg["solver"]),
                                           epsilon=1e-4, timeout=timeout)
        wild = space.sequence()
        t0 = time.time()
        status = "ok"
        try:
            res = backend.minimize_objective(objective, ctx)
            z = space.with_logits(active, res.x)
            window = decode_design(z, space, active)
            score = float(res.final_loss)
            iters = int(res.iterations)
        except Exception as exc:                 # keep the tour going
            window, score, iters = wild, float("nan"), 0
            status = f"{type(exc).__name__}: {exc}"[:80]
        elapsed = time.time() - t0

        space.apply_sequence(window)
        resnums = [cplx.design_chain.residues[i].resnum for i in space.positions]
        muts = protopt.mutations_between(wild, window, resnums,
                                         chain=cplx.designed_chain)
        designed = cplx.with_sequence(space.expand(window))
        # 1ABC.pdb and 1ABC.cif share a stem: keep both outputs distinct.
        case_dir = protopt.ensure_dir(out / p.name.replace(".", "_"))
        protopt.write_ca_pdb(designed, case_dir / "design.pdb")
        protopt.write_structure(designed, case_dir / "design_full.pdb")
        (case_dir / "design.fasta").write_text(
            f">{p.stem} design_type={spec['design_type']} solver={backend.solver}\n"
            f"{window}\n", encoding="utf-8")

        row = dict(structure=p.name, design_type=spec["design_type"],
                   solver=backend.solver, kind=backend.kind,
                   designed_chain=cplx.designed_chain,
                   n_design=space.n_positions, n_active=len(active),
                   n_partners=len(space.partners),
                   n_omissions=len(space.omissions),
                   n_fixed=int(space.fixed_mask.sum()),
                   atoms=cplx.summary()["n_atoms"],
                   objective_terms=[t.name for t in objective.terms],
                   iterations=iters, score=score, elapsed=round(elapsed, 2),
                   mutations=muts, status=status)
        rows.append(row)
        print(f"{p.name:20s} {spec['design_type']:20s} "
              f"{backend.solver:22s} [{backend.kind:18s}] "
              f"n={space.n_positions} active={len(active)} fixed={row['n_fixed']} "
              f"omit={row['n_omissions']} partners={row['n_partners']} "
              f"k={iters:3d} f={score:+.4f}  mut={','.join(muts) or '(none)'}  {status}")
    return rows


def print_summary(paths, matrix_rows, tour_rows, inputs_dir: Path, out_dir: Path) -> None:
    solvers = {r["solver"] for r in matrix_rows} | {r["solver"] for r in tour_rows}
    kinds = {r["kind"] for r in matrix_rows} | {r["kind"] for r in tour_rows}
    terms = {t for r in tour_rows for t in r["objective_terms"]}
    print("\n== Coverage ==")
    print(f"  structures      : {len(paths)} / {len(INPUT_CASES)} bundled "
          f"({sum(1 for p in paths if p.suffix.lower() in ('.cif', '.mmcif'))} mmCIF, "
          f"{sum(1 for p in paths if p.suffix.lower() == '.pdb')} PDB) from {inputs_dir}")
    print(f"  solvers         : {len(solvers)} / {len(protopt.available_solvers())} "
          f"({', '.join(sorted(solvers))})")
    print(f"  solver kinds    : {', '.join(sorted(kinds))}")
    print(f"  objective terms : {', '.join(sorted(terms))}")
    print(f"  design types    : {len({r['design_type'] for r in tour_rows})} "
          f"/ {len(protopt.DESIGN_TYPES)}")
    print(f"  matrix rows     : {len(matrix_rows)}   tour rows: {len(tour_rows)}")
    print(f"  PDB outputs     : {out_dir}")
    print("  modules used    : read_structure/read_pdb/read_mmcif, Complex.summary/"
          "with_sequence, DesignSpace.from_config/apply_sequence/expand/with_logits, "
          "CompositeObjective, OptimtoolBackend.minimize/minimize_objective/_call, "
          "load_config, DESIGN_TYPES, mutations_between, contact_potential, "
          "write_ca_pdb, write_structure, ensure_dir")


# ---------------------------------------------------------------------------
# 6. Main flow
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Protein-design cases driven by protopt_inputs structures")
    ap.add_argument("--inputs-dir", default=None,
                    help="directory of example structures (default: auto-detect; "
                         "env protopt_inputs overrides)")
    ap.add_argument("--output-dir", default=None,
                    help="where the tour writes designed PDBs (default: <inputs-dir>/cases_output)")
    ap.add_argument("--case", default=None,
                    help="run the input tour on a single filename, e.g. binder.pdb")
    ap.add_argument("--tour-only", action="store_true",
                    help="skip the full 14-solver matrix")
    ap.add_argument("--catalogue-only", action="store_true",
                    help="only list/parse the input structures")
    ap.add_argument("--max-candidates", type=int, default=MAX_CANDIDATES,
                    help="bound on the Task B candidate alphabet")
    ap.add_argument("--timeout", type=float, default=20.0,
                    help="solver wall-clock budget for the input tour")
    ap.add_argument("--print-config", action="store_true",
                    help="print the effective config of the matrix structure")
    args = ap.parse_args(argv)

    inputs_dir = Path(args.inputs_dir) if args.inputs_dir else default_inputs_dir()
    paths = discover_inputs(inputs_dir)
    if args.case:
        paths = [p for p in paths if p.name == args.case]
        if not paths:
            ap.error(f"--case {args.case!r} not found in {inputs_dir}")
    out_dir = (Path(args.output_dir) if args.output_dir
               else inputs_dir / "cases_output")

    if not paths:
        print(f"== {inputs_dir} has no structures; falling back to make_demo_pdb() ==")
        if args.catalogue_only:
            return 0
        prob = build_problem(max_candidates=args.max_candidates)
        if args.print_config:
            print("\n== Effective config ==")
            print({k: v for k, v in protopt.DEFAULTS.items()
                   if k in ("design_type", "solver", "cycles", "objectives")})
        if args.tour_only:
            fallback = Path(tempfile.gettempdir()) / "_protopt_cases_demo.pdb"
            run_input_tour([fallback], out_dir, timeout=args.timeout)
        else:
            run_solver_matrix(prob)
        return 0

    print_catalogue(paths, inputs_dir)
    if args.catalogue_only:
        return 0

    matrix_rows = []
    if not args.tour_only:
        matrix_path = next((p for p in paths if p.name == MATRIX_STRUCTURE), paths[0])
        prob = build_problem(matrix_path, case_spec(matrix_path.name),
                             max_candidates=args.max_candidates)
        if args.print_config:
            cfg = protopt.load_config(design_type=case_spec(matrix_path.name)["design_type"])
            print("\n== Effective config ==")
            print({k: cfg[k] for k in ("design_type", "solver", "cycles",
                                       "objectives", "objective_term_kwargs")})
        matrix_rows = run_solver_matrix(prob)

    tour_rows = run_input_tour(paths, out_dir, timeout=args.timeout)
    print_summary(paths, matrix_rows, tour_rows, inputs_dir, out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
