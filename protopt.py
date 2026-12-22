#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""protopt - a generic, model-agnostic sequence-design optimization kernel.
Layout
------
  Section 0  utilities
  Section 1  alphabet + contact potential
  Section 2  generic structure model (PDB / mmCIF, all-atom, multi-type)
  Section 3  DesignSpace (discrete sequence + continuous logit relaxation)
  Section 4  sympy objectives
  Section 5  optimtool backend
  Section 6  GradMCMC branch
  Section 7  DesignDriver (cycling loop) + config
  Section 8  public API

Command line
------------
  # 0) List all protein-design optimization types and their command-line
  #     examples (the examples are written in this file)
  python protopt.py --list-design-types

  # 0b) Quick check with the bundled demo_complex.pdb / .cif in this directory
  #     (two protein chains + DNA + ligand/ion/water, covering both the PDB
  #      and mmCIF readers)
  python protopt.py --pdb demo_complex.pdb --design-type interface_binder \\
      --designable-residues A1-12 --cycles 3 --print-summary

  # 1) Full-chain redesign (scalar solver + GradMCMC, the default type)
  python protopt.py --pdb 2BEG.pdb --design-type full_redesign --cycles 4 --output-dir runs/full

  # 2) Interface binder design: freeze the motif, open the interface segment
  #    only, exclude Cys/Pro
  python protopt.py --pdb binder.pdb --designed-chain A --design-type interface_binder \\
      --designable-residues A20-45 --fixed-residues A23,A27 \\
      --omit-amino-acids CP --print-summary

  # 3) Functional-motif scaffolding: motif_consistency freezes catalytic sites
  python protopt.py --pdb enzyme.pdb --design-type motif_scaffold \\
      --fixed-residues A10,A12,A15 --objectives contact_energy,motif_consistency,sequence_prior

  # 4) Global amino-acid composition bias (composition term + term_kwargs)
  python protopt.py --pdb 1ABC.pdb --design-type composition_bias \\
      --composition-target '{"A":0.2,"L":0.2,"K":0.1}' --cycles 8

  # 5) Hydrophobic-core repacking with a per-position exclusion table
  python protopt.py --pdb core.pdb --design-type hydrophobic_core \\
      --per-residue-omissions '{"A5,A9":"DEKR","A12-14":"P"}' --solver L_BFGS

  # 6) Charge / salt-bridge tuning via the inequality-constraint solver branch
  python protopt.py --pdb complex.pdb --design-type charge_optimization \\
      --solver penalty_quadraticu --epsilon 1e-4

  # 7) Loop remodel: small blocks, hotter annealing
  python protopt.py --pdb loop.pdb --design-type loop_remodel \\
      --designable-residues A30-42 --block-size 2 --topk 3

  # 8) Equality-constraint solver branch (simplex normalisation as cons table)
  python protopt.py --pdb 1ABC.cif --designed-chain B --design-type constraint_solver \\
      --solver lagrange_augmentede --cycles 5

  # 9) Least-squares solver branch (objective gradient as residual system)
  python protopt.py --pdb 1ABC.pdb --design-type residual_solver --solver gauss_newton

  # 10) Long MCMC annealing with all-atom PDB output
  python protopt.py --pdb 2BEG.pdb --design-type mcmc_annealing \\
      --cycles 12 --temperature-start 2.0 --temperature-end 0.02 --seed 7

  # 11) JSON / YAML config overrides (CLI > --config > --design-type > DEFAULTS)
  python protopt.py --pdb 1ABC.cif --config cfg.yaml --design-type interface_binder --cycles 6
  python protopt.py --pdb 1ABC.pdb --config cfg.json --print-summary

  # 12) Explicit term weights (name=weight syntax) let the contact term drive
  #     mutations
  python protopt.py --pdb demo_complex.pdb --design-type full_redesign \\
      --objectives 'contact_energy=1.0,sequence_prior=0.05,composition=0.5' \\
      --cycles 4 --print-summary

Every optional flag defaults to None unless given explicitly; the effective
config is DEFAULTS <- --design-type preset <- --config file <- CLI flags.
"""

from __future__ import annotations

import json
import math
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import (Any, Callable, Dict, List, Optional, Sequence, Set, Tuple)

import numpy as np
import sympy as sp

import optimtool.unconstrain as _ot_unconstrain
import optimtool.constrain as _ot_constrain

try:  # pragma: no cover - yaml is optional
    import yaml as _yaml_mod
except Exception:  # pragma: no cover
    _yaml_mod = None

__all__ = [
    "read_structure", "read_pdb", "read_mmcif",
    "write_pdb", "write_ca_pdb", "write_structure",
    "Complex", "Chain", "Residue", "Atom",
    "DesignSpace", "CompositeObjective", "ObjectiveContext",
    "OptimtoolBackend", "available_solvers", "OptimResult",
    "DesignDriver", "load_config", "mutations_between",
    "contact_potential",
    "DESIGN_TYPES", "DESIGN_TYPE_EXAMPLES", "resolve_design_type",
    "design_type_examples", "CycleRecord",
]


# ===========================================================================
# Section 0 - utilities
# ===========================================================================

def ensure_dir(p) -> Path:
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p


def seeded_rng(seed: Optional[int]) -> np.random.Generator:
    return np.random.default_rng(seed if seed is not None else 0)


def mutations_between(a: str, b: str, resnums: Optional[Sequence[int]] = None,
                      chain: str = "") -> List[str]:
    """Diff two equal-length sequences into ``["A23V", "A40L", ...]``."""
    out: List[str] = []
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            rn = resnums[i] if resnums is not None else i + 1
            out.append(f"{chain}{rn}{x}->{y}")
    return out


# ===========================================================================
# Section 1 - alphabet + contact potential
# ===========================================================================

CANONICAL: Tuple[str, ...] = tuple("ACDEFGHIKLMNPQRSTVWY")
AA3TO1: Dict[str, str] = {
    "ALA": "A", "CYS": "C", "ASP": "D", "GLU": "E", "PHE": "F",
    "GLY": "G", "HIS": "H", "ILE": "I", "LYS": "K", "LEU": "L",
    "MET": "M", "ASN": "N", "PRO": "P", "GLN": "Q", "ARG": "R",
    "SER": "S", "THR": "T", "VAL": "V", "TRP": "W", "TYR": "Y",
}
AA1TO3: Dict[str, str] = {v: k for k, v in AA3TO1.items()}
AA_INDEX: Dict[str, int] = {aa: i for i, aa in enumerate(CANONICAL)}
N_AA: int = len(CANONICAL)

# Nucleic-acid letters are recognised so DNA/RNA chains parse cleanly; they are
# never designable by default (the kernel only relaxes the 20 AA logits).
DNA3TO1: Dict[str, str] = {"DA": "A", "DC": "C", "DG": "G", "DT": "T"}
RNA3TO1: Dict[str, str] = {"A": "A", "C": "C", "G": "G", "U": "U"}
NUCLEIC_3: Dict[str, str] = {**DNA3TO1, **RNA3TO1}

# Common non-polymer residue names (ligands / ions / solvents).
NONPOLYMER_NAMES: Set[str] = {
    "HOH", "WAT", "H2O", "SO4", "PO4", "CL", "NA", "K", "CA", "MG", "ZN",
    "MN", "FE", "CU", "NI", "CO", "CD", "HG", "BR", "IOD", "ACE", "NH2",
    "HEM", "NAD", "NAP", "FAD", "ATP", "ADP", "GTP", "GDP", "GMP", "AMP",
}

_HYDROPHOBIC = set("AILMFWVYCP")
_CHARGE = {"D": -1, "E": -1, "K": 1, "R": 1, "H": 1}


def contact_potential() -> np.ndarray:
    """Deterministic (20, 20) residue contact preference matrix (MJ-style surrogate)."""
    J = np.zeros((N_AA, N_AA), dtype=float)
    for i, a in enumerate(CANONICAL):
        for j, b in enumerate(CANONICAL):
            v = 0.0
            if a in _HYDROPHOBIC and b in _HYDROPHOBIC:
                v += 0.6
            qa, qb = _CHARGE.get(a, 0), _CHARGE.get(b, 0)
            if qa * qb < 0:
                v += 0.5
            elif qa * qb > 0:
                v -= 0.5
            if a == "G" or b == "G":
                v -= 0.2
            if a == "P" or b == "P":
                v -= 0.15
            J[i, j] = v
    return J


def onehot(aa: str) -> np.ndarray:
    v = np.zeros(N_AA, dtype=float)
    if aa in AA_INDEX:
        v[AA_INDEX[aa]] = 1.0
    return v


def onehot_sequence(seq: str) -> np.ndarray:
    return np.array([onehot(ch) for ch in seq], dtype=float)


# ===========================================================================
# Section 2 - generic structure model (all-atom, multi-type)
# ===========================================================================

@dataclass
class Atom:
    name: str
    coord: np.ndarray
    element: str = "C"
    serial: Optional[int] = None
    occupancy: float = 1.0
    bfactor: float = 0.0
    altloc: str = ""

    def copy(self) -> "Atom":
        return Atom(self.name, self.coord.copy(), self.element, self.serial,
                    self.occupancy, self.bfactor, self.altloc)


@dataclass
class Residue:
    """One residue / nucleotide / ligand instance.

    ``kind`` is one of ``protein`` / ``dna`` / ``rna`` / ``nucleic`` /
    ``ligand`` / ``ion`` / ``water`` / ``unknown``.  Only ``protein``
    residues participate in sequence design.
    """
    chain_id: str
    resnum: int
    aa: str
    resname: str = ""
    kind: str = "protein"
    icode: str = ""
    atoms: Dict[str, Atom] = field(default_factory=dict)

    @property
    def key(self) -> Tuple[str, int]:
        return (self.chain_id, self.resnum)

    @property
    def is_polymer(self) -> bool:
        return self.kind in ("protein", "dna", "rna", "nucleic")

    def coord(self, atom_name: str = "CA") -> Optional[np.ndarray]:
        """Return ``atom_name`` if present, else the first atom (any name)."""
        a = self.atoms.get(atom_name)
        if a is not None:
            return a.coord
        if self.atoms:
            return next(iter(self.atoms.values())).coord
        return None

    def copy(self) -> "Residue":
        return Residue(self.chain_id, self.resnum, self.aa, self.resname,
                       self.kind, self.icode,
                       {k: a.copy() for k, a in self.atoms.items()})


@dataclass
class Chain:
    chain_id: str
    residues: List[Residue] = field(default_factory=list)
    kind: str = "protein"          # dominant polymer type of the chain
    entity_id: Optional[str] = None
    description: str = ""

    @property
    def sequence(self) -> str:
        if self.kind == "protein":
            return "".join(r.aa if r.aa in AA_INDEX else "X" for r in self._iter_residues()
                           if r.kind == "protein")
        return "".join(r.aa for r in self._iter_residues() if r.is_polymer)

    def _iter_residues(self):
        prev = None
        for r in self.residues:
            # PDB files often attach HOH / ions to a protein chain record;
            # they are not residues of that polymer chain
            if prev is not None and r.kind in ("water", "ion") \
                    and prev.kind not in ("water", "ion"):
                continue
            yield r
            prev = r

    def residues_by_kind(self, kind: str) -> List[Residue]:
        return [r for r in self.residues if r.kind == kind]

    def set_sequence(self, seq: str) -> None:
        """Overwrite the one-letter codes of protein residues in place."""
        targets = [r for r in self._iter_residues() if r.kind == "protein"]
        if len(seq) != len(targets):
            # non-canonical protein residues ('X') are modelled as protein but
            # are not written by Chain.sequence; index over canonical-only
            targets = [r for r in targets if r.aa in AA_INDEX]
        if len(seq) != len(targets):
            raise ValueError(f"sequence length {len(seq)} != {len(targets)} protein residues")
        it = iter(seq)
        for r in self._iter_residues():
            if r.kind == "protein":
                if r.aa not in AA_INDEX:
                    continue  # keep non-canonical residue (e.g. X) as-is
                try:
                    r.aa = next(it)
                except StopIteration:
                    break
                if r.aa in AA1TO3:
                    r.resname = AA1TO3[r.aa]


@dataclass
class Complex:
    """A molecular assembly: any number of chains, any mixture of types."""
    chains: Dict[str, Chain] = field(default_factory=dict)
    designed_chain: str = "A"
    meta: Dict[str, Any] = field(default_factory=dict)

    # -- design-chain helpers ------------------------------------------------
    def set_designed_chain(self, chain_id: str) -> None:
        if chain_id not in self.chains:
            raise ValueError(f"chain {chain_id!r} absent; have {sorted(self.chains)}")
        self.designed_chain = chain_id

    @property
    def design_chain(self) -> Chain:
        return self.chains[self.designed_chain]

    def partner_residues(self) -> List[Residue]:
        """Protein residues on every chain except the designed one."""
        out: List[Residue] = []
        for cid, c in self.chains.items():
            if cid == self.designed_chain:
                continue
            out.extend(r for r in c.residues if r.kind == "protein")
        return out

    def with_sequence(self, seq: str, chain_id: Optional[str] = None) -> "Complex":
        """Deep copy whose ``chain_id`` (default designed) carries ``seq``."""
        cid = chain_id or self.designed_chain
        out = Complex({}, cid, dict(self.meta))
        for oc, c in self.chains.items():
            nc = Chain(c.chain_id, [r.copy() for r in c.residues], c.kind,
                       c.entity_id, c.description)
            out.chains[oc] = nc
        out.chains[cid].set_sequence(seq)
        return out

    def summary(self) -> Dict[str, Any]:
        counts: Dict[str, int] = {}
        for c in self.chains.values():
            for r in c.residues:
                counts[r.kind] = counts.get(r.kind, 0) + 1
        return dict(chains={cid: dict(kind=c.kind, n_res=len(c.residues),
                                      n_protein=len(c.residues_by_kind("protein")),
                                      seq=c.sequence[:40])
                            for cid, c in self.chains.items()},
                    designed_chain=self.designed_chain,
                    residue_counts=counts,
                    n_atoms=sum(len(r.atoms) for c in self.chains.values() for r in c.residues))


# ---- residue-type classification -----------------------------------------

def classify_residue(resname: str) -> str:
    rn = (resname or "").strip().upper()
    if not rn:
        return "unknown"
    if rn in AA3TO1:
        return "protein"
    if rn in NUCLEIC_3:
        return "dna" if rn in DNA3TO1 else "rna"
    if rn in NONPOLYMER_NAMES:
        return "water" if rn in ("HOH", "WAT", "H2O") else "ion" if len(rn) <= 3 else "ligand"
    # Heuristics for anything not in the tables.
    if len(rn) <= 2 and rn.isalpha():
        return "ion"
    if len(rn) > 3 and rn.isalpha():
        # Long names are usually modified residues; treat as protein if it maps.
        return "protein" if AA3TO1.get(rn[:3]) else "ligand"
    return "unknown"


def residue_code(resname: str, kind: str) -> str:
    rn = resname.strip().upper()
    if kind == "protein":
        return AA3TO1.get(rn, "X")
    if kind in ("dna", "rna", "nucleic"):
        return NUCLEIC_3.get(rn, "N")
    return rn or "X"


_CHAIN_RANGE_RE = re.compile(r"^([A-Za-z])([+-]?\d+)?(?:-([+-]?\d+))?$")
_NUM_RANGE_RE = re.compile(r"^([+-]?\d+)(?:-([+-]?\d+))?$")


def parse_residue_spec(spec: str, default_chain: str = "A") -> Set[Tuple[str, int]]:
    """Parse ``"A23,A40-55,B1-10"`` -> ``{(chain, resnum), ...}``.

    Bare numbers get ``default_chain``; a bare chain letter marks the whole
    chain with the sentinel ``(chain, -1)``.
    """
    out: Set[Tuple[str, int]] = set()
    if not spec:
        return out
    for token in str(spec).replace(" ", "").split(","):
        if not token:
            continue
        m = _CHAIN_RANGE_RE.match(token)
        if m:
            chain, s0, s1 = m.group(1), m.group(2), m.group(3)
            if s0 is None:
                out.add((chain, -1))
                continue
            a, b = int(s0), int(s1) if s1 else int(s0)
            if b < a:
                a, b = b, a
            for i in range(a, b + 1):
                out.add((chain, i))
            continue
        m = _NUM_RANGE_RE.match(token)
        if m:
            a = int(m.group(1))
            b = int(m.group(2)) if m.group(2) else a
            if b < a:
                a, b = b, a
            for i in range(a, b + 1):
                out.add((default_chain, i))
            continue
        raise ValueError(f"cannot parse residue spec token: {token!r}")
    return out


# ---- PDB -------------------------------------------------------------------

def _pdb_float(line: str, a: int, b: int) -> Optional[float]:
    try:
        return float(line[a:b])
    except (ValueError, IndexError):
        return None


def read_pdb(path: str, designed_chain: Optional[str] = None) -> Complex:
    """Read every ATOM/HETATM record into a :class:`Complex`.

    Keeps all atoms (not just CA), all chains, and classifies each residue
    as protein / dna / rna / ligand / ion / water / unknown.  ``designed_chain``
    defaults to the first *protein* chain rather than hard-coded "A".
    """
    cplx = Complex({}, "")
    chain_order: List[str] = []
    with open(path, "r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if not (line.startswith("ATOM  ") or line.startswith("HETATM")):
                continue
            atom_name = line[12:16].strip()
            resname = line[17:20].strip().upper()
            cid = line[21:22].strip() or "A"
            icode = line[26:27].strip()
            try:
                resnum = int(line[22:26])
            except ValueError:
                continue
            xyz = np.array([_pdb_float(line, 30, 38) or 0.0,
                            _pdb_float(line, 38, 46) or 0.0,
                            _pdb_float(line, 46, 54) or 0.0], dtype=float)
            element = line[76:78].strip() or (re.sub(r"\d", "", atom_name)[:1] or "C")
            altloc = line[16:17].strip()
            try:
                serial = int(line[6:11])
            except ValueError:
                serial = None
            occ = _pdb_float(line, 54, 60) or 1.0
            bf = _pdb_float(line, 60, 66) or 0.0

            chain = cplx.chains.get(cid)
            if chain is None:
                chain = Chain(cid, [], "protein")
                cplx.chains[cid] = chain
                chain_order.append(cid)
            residue = next((r for r in chain.residues
                            if r.resnum == resnum and r.icode == icode), None)
            if residue is None:
                kind = classify_residue(resname)
                residue = Residue(cid, resnum, residue_code(resname, kind),
                                  resname=resname, kind=kind, icode=icode)
                chain.residues.append(residue)
            # Keep the first altloc only - simpler and deterministic.
            if atom_name not in residue.atoms:
                residue.atoms[atom_name] = Atom(atom_name, xyz, element,
                                                serial, occ, bf, altloc)

    if not cplx.chains:
        raise ValueError(f"no ATOM/HETATM records found in {path}")

    # Chain kind = dominant polymer kind of its residues.
    for cid, c in cplx.chains.items():
        kinds = [r.kind for r in c.residues if r.is_polymer]
        if kinds:
            primary = max(set(kinds), key=kinds.count)
            c.kind = primary if primary in ("dna", "rna") else "protein"
        else:
            c.kind = "nonpolymer"
        c.residues.sort(key=lambda r: (r.resnum, r.icode))

    # Designed chain: explicit > first protein chain > first chain.
    if designed_chain:
        cplx.set_designed_chain(designed_chain)
    else:
        prot = [cid for cid in chain_order if cplx.chains[cid].kind == "protein"]
        cplx.designed_chain = (prot or chain_order)[0]
    if cplx.designed_chain not in cplx.chains:
        raise ValueError(f"designed chain {cplx.designed_chain!r} absent from {path}")
    cplx.meta["source"] = str(path)
    cplx.meta["n_chains"] = len(cplx.chains)
    return cplx


# ---- mmCIF -----------------------------------------------------------------

def _split_cif_tokens(line: str) -> List[str]:
    """Split a mmCIF data line honouring quotes (whitespace separated)."""
    out: List[str] = []
    cur: List[str] = []
    quote: Optional[str] = None
    for ch in line:
        if ch in ("'", '"'):
            if quote == ch:
                quote = None
            elif quote is None:
                quote = ch
            else:
                cur.append(ch)
            continue
        if quote is None and ch.isspace():
            if cur:
                out.append("".join(cur))
                cur = []
            continue
        cur.append(ch)
    if cur:
        out.append("".join(cur))
    return out


def read_mmcif(path: str, designed_chain: Optional[str] = None) -> Complex:
    """Minimal mmCIF reader: ``atom_site`` category, all atoms kept."""
    cplx = Complex({}, "")
    rows: List[Dict[str, str]] = []
    with open(path, "r", encoding="utf-8", errors="ignore") as fh:
        loop = False
        header: List[str] = []
        for raw in fh:
            line = raw.strip()
            if line.startswith("loop_"):
                loop = True
                header = []
                continue
            if line.startswith("_"):
                if loop:
                    header.append(line[1:])
                continue
            if not loop or not header:
                continue
            if line.startswith("#"):
                loop = False
                continue
            parts = _split_cif_tokens(line)
            if len(parts) < len(header):
                continue
            rows.append(dict(zip(header, parts)))

    want = {
        "atom_site.label_atom_id": "atom", "atom_site.auth_atom_id": "atom_auth",
        "atom_site.label_comp_id": "comp", "atom_site.label_asym_id": "asym",
        "atom_site.auth_asym_id": "auth", "atom_site.label_seq_id": "seq",
        "atom_site.auth_seq_id": "authseq", "atom_site.pdbx_PDB_ins_code": "icode",
        "atom_site.Cartn_x": "x", "atom_site.Cartn_y": "y", "atom_site.Cartn_z": "z",
        "atom_site.type_symbol": "elem", "atom_site.label_entity_id": "entity",
        "atom_site.pdbx_formal_charge": "charge",
        "atom_site.occupancy": "occ", "atom_site.B_iso_or_equiv": "bfac",
    }
    order: List[str] = []
    for row in rows:
        g = {short: (row.get(k) or "").strip().strip('"') for k, short in want.items()}
        name = g.get("atom_auth") or g.get("atom") or ""
        comp = (g.get("comp") or "").upper()
        cid = g.get("auth") or g.get("asym") or "A"
        try:
            resnum = int(float(g.get("authseq") or g.get("seq") or 0))
        except ValueError:
            continue
        try:
            xyz = np.array([float(g.get("x") or 0), float(g.get("y") or 0),
                            float(g.get("z") or 0)], dtype=float)
        except ValueError:
            continue
        elem = g.get("elem") or re.sub(r"\d", "", name)[:1] or "C"
        icode = "" if g.get("icode") in ("", "?", ".") else g["icode"]

        chain = cplx.chains.get(cid)
        if chain is None:
            chain = Chain(cid, [], "protein", entity_id=g.get("entity") or None)
            cplx.chains[cid] = chain
            order.append(cid)
        residue = next((r for r in chain.residues
                        if r.resnum == resnum and r.icode == icode), None)
        if residue is None:
            kind = classify_residue(comp)
            residue = Residue(cid, resnum, residue_code(comp, kind),
                              resname=comp, kind=kind, icode=icode)
            chain.residues.append(residue)
        if name and name not in residue.atoms:
            try:
                occ = float(g.get("occ") or 1.0)
            except ValueError:
                occ = 1.0
            try:
                bf = float(g.get("bfac") or 0.0)
            except ValueError:
                bf = 0.0
            residue.atoms[name] = Atom(name, xyz, elem, None, occ, bf)

    if not cplx.chains:
        raise ValueError(f"no atom_site records parsed from {path}")
    for cid, c in cplx.chains.items():
        kinds = [r.kind for r in c.residues if r.is_polymer]
        c.kind = max(set(kinds), key=kinds.count) if kinds else "nonpolymer"
        c.residues.sort(key=lambda r: (r.resnum, r.icode))
    if designed_chain:
        cplx.set_designed_chain(designed_chain)
    else:
        prot = [cid for cid in order if cplx.chains[cid].kind == "protein"]
        cplx.designed_chain = (prot or order)[0]
    cplx.meta["source"] = str(path)
    return cplx


def read_structure(path: str, designed_chain: Optional[str] = None) -> Complex:
    """Dispatch on suffix: ``.cif``/``.mmcif`` -> mmCIF, otherwise PDB."""
    low = path.lower()
    if low.endswith((".cif", ".mmcif")):
        return read_mmcif(path, designed_chain)
    return read_pdb(path, designed_chain)


# ---- writers ---------------------------------------------------------------

def _iter_atom_lines(cplx: Complex):
    serial = 1
    for _cid, chain in cplx.chains.items():
        for r in chain.residues:
            for an, a in r.atoms.items():
                yield ("ATOM" if r.kind == "protein" else "HETATM", serial, an,
                       r.resname or r.aa, r.chain_id, r.resnum, r.icode, a.coord, a.element)
                serial += 1


def write_pdb(cplx: Complex, path) -> None:
    """Write a PDB containing every stored atom."""
    lines: List[str] = []
    for kind, serial, name, resname, cid, resnum, icode, xyz, elem in _iter_atom_lines(cplx):
        rn = (resname or "UNK")[:3].upper()
        lines.append(
            f"{kind:<6}{serial:5d} {name:<4.4}{'':1}{rn:>3} {cid:1}{resnum:4d}{icode:1}   "
            f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}{1.0:6.2f}{0.0:6.2f}          {elem:>2}"
        )
        serial += 1
    lines.append("END")
    p = Path(path)
    ensure_dir(p.parent)
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_ca_pdb(cplx: Complex, path) -> None:
    """Write a CA-only (polymer) PDB - compact hand-off format for predictors."""
    lines: List[str] = []
    serial = 1
    for _cid, chain in cplx.chains.items():
        for r in chain.residues:
            if not r.is_polymer:
                continue
            xyz = r.coord("CA")
            if xyz is None:
                continue
            rn = AA1TO3.get(r.aa, (r.resname or "UNK")[:3])
            lines.append("ATOM  %5d  CA  %-3s %s%4d    %8.3f%8.3f%8.3f  1.00  0.00           C"
                         % (serial, rn, r.chain_id, r.resnum, xyz[0], xyz[1], xyz[2]))
            serial += 1
    lines.append("END")
    p = Path(path)
    ensure_dir(p.parent)
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_structure(cplx: Complex, path, ca_only: bool = False) -> None:
    """Write PDB (suffix ``.cif``/``.mmcif`` is accepted but mapped to PDB
    until a full mmCIF writer is needed)."""
    if ca_only:
        write_ca_pdb(cplx, path)
    else:
        write_pdb(cplx, path)


def interface_contact_weights(cplx: Complex, design_residues: List[Residue],
                              cutoff: float = 12.0, sigma: float = 6.0,
                              atom: str = "CA") -> Tuple[np.ndarray, List[Residue]]:
    """Gaussian contact weights W[i, j] = exp(-(d_ij/sigma)^2) for d < cutoff.

    Protein partner residues come from ``partner_residues``.
    """
    partners = cplx.partner_residues()
    W = np.zeros((len(design_residues), len(partners)), dtype=float)
    for i, r in enumerate(design_residues):
        ci = r.coord(atom)
        if ci is None:
            ci = r.coord()
        if ci is None:
            continue
        for j, p in enumerate(partners):
            cj = p.coord(atom)
            if cj is None:
                cj = p.coord()
            if cj is None:
                continue
            d = float(np.linalg.norm(ci - cj))
            if d < cutoff:
                W[i, j] = float(np.exp(-((d / sigma) ** 2)))
    return W, partners


# ===========================================================================
# Section 3 - DesignSpace
# ===========================================================================

@dataclass
class DesignSpace:
    """Which residues may change, and their continuous logit relaxation.

    Only protein residues are designable; DNA/RNA/ligand/ion residues stay
    fixed and act purely as context for the objectives.
    """
    cplx: Complex
    positions: List[int]
    fixed_mask: np.ndarray
    omissions: Dict[int, Set[str]] = field(default_factory=dict)
    prior: Optional[np.ndarray] = None
    contact_weights: Optional[np.ndarray] = None
    partners: List[Residue] = field(default_factory=list)
    logits: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        n = len(self.positions)
        if self.prior is None:
            self.prior = np.zeros((n, N_AA), dtype=float)
        if self.logits is None:
            self.logits = self.onehot_logits()
        self.fixed_mask = np.asarray(self.fixed_mask, dtype=bool)

    @classmethod
    def from_config(cls, cplx: Complex, fixed_residues: str = "",
                    designable_residues: str = "", omit_amino_acids: str = "",
                    per_residue_omissions: Optional[Dict[str, str]] = None) -> "DesignSpace":
        chain = cplx.design_chain
        allowed = parse_residue_spec(designable_residues, cplx.designed_chain)
        fixed_keys = parse_residue_spec(fixed_residues, cplx.designed_chain)
        whole = {k[0] for k in allowed if k[1] == -1}
        fixed_chains = {k[0] for k in fixed_keys if k[1] == -1}

        positions: List[int] = []
        fixed: List[bool] = []
        for idx, r in enumerate(chain.residues):
            if r.kind != "protein" or r.aa not in AA_INDEX:
                continue  # nucleic / ligand / unknown residues are never designable
            if allowed and (r.key not in allowed and r.chain_id not in whole):
                continue
            positions.append(idx)
            fixed.append((r.key in fixed_keys) or (r.chain_id in fixed_chains))

        glob = set(omit_amino_acids.upper()) & set(CANONICAL)
        omissions: Dict[int, Set[str]] = {}
        for i, idx in enumerate(positions):
            ex = set(glob)
            if per_residue_omissions:
                for key, aas in per_residue_omissions.items():
                    if parse_residue_spec(key, cplx.designed_chain) & {chain.residues[idx].key}:
                        ex |= set(str(aas).upper()) & set(CANONICAL)
            if ex:
                omissions[i] = ex

        design_residues = [chain.residues[i] for i in positions]
        W, partners = interface_contact_weights(cplx, design_residues)
        prior = np.zeros((len(positions), N_AA), dtype=float)
        for i, r in enumerate(design_residues):
            if r.aa in AA_INDEX:
                prior[i, AA_INDEX[r.aa]] = 1.0
        return cls(cplx=cplx, positions=positions, fixed_mask=np.array(fixed, dtype=bool),
                   omissions=omissions, prior=prior, contact_weights=W, partners=partners)

    # -- properties ----------------------------------------------------------
    @property
    def n_positions(self) -> int:
        return len(self.positions)

    @property
    def designable(self) -> np.ndarray:
        return ~self.fixed_mask

    def designable_indices(self) -> List[int]:
        return [i for i in range(self.n_positions) if not self.fixed_mask[i]]

    def sequence(self) -> str:
        # MUST match Chain.sequence() (canonical protein residues only), so
        # that candidate strings from propose/router fit apply_sequence
        cplx = self.cplx
        return "".join(cplx.design_chain.residues[i].aa for i in self.positions)

    def select(self, chain_sequence: str) -> str:
        """Pick the design positions out of a full chain sequence string.

        ``positions`` holds indices into ``chain.residues``; ``view`` is the
        canonical-protein view used by :meth:`Chain.sequence`.  Map each
        position to its rank in that view instead of slicing from the head,
        so a designable window in the middle of a chain stays correct.
        """
        view = [i for i, r in enumerate(self.cplx.design_chain.residues)
                if r.kind == "protein" and r.aa in AA_INDEX]
        rank = {p: k for k, p in enumerate(view)}
        return "".join(chain_sequence[rank[p]] for p in self.positions
                       if p in rank and rank[p] < len(chain_sequence))

    def expand(self, candidate: str) -> str:
        """Embed a design-window candidate into the full chain sequence.

        ``Complex.with_sequence`` / ``Chain.set_sequence`` expect a full-chain
        string, whereas the driver only carries the (possibly much shorter)
        designable window.  Map through the canonical-protein view to splice it
        back in without touching fixed / non-canonical residues.
        """
        if len(candidate) != len(self.positions):
            raise ValueError(
                f"sequence length {len(candidate)} != {len(self.positions)} design positions")
        # Chain.sequence already excludes HETATM entries attached to the chain
        chars = list(self.cplx.design_chain.sequence)
        view = [i for i, r in enumerate(self.cplx.design_chain.residues)
                if r.kind == "protein" and r.aa in AA_INDEX]
        rank = {p: k for k, p in enumerate(view)}
        for k, p in enumerate(self.positions):
            if p in rank and rank[p] < len(chars):
                chars[rank[p]] = candidate[k]
        return "".join(chars)

    def apply_sequence(self, seq: str) -> None:
        """Overwrite the design positions (in order) with a candidate sequence."""
        chain = self.cplx.design_chain
        if len(seq) != len(self.positions):
            raise ValueError(
                f"sequence length {len(seq)} != {len(self.positions)} designable residues")
        bad = sorted({c for c in seq if c not in AA_INDEX})
        if bad:
            raise ValueError(f"non-canonical amino acid(s) in sequence: {bad}")
        # seq is positional over self.positions, NOT indexed by chain.residues
        for k, p in enumerate(self.positions):
            r = chain.residues[p]
            r.aa = seq[k]
            r.resname = AA1TO3.get(seq[k], "UNK")
        self.logits = self.onehot_logits()

    def onehot_logits(self, scale: float = 1.0) -> np.ndarray:
        return scale * onehot_sequence(self.sequence())

    def partner_onehots(self) -> np.ndarray:
        return np.array([onehot(p.aa) if p.aa in AA_INDEX else np.zeros(N_AA)
                         for p in self.partners], dtype=float)

    # -- symbolic helpers ----------------------------------------------------
    def symbol_map(self, active: Sequence[int]) -> Tuple[Dict[Tuple[int, int], sp.Symbol], List[sp.Symbol]]:
        syms: Dict[Tuple[int, int], sp.Symbol] = {}
        args: List[sp.Symbol] = []
        for i in active:
            for a in range(N_AA):
                s = sp.Symbol(f"z_{i}_{a}", real=True)
                syms[(i, a)] = s
                args.append(s)
        return syms, args

    def initial_point(self, active: Sequence[int]) -> np.ndarray:
        assert self.logits is not None
        return np.array([self.logits[i, a] for i in active for a in range(N_AA)], dtype=float)

    def with_logits(self, active: Sequence[int], x: np.ndarray) -> np.ndarray:
        assert self.logits is not None
        z = self.logits.copy()
        for k, i in enumerate(active):
            z[i, :] = x[k * N_AA:(k + 1) * N_AA]
        return z


# ===========================================================================
# Section 4 - sympy objectives
# ===========================================================================

@dataclass
class ObjectiveContext:
    space: DesignSpace
    active: List[int]
    symbols: Dict[Tuple[int, int], sp.Symbol]
    args: List[sp.Symbol]
    x0: np.ndarray

    def z(self, i: int, a: int) -> sp.Expr:
        s = self.symbols.get((i, a))
        if s is not None:
            return s
        assert self.space.logits is not None
        return sp.Float(self.space.logits[i, a])


class ObjectiveTerm:
    name = "term"

    def __init__(self, weight: float = 1.0):
        self.weight = float(weight)

    def build(self, ctx: ObjectiveContext) -> sp.Expr:
        raise NotImplementedError


class ContactEnergyLoss(ObjectiveTerm):
    """E = sum_{i,a} z[i,a] * sum_j W[i,j] <oh(j), J[a]>.  Linear in logits."""
    name = "contact_energy"

    def build(self, ctx: ObjectiveContext) -> sp.Expr:
        s = ctx.space
        if s.contact_weights is None or not len(s.partners):
            return sp.Float(0)
        J = contact_potential()
        P = s.partner_onehots()
        g = s.contact_weights @ P @ J.T
        expr = sp.Float(0)
        for i in ctx.active:
            for a in range(N_AA):
                expr += sp.Float(g[i, a]) * ctx.z(i, a)
        return expr


class SequencePriorPenalty(ObjectiveTerm):
    """Squared deviation from the per-position amino-acid prior."""
    name = "sequence_prior"

    def build(self, ctx: ObjectiveContext) -> sp.Expr:
        s = ctx.space
        assert s.prior is not None
        expr = sp.Float(0)
        for i in ctx.active:
            for a in range(N_AA):
                expr += (ctx.z(i, a) - sp.Float(s.prior[i, a])) ** 2
        return expr


class ExclusionPenalty(ObjectiveTerm):
    name = "exclusion"

    def build(self, ctx: ObjectiveContext) -> sp.Expr:
        expr = sp.Float(0)
        for i in ctx.active:
            for aa in ctx.space.omissions.get(i, set()):
                if aa in AA_INDEX:
                    expr += ctx.z(i, AA_INDEX[aa]) ** 2
        return expr


class MotifConsistencyLoss(ObjectiveTerm):
    """Freeze functional-motif residues in the relaxation."""
    name = "motif_consistency"

    def build(self, ctx: ObjectiveContext) -> sp.Expr:
        s = ctx.space
        assert s.logits is not None
        expr = sp.Float(0)
        for i in ctx.active:
            if s.fixed_mask[i]:
                for a in range(N_AA):
                    expr += (ctx.z(i, a) - sp.Float(s.logits[i, a])) ** 2
        return expr


class CompositionPenalty(ObjectiveTerm):
    """Soft constraint on global amino-acid composition."""
    name = "composition"

    def __init__(self, weight: float = 1.0, target: Optional[Dict[str, float]] = None):
        super().__init__(weight)
        self.target = target or {}

    def build(self, ctx: ObjectiveContext) -> sp.Expr:
        if not self.target:
            return sp.Float(0)
        tgt = {AA_INDEX[k]: float(v) for k, v in self.target.items() if k in AA_INDEX}
        if not tgt:
            return sp.Float(0)
        n = max(1, len(ctx.active))
        expr = sp.Float(0)
        for a, frac in tgt.items():
            total = sum(ctx.z(i, a) for i in ctx.active)
            expr += (total - sp.Float(frac * n)) ** 2
        return expr

TERM_REGISTRY: Dict[str, Callable[..., ObjectiveTerm]] = {
    "contact_energy": lambda w=1.0, **k: ContactEnergyLoss(w),
    "sequence_prior": lambda w=1.0, **k: SequencePriorPenalty(w),
    "exclusion": lambda w=1.0, **k: ExclusionPenalty(w),
    "motif_consistency": lambda w=1.0, **k: MotifConsistencyLoss(w),
    "composition": lambda w=1.0, **k: CompositionPenalty(w, k.get("target")),
}


class CompositeObjective:
    """Weighted sum of sympy terms over the continuous relaxation."""

    def __init__(self, terms: Optional[Dict[str, float] | List[str]] = None,
                 weights: Optional[Dict[str, float]] = None,
                 term_kwargs: Optional[Dict[str, Dict]] = None):
        if terms is None:
            terms = {"contact_energy": 1.0, "sequence_prior": 0.35}
        if isinstance(terms, list):
            terms = {t: float((weights or {}).get(t, 1.0)) for t in terms}
        self.weights = {k: float(v) for k, v in terms.items()}
        self.term_kwargs = term_kwargs or {}
        self.terms: List[ObjectiveTerm] = []
        for name, w in self.weights.items():
            if name not in TERM_REGISTRY:
                raise ValueError(f"unknown objective term: {name}")
            self.terms.append(TERM_REGISTRY[name](w, **self.term_kwargs.get(name, {})))

    def context(self, space: DesignSpace, active: Sequence[int]) -> ObjectiveContext:
        syms, args = space.symbol_map(active)
        return ObjectiveContext(space=space, active=list(active), symbols=syms,
                                args=args, x0=space.initial_point(active))

    def build(self, ctx: ObjectiveContext) -> sp.Expr:
        expr = sp.Float(0)
        for t in self.terms:
            expr = expr + sp.Float(t.weight) * t.build(ctx)
        return sp.expand(expr)


# ===========================================================================
# Section 5 - optimtool backend
# ===========================================================================

class OptimtoolTimeout(Exception):
    """Raised internally when a solver exceeds the wall-clock budget."""


@dataclass
class OptimResult:
    x: np.ndarray
    iterations: int
    f_values: List[float] = field(default_factory=list)
    method: str = ""
    kind: str = "scalar"
    timed_out: bool = False
    elapsed: float = 0.0

    @property
    def initial_loss(self) -> float:
        return float(self.f_values[0]) if self.f_values else float("nan")

    @property
    def final_loss(self) -> float:
        return float(self.f_values[-1]) if self.f_values else float("nan")

    @property
    def improvement(self) -> float:
        return self.initial_loss - self.final_loss

    def as_dict(self) -> Dict[str, object]:
        return dict(method=self.method, kind=self.kind, iterations=self.iterations,
                    initial_loss=self.initial_loss, final_loss=self.final_loss,
                    improvement=self.improvement, timed_out=self.timed_out,
                    elapsed=round(self.elapsed, 4))


SOLVERS: Dict[str, Tuple[Callable, str]] = {
    "steepest": (_ot_unconstrain.gradient_descent.steepest, "scalar"),
    "barzilar_borwein": (_ot_unconstrain.gradient_descent.barzilar_borwein, "scalar"),
    "bfgs": (_ot_unconstrain.newton_quasi.bfgs, "scalar"),
    "dfp": (_ot_unconstrain.newton_quasi.dfp, "scalar"),
    "L_BFGS": (_ot_unconstrain.newton_quasi.L_BFGS, "scalar"),
    "newton": (_ot_unconstrain.newton.modified, "scalar"),
    "newton_cg": (_ot_unconstrain.newton.CG, "scalar"),
    "trust_region": (_ot_unconstrain.trust_region.steihaug_CG, "scalar"),
    "gauss_newton": (_ot_unconstrain.nonlinear_least_square.gauss_newton, "residual"),
    "levenberg_marquardt": (_ot_unconstrain.nonlinear_least_square.levenberg_marquardt, "residual"),
    "penalty_quadraticu": (_ot_constrain.unequal.penalty_quadraticu, "constraint_unequal"),
    "lagrange_augmentedu": (_ot_constrain.unequal.lagrange_augmentedu, "constraint_unequal"),
    "penalty_quadratice": (_ot_constrain.equal.penalty_quadratice, "constraint_equal"),
    "lagrange_augmentede": (_ot_constrain.equal.lagrange_augmentede, "constraint_equal"),
}


def available_solvers() -> List[str]:
    return sorted(SOLVERS)


class OptimtoolBackend:
    """Thin wrapper around optimtool solvers: normalises returns, adds a timeout."""

    def __init__(self, solver: str = "barzilar_borwein", epsilon: float = 1e-10, timeout: float = 200.0):
        if solver not in SOLVERS:
            raise ValueError(f"unknown solver {solver!r}; choose from {available_solvers()}")
        self.solver = solver
        self.fn, self.kind = SOLVERS[solver]
        self.epsilon = float(epsilon)
        self.timeout = float(timeout)

    # -- return normalisation ------------------------------------------------
    @staticmethod
    def _normalise(out, x0: np.ndarray) -> Tuple[np.ndarray, int, List[float]]:
        """optimtool kernels return ``(x, k[, f_hist])``; never flatten the tuple."""
        hist: List[float] = []
        k = 0
        if isinstance(out, (tuple, list)):
            raw = out[0]
            if len(out) > 1:
                try:
                    k = int(out[1])
                except (TypeError, ValueError):
                    k = 0
            if len(out) > 2 and out[2] is not None:
                try:
                    hist = [float(v) for v in out[2]]
                except (TypeError, ValueError):
                    hist = []
        else:
            raw = out
        try:
            x = np.asarray(raw, dtype=float).reshape(-1)
        except (TypeError, ValueError):
            x = np.asarray(x0, dtype=float).reshape(-1)
        if x.size != x0.size:           # guard against malformed kernel output
            x = np.asarray(x0, dtype=float).reshape(-1)
        return x, k, hist

    def _solver_kwargs(self) -> Dict[str, object]:
        # The inner wolfe/newton loops of residual & constrained solvers stall
        # at 1e-10; 1e-4 keeps them stable without losing design accuracy.
        eps = self.epsilon if self.kind == "scalar" else max(self.epsilon, 1e-4)
        kw: Dict[str, object] = dict(draw=False, output_f=True, epsilon=eps)
        if self.kind.startswith("constraint"):
            # Symbolic Newton on the full 20*N logit block is prohibitively
            # slow; the gradient-descent kernel keeps the constrained branch
            # usable while still driving the simplex constraints.
            kw["method"] = "gradient_descent"
        if self.solver == "lagrange_augmentedu":
            # Its multiplier updates rebuild a large symbolic Lagrangian each
            # step; a looser stationarity tolerance keeps it within budget.
            kw.update(eta=0.5, epsilon=max(eps, 1e-2), p=1.5)
        return kw

    def _finish(self, expr, args, x0, out, t0, timed_out) -> OptimResult:
        x, k, hist = self._normalise(out, x0)
        f = sp.lambdify(list(args), expr, "numpy")
        try:
            fvals = hist if (hist and self.kind == "scalar") else [float(f(*x0))]
        except (TypeError, ValueError):
            fvals = []
        try:
            fx = float(f(*x))
            if not fvals or abs(fvals[-1] - fx) > 1e-12:
                fvals.append(fx)
        except Exception:
            pass
        elapsed = time.time() - t0
        return OptimResult(x=x, iterations=k or max(0, len(fvals) - 1),
                           f_values=fvals, method=self.solver, kind=self.kind,
                           timed_out=timed_out or (self.timeout > 0 and elapsed > self.timeout),
                           elapsed=elapsed)

    def minimize(self, expr: sp.Expr, args: Sequence[sp.Symbol],
                 x0: np.ndarray) -> OptimResult:
        """Scalar path: minimise ``expr`` directly with the selected kernel."""
        x0 = np.asarray(x0, dtype=float).reshape(-1)
        t0 = time.time()
        timed_out = False
        try:
            # optimtool's p2t() wants a plain list/tuple for x_0
            out = self._call([expr, list(args), x0.tolist()], self._solver_kwargs())
        except OptimtoolTimeout:
            out, timed_out = (x0.tolist(), 0), True
        except Exception:
            out = (x0.tolist(), 0)
        return self._finish(expr, args, x0, out, t0, timed_out)

    def _call(self, pos, kwargs):
        """Run the kernel in a daemon thread guarded by a wall-clock deadline.

        Kernels are called with verbose=False/draw=False, so no stdout capture
        is needed here: redirect_stdout() inside a thread would replace the
        process-wide sys.stdout and silently swallow the driver's own output.
        """
        import threading

        def _run():
            return self.fn(*pos, **kwargs)

        if not self.timeout or self.timeout <= 0:
            return _run()
        box: Dict[str, object] = {}

        def target():
            try:
                box["x"] = _run()
            except Exception as exc:
                box["err"] = exc

        th = threading.Thread(target=target, daemon=True)
        th.start()
        th.join(self.timeout)
        if th.is_alive():
            raise OptimtoolTimeout("solver exceeded wall-clock budget")
        if "err" in box:
            raise box["err"]
        return box.get("x", pos[2])

    def _constraints(self, ctx: ObjectiveContext) -> sp.Matrix:
        """Per-position simplex consistency, expressed in optimtool's sign
        convention: inequality cons <= 0, equality cons == 0."""
        rows = []
        for i in ctx.active:
            total = sum(ctx.symbols[(i, a)] for a in range(N_AA)) - 1
            if self.kind == "constraint_unequal":
                rows.extend([total, -total])       # sum(z) <= 1 and >= 1
            else:
                rows.append(total)                 # sum(z) == 1
        return sp.Matrix(rows)

    def minimize_objective(self, objective: CompositeObjective,
                           ctx: ObjectiveContext) -> OptimResult:
        """Route the symbolic objective through whichever optimtool family the
        selected solver belongs to (scalar / residual / equality / inequality).
        """
        expr = objective.build(ctx)
        if self.kind == "scalar":
            return self.minimize(expr, ctx.args, ctx.x0)

        args = list(ctx.args)
        x0 = np.asarray(ctx.x0, dtype=float).reshape(-1)
        if self.kind == "residual":
            # Stationarity of the relaxation as a nonlinear least-squares
            # system: driving the gradient residual to zero reaches the optimum
            # of the (linear + quadratic) design objective.
            R = sp.Matrix([expr]).jacobian(sp.Matrix(args)).T
            pos = [R, args, x0.tolist()]
        else:
            pos = [expr, args, self._constraints(ctx), x0.tolist()]

        t0 = time.time()
        timed_out = False
        try:
            out = self._call(pos, self._solver_kwargs())
        except OptimtoolTimeout:
            out, timed_out = (x0.tolist(), 0), True
        except Exception:
            out = (x0.tolist(), 0)
        return self._finish(expr, args, x0, out, t0, timed_out)


# ===========================================================================
# Section 6 - GradMCMC branch
# ===========================================================================

def metropolis_accept(delta: float, temperature: float, rng) -> bool:
    if delta <= 0:
        return True
    if temperature <= 0:
        return False
    return float(rng.random()) < float(math.exp(-delta / max(temperature, 1e-9)))


def geometric_annealing(t0: float, tend: float, cycle: int, total: int) -> float:
    if total <= 1:
        return float(tend)
    frac = min(1.0, max(0.0, cycle / (total - 1)))
    return float(t0 * (tend / max(t0, 1e-9)) ** frac)


class GradMCMCBranch:
    """Gradient-guided discrete mutation via the sympy/optimtool relaxation."""

    name = "grad_mcmc"

    def __init__(self, backend: OptimtoolBackend, objective: CompositeObjective,
                 block_size: int = 4, grad_steps: int = 5, topk: int = 2):
        self.backend = backend
        self.objective = objective
        self.block_size = int(block_size)
        self.grad_steps = int(grad_steps)
        self.topk = int(topk)

    def propose(self, space: DesignSpace, temperature: float, rng
                ) -> Tuple[str, List[Dict], List[Dict]]:
        designable = space.designable_indices()
        if not designable:
            return space.sequence(), [], []
        rng.shuffle(designable)
        block = designable[:self.block_size]
        ctx = self.objective.context(space, block)
        proposals: List[Dict] = []
        optim: List[Dict] = []
        seq = list(space.sequence())
        cur_loss = _seq_loss(space, self.objective, block)
        best_seq = "".join(seq)
        best_loss = cur_loss
        for _ in range(max(1, self.grad_steps)):
            res = self.backend.minimize_objective(self.objective, ctx)
            optim.append(res.as_dict())
            z = space.with_logits(block, res.x)
            mutated = False
            for i in block:
                order = sorted(range(N_AA), key=lambda a: -z[i, a])
                # seq is positional over space.positions; block holds those
                # same positional indices (not indices into chain.residues)
                new_aa = seq[i]
                for a in order[:self.topk]:
                    if CANONICAL[a] not in space.omissions.get(i, set()):
                        new_aa = CANONICAL[a]
                        break
                if new_aa != seq[i]:
                    seq[i] = new_aa
                    mutated = True
            cand = "".join(seq)
            space.apply_sequence(cand)
            new_loss = _seq_loss(space, self.objective, block)
            delta = new_loss - cur_loss
            if metropolis_accept(delta, temperature, rng):
                cur_loss = new_loss
                ctx = self.objective.context(space, block)
                proposals.append(dict(sequence=cand, loss=new_loss, delta=delta, accepted=True))
                if new_loss < best_loss:
                    best_seq, best_loss = cand, new_loss
            else:
                proposals.append(dict(sequence=cand, loss=new_loss, delta=delta, accepted=False))
                seq = list(best_seq)
                space.apply_sequence(best_seq)
                ctx = self.objective.context(space, block)
                if not mutated:
                    break
        space.apply_sequence(best_seq)
        return best_seq, proposals, optim


def _seq_loss(space: DesignSpace, objective: CompositeObjective, block: Sequence[int]) -> float:
    ctx = objective.context(space, block)
    expr = objective.build(ctx)
    f = sp.lambdify(ctx.args, expr, "numpy")
    try:
        return float(f(*ctx.x0))
    except Exception:
        return float("inf")


# ===========================================================================
# Section 7 - driver + configuration
# ===========================================================================

DEFAULTS: Dict[str, object] = {
    "cycles": 6,
    "solver": "barzilar_borwein",
    "epsilon": 1e-10,
    "timeout": 200.0,
    "block_size": 4,
    "grad_steps": 3,
    "topk": 2,
    "fixed_residues": "",
    "designable_residues": "",
    "omit_amino_acids": "",
    "per_residue_omissions": None,
    "objectives": {"contact_energy": 1.0, "sequence_prior": 0.35},
    "objective_term_kwargs": {},
    "design_type": "full_redesign",
    "temperature_start": 1.0,
    "temperature_end": 0.1,
    "seed": 42,
    "output_dir": "outputs/protopt",
}


# ---------------------------------------------------------------------------
# Protein-design optimization types (each is a named config preset).
# The CLI examples below are written in command-line form so that
# `python protopt.py --list-design-types` doubles as the example catalogue.
# ---------------------------------------------------------------------------

DESIGN_TYPES: Dict[str, Dict[str, object]] = {
    "full_redesign": dict(
        description="Whole-chain redesign: contact energy drives mutations, "
                    "a light sequence prior keeps them conservative",
        objectives={"contact_energy": 1.0, "sequence_prior": 0.1},
        solver="barzilar_borwein", cycles=6, block_size=4, grad_steps=3),
    "interface_binder": dict(
        description="Interface-focused binder design: strong contact term, "
                    "motif frozen, Cys/Pro excluded",
        objectives={"contact_energy": 1.6, "sequence_prior": 0.2,
                    "motif_consistency": 1.2, "exclusion": 0.8},
        omit_amino_acids="CP", solver="bfgs", cycles=8,
        temperature_start=1.4, temperature_end=0.05),
    "motif_scaffold": dict(
        description="Freeze functional motif, redesign the surrounding scaffold",
        objectives={"contact_energy": 1.0, "sequence_prior": 0.3,
                    "motif_consistency": 2.0},
        solver="L_BFGS", cycles=6, temperature_start=0.8, temperature_end=0.05),
    "composition_bias": dict(
        description="Global amino-acid composition target via CompositionPenalty",
        objectives={"contact_energy": 1.0, "sequence_prior": 0.2,
                    "composition": 0.6},
        objective_term_kwargs={"composition": {"target": {"A": 0.2, "L": 0.2, "K": 0.1}}},
        solver="newton_cg", cycles=8),
    "hydrophobic_core": dict(
        description="Hydrophobic-core repacking, per-position exclusions",
        objectives={"contact_energy": 1.4, "sequence_prior": 0.25,
                    "composition": 0.5, "exclusion": 0.6},
        objective_term_kwargs={"composition": {"target": {"A": 0.15, "L": 0.25,
                                                         "V": 0.2, "F": 0.1}}},
        omit_amino_acids="CP", solver="L_BFGS", cycles=8),
    "charge_optimization": dict(
        description="Charge / salt-bridge tuning with inequality-constraint solver",
        objectives={"contact_energy": 1.5, "sequence_prior": 0.2,
                    "composition": 0.8},
        objective_term_kwargs={"composition": {"target": {"K": 0.15, "E": 0.15,
                                                         "D": 0.1}}},
        solver="penalty_quadraticu", cycles=5),
    "loop_remodel": dict(
        description="Short loop window, small blocks, hotter annealing",
        objectives={"contact_energy": 0.8, "sequence_prior": 0.15,
                    "motif_consistency": 1.0},
        solver="barzilar_borwein", cycles=10, block_size=2, grad_steps=4, topk=3,
        temperature_start=2.0, temperature_end=0.05),
    "constraint_solver": dict(
        description="Equality-constrained relaxation (simplex normalisation)",
        objectives={"contact_energy": 1.0, "sequence_prior": 0.35,
                    "motif_consistency": 1.0},
        solver="lagrange_augmentede", cycles=5),
    "residual_solver": dict(
        description="Least-squares branch: gradient residual of the relaxation",
        objectives={"contact_energy": 1.0, "sequence_prior": 0.35},
        solver="gauss_newton", cycles=5),
    "mcmc_annealing": dict(
        description="Long annealing schedule driven by GradMCMC + Metropolis",
        objectives={"contact_energy": 1.0, "sequence_prior": 0.35,
                    "exclusion": 0.4},
        solver="barzilar_borwein", cycles=12, block_size=3, grad_steps=4,
        temperature_start=2.0, temperature_end=0.02),
}

# Command-line examples for every design type; printed by --list-design-types.
DESIGN_TYPE_EXAMPLES: Dict[str, str] = {
    "full_redesign":
        "python protopt.py --pdb 2BEG.pdb --design-type full_redesign --cycles 4 "
        "--output-dir runs/full",
    "interface_binder":
        'python protopt.py --pdb binder.pdb --designed-chain A --design-type interface_binder '
        '--designable-residues A20-45 --fixed-residues A23,A27 --omit-amino-acids CP '
        '--print-summary',
    "motif_scaffold":
        "python protopt.py --pdb enzyme.pdb --design-type motif_scaffold "
        "--fixed-residues A10,A12,A15 "
        "--objectives contact_energy,motif_consistency,sequence_prior",
    "composition_bias":
        'python protopt.py --pdb 1ABC.pdb --design-type composition_bias '
        '--composition-target \'{"A":0.2,"L":0.2,"K":0.1}\' --cycles 8',
    "hydrophobic_core":
        'python protopt.py --pdb core.pdb --design-type hydrophobic_core '
        '--per-residue-omissions \'{"A5,A9":"DEKR","A12-14":"P"}\' --solver L_BFGS',
    "charge_optimization":
        "python protopt.py --pdb complex.pdb --design-type charge_optimization "
        "--solver penalty_quadraticu --epsilon 1e-4",
    "loop_remodel":
        "python protopt.py --pdb loop.pdb --design-type loop_remodel "
        "--designable-residues A30-42 --block-size 2 --topk 3",
    "constraint_solver":
        "python protopt.py --pdb 1ABC.cif --designed-chain B --design-type constraint_solver "
        "--solver lagrange_augmentede --cycles 5",
    "residual_solver":
        "python protopt.py --pdb 1ABC.pdb --design-type residual_solver --solver gauss_newton",
    "mcmc_annealing":
        "python protopt.py --pdb 2BEG.pdb --design-type mcmc_annealing --cycles 12 "
        "--temperature-start 2.0 --temperature-end 0.02 --seed 7",
}


def resolve_design_type(name: Optional[str]) -> Dict[str, object]:
    """Return a copy of the named preset (empty dict for None / 'none')."""
    if not name or str(name).lower() in ("none", "off", "default"):
        return {}
    key = str(name)
    if key not in DESIGN_TYPES:
        raise ValueError(f"unknown design type {key!r}; choose from {sorted(DESIGN_TYPES)}")
    return {k: v for k, v in DESIGN_TYPES[key].items() if k != "description"}


def design_type_examples() -> str:
    """Human-readable catalogue of command-line examples."""
    lines = ["Protein-design optimization types (command-line examples):"]
    for name, preset in DESIGN_TYPES.items():
        lines.append(f"\n[{name}] {preset['description']}")
        lines.append(f"  {DESIGN_TYPE_EXAMPLES[name]}")
    return "\n".join(lines)


def load_config(path: Optional[str] = None,
                overrides: Optional[Dict[str, object]] = None,
                design_type: Optional[str] = None) -> Dict[str, object]:
    """Effective config = DEFAULTS <- design-type preset <- config file <- overrides."""
    cfg = dict(DEFAULTS)
    data: Dict[str, object] = {}
    if path:
        p = Path(path)
        text = p.read_text(encoding="utf-8")
        if _yaml_mod is not None and p.suffix.lower() in (".yaml", ".yml"):
            data = _yaml_mod.safe_load(text) or {}
        else:
            data = json.loads(text)
        if not isinstance(data, dict):
            data = {}
    name = (design_type if design_type is not None
            else data.get("design_type") or cfg.get("design_type"))
    cfg.update(resolve_design_type(name))
    cfg.update(data)
    if overrides:
        cfg.update({k: v for k, v in overrides.items() if v is not None})
    cfg["design_type"] = str(name)
    return cfg


@dataclass
class CycleRecord:
    cycle: int
    branch: str
    sequence: str
    metrics: Dict[str, float]
    consensus: Dict[str, object]
    accepted: bool
    detail: Dict[str, object] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, object]:
        return dict(cycle=self.cycle, branch=self.branch, sequence=self.sequence,
                    metrics=self.metrics, consensus=self.consensus,
                    accepted=self.accepted, detail=self.detail)


class DesignDriver:
    """Loop driver: GradMCMC mutation -> score -> accept/reject."""

    def __init__(self, cfg: Dict[str, object], cplx: Optional[Complex] = None):
        self.cfg = cfg
        self.rng = seeded_rng(cfg.get("seed", 42))
        self.cplx = cplx
        self.backend = OptimtoolBackend(solver=str(cfg.get("solver", "barzilar_borwein")),
                                        epsilon=float(cfg.get("epsilon", 1e-10)),
                                        timeout=float(cfg.get("timeout", 200.0)))
        self.objective = CompositeObjective(cfg.get("objectives") or None,
                                           term_kwargs=cfg.get("objective_term_kwargs") or {})
        self.records: List[CycleRecord] = []
        self.initial_metrics: Dict[str, float] = {}
        self.best_output: Optional[object] = None
        self._space_obj: Optional[DesignSpace] = None

    def _space(self) -> DesignSpace:
        """Build the design space once and keep it in sync with ``self.cplx``."""
        if self.cplx is None:
            raise ValueError("driver needs a Complex (pass cplx=...)")
        if self._space_obj is None:
            self._space_obj = DesignSpace.from_config(
                self.cplx,
                fixed_residues=str(self.cfg.get("fixed_residues", "")),
                designable_residues=str(self.cfg.get("designable_residues", "")),
                omit_amino_acids=str(self.cfg.get("omit_amino_acids", "")),
                per_residue_omissions=self.cfg.get("per_residue_omissions"))
        return self._space_obj

    # -- scoring -------------------------------------------------------------
    def _evaluate(self, seq: str) -> float:
        """Score the *given* sequence with the symbolic objective (higher is better)."""
        space = self._space()
        if seq != space.sequence():
            space.apply_sequence(seq)
        active = space.designable_indices() or list(range(space.n_positions))
        ctx = self.objective.context(space, active)
        return -_seq_loss(space, self.objective, ctx.active)

    def _metrics(self, seq: str, init_seq: str, temperature: float = 0.0) -> Dict[str, float]:
        """Real per-cycle metrics: objective, contact, prior drift, violations."""
        space = self._space()
        if seq != space.sequence():
            space.apply_sequence(seq)
        active = space.designable_indices() or list(range(space.n_positions))
        ctx = self.objective.context(space, active)
        loss = _seq_loss(space, self.objective, ctx.active)
        assert space.logits is not None and space.prior is not None
        contact = 0.0
        if space.contact_weights is not None and len(space.partners):
            g = space.contact_weights @ space.partner_onehots() @ contact_potential().T
            contact = float(sum(g[i] @ space.logits[i] for i in active))
        prior_drift = float(np.sum((space.logits[active] - space.prior[active]) ** 2))
        excluded = sum(1 for i in active for aa in space.omissions.get(i, set())
                       if aa in AA_INDEX and space.logits[i, AA_INDEX[aa]] > 0.5)
        frozen = [i for i in range(space.n_positions) if space.fixed_mask[i]]
        broken = sum(1 for i in frozen if init_seq[i] != seq[i])
        chain = self.cplx.design_chain if self.cplx else None
        resnums = ([chain.residues[i].resnum for i in space.positions]
                   if chain is not None else list(range(1, len(seq) + 1)))
        return dict(score=-loss, loss=loss, contact_energy=contact,
                    prior_drift=prior_drift, excluded_positions=float(excluded),
                    broken_fixed_sites=float(broken),
                    n_mutations=float(len(mutations_between(init_seq, seq, resnums))),
                    temperature=float(temperature))

    def _consensus(self, seq: str, init_seq: str) -> Dict[str, object]:
        """Cheap structural/sequence sanity checks before accepting a design."""
        space = self._space()
        reasons: List[str] = []
        if len(seq) != space.n_positions:
            reasons.append(f"length {len(seq)} != {space.n_positions}")
        else:
            bad = sorted({c for c in seq if c not in AA_INDEX})
            if bad:
                reasons.append(f"non-canonical letters {bad}")
            for i, aa in enumerate(seq):
                if aa in space.omissions.get(i, set()):
                    reasons.append(f"excluded {aa} at design position {i}")
            for i in range(min(len(seq), len(init_seq))):
                if space.fixed_mask[i] and seq[i] != init_seq[i]:
                    reasons.append(f"fixed position {i} changed")
        return dict(passed=not reasons, reasons=reasons)

    # -- main loop -----------------------------------------------------------
    def run(self) -> Dict[str, object]:
        cfg = self.cfg
        space = self._space()
        out_dir = ensure_dir(Path(str(cfg.get("output_dir", "outputs/protopt"))))
        cycles_dir = ensure_dir(out_dir / "cycles")
        init_seq = space.sequence()
        base_score = self._evaluate(init_seq)
        self.initial_metrics = self._metrics(init_seq, init_seq)
        best_seq = init_seq
        best_score = base_score
        best_cycle = 0
        self.best_output = dict(sequence=init_seq, score=base_score,
                                metrics=dict(self.initial_metrics))
        # Cycle 0 keeps all atoms: write_structure() -> write_pdb() for the
        # full assembly, write_ca_pdb() for the predictor hand-off format.
        initial_cplx = self.cplx.with_sequence(space.expand(init_seq))
        write_ca_pdb(initial_cplx, cycles_dir / "cycle_00.pdb")
        write_structure(initial_cplx, cycles_dir / "cycle_00_full.pdb")
        (cycles_dir / "cycle_00.fasta").write_text(
            f">cycle_00 {self.cplx.designed_chain}\n{init_seq}\n", encoding="utf-8")

        n = int(cfg.get("cycles", 6))
        for c in range(1, n + 1):
            temp = geometric_annealing(float(cfg.get("temperature_start", 1.0)),
                                       float(cfg.get("temperature_end", 0.1)), c, n)
            branch = "grad_mcmc"
            gb = GradMCMCBranch(self.backend, self.objective,
                                block_size=int(cfg.get("block_size", 4)),
                                grad_steps=int(cfg.get("grad_steps", 3)),
                                topk=int(cfg.get("topk", 2)))
            seq, props, optim = gb.propose(space, temp, self.rng)
            detail: Dict[str, object] = dict(proposals=props, optim=optim,
                                             temperature=temp, solver=self.backend.solver,
                                             solver_kind=self.backend.kind,
                                             design_type=str(cfg.get("design_type", "")))
            score = self._evaluate(seq)
            consensus = self._consensus(seq, init_seq)
            metrics = self._metrics(seq, init_seq, temp)
            metrics["score"] = score
            accepted = bool(consensus["passed"]) and score >= best_score
            if accepted:
                best_seq, best_score, best_cycle = seq, score, c
                self.best_output = dict(sequence=seq, score=score,
                                        metrics=dict(metrics))
            else:
                space.apply_sequence(best_seq)
            rec = CycleRecord(cycle=c, branch=branch,
                              sequence=seq if accepted else best_seq,
                              metrics=metrics, consensus=consensus,
                              accepted=accepted, detail=detail)
            self.records.append(rec)
            cycle_cplx = self.cplx.with_sequence(space.expand(rec.sequence))
            write_ca_pdb(cycle_cplx, cycles_dir / f"cycle_{c:02d}.pdb")
            write_structure(cycle_cplx, cycles_dir / f"cycle_{c:02d}_full.pdb")
            (cycles_dir / f"cycle_{c:02d}.fasta").write_text(
                f">cycle_{c:02d} {self.cplx.designed_chain} branch={branch} "
                f"accepted={accepted} score={score:.4f}\n{rec.sequence}\n", encoding="utf-8")
            self._dump(out_dir, init_seq, best_seq, best_cycle, best_score, cfg)

        chain = self.cplx.design_chain
        resnums = [chain.residues[i].resnum for i in space.positions]
        muts = mutations_between(init_seq, best_seq, resnums, chain=self.cplx.designed_chain)
        final = self.cplx.with_sequence(space.expand(best_seq))
        write_ca_pdb(final, out_dir / "final_design.pdb")
        write_structure(final, out_dir / "final_design_full.pdb")
        (out_dir / "final_design.fasta").write_text(
            f">final_design best_cycle={best_cycle} score={best_score:.4f}\n{best_seq}\n",
            encoding="utf-8")
        space.apply_sequence(best_seq)
        summary = dict(
            design_type=str(cfg.get("design_type", "")),
            solver=self.backend.solver, solver_kind=self.backend.kind,
            objectives={t.name: t.weight for t in self.objective.terms},
            best_cycle=best_cycle, best_score=best_score,
            final_design={self.cplx.designed_chain: best_seq},
            mutations=muts,
            initial_metrics=self.initial_metrics,
            best_metrics=(self.records[best_cycle - 1].metrics
                          if best_cycle > 0 else self.initial_metrics),
            structure_summary=self.cplx.summary(),
            output_dir=str(out_dir))
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str),
                                              encoding="utf-8")
        return summary

    def _dump(self, out_dir: Path, init_seq: str, best_seq: str,
              best_cycle: int, best_score: float, cfg: Dict[str, object]) -> None:
        (out_dir / "trajectory.json").write_text(json.dumps(
            dict(config=cfg,
                      initial_metrics=self.initial_metrics,
                 cycles=[r.as_dict() for r in self.records],
                 best_cycle=best_cycle,
                 final_design={self.cplx.designed_chain: best_seq}),
            indent=2, default=str), encoding="utf-8")


# ===========================================================================
# Section 8 - public convenience API
# ===========================================================================

def optimize_structure(pdb_path: str, designed_chain: Optional[str] = None,
                       **overrides) -> Dict[str, object]:
    """One-call entry: read any structure, run the kernel, return the summary."""
    # None lets read_structure() pick the first protein chain (PDB or mmCIF).
    cplx = read_structure(pdb_path, designed_chain=designed_chain)
    cfg = load_config(overrides=overrides or None)
    return DesignDriver(cfg, cplx=cplx).run()


# ===========================================================================
# CLI
# ===========================================================================

def _build_argparser():
    import argparse
    ap = argparse.ArgumentParser(
        prog="protopt",
        description="Generic model-agnostic protein/nucleic/ligand design optimizer kernel",
        epilog="Every optional flag defaults to None: unless given explicitly, the value "
               "comes from --config (if any) and then from DEFAULTS. "
               "Command-line flags have the highest priority.")
    ap.add_argument("--pdb", default=None, help="structure file (.pdb / .cif / .mmcif)")
    ap.add_argument("--designed-chain", default=None,
                    help="chain to design (default: first protein chain)")
    ap.add_argument("--config", default=None, help="JSON/YAML config file")
    ap.add_argument("--design-type", default=None, choices=sorted(DESIGN_TYPES),
                    help="protein-design optimization type (preset config; "
                         "default: DEFAULTS/config)")
    ap.add_argument("--list-design-types", action="store_true",
                    help="print all design types and their command-line examples, then exit")

    # -- loop / branch --
    ap.add_argument("--cycles", type=int, default=None,
                    help="number of design cycles (default: DEFAULTS/config)")
    ap.add_argument("--block-size", type=int, default=None,
                    help="residues mutated per GradMCMC block (default: DEFAULTS/config)")
    ap.add_argument("--grad-steps", type=int, default=None,
                    help="relaxation steps per block (default: DEFAULTS/config)")
    ap.add_argument("--topk", type=int, default=None,
                    help="top-k logits considered per position (default: DEFAULTS/config)")
    ap.add_argument("--temperature-start", type=float, default=None,
                    help="annealing start temperature (default: 1.0)")
    ap.add_argument("--temperature-end", type=float, default=None,
                    help="annealing end temperature (default: 0.1)")

    # -- optimtool backend --
    ap.add_argument("--solver", default=None, choices=available_solvers(),
                    help="optimtool solver (default: DEFAULTS/config)")
    ap.add_argument("--epsilon", type=float, default=None,
                    help="stopping precision passed to the optimtool solver, > 0 "
                         "(default: DEFAULTS/config)")
    ap.add_argument("--timeout", type=float, default=None,
                    help="wall-clock budget in seconds for each solver call; 0 disables the "
                         "guard (default: DEFAULTS/config)")

    # -- design space / objectives --
    ap.add_argument("--objectives", default=None,
                    help="comma-separated objective terms (default: DEFAULTS/config weights)")
    ap.add_argument("--fixed-residues", default=None,
                    help="residue spec that is kept fixed, e.g. 'A23,A40-55'")
    ap.add_argument("--designable-residues", default=None,
                    help="residue spec allowed to change, e.g. 'B1-10'")
    ap.add_argument("--omit-amino-acids", default=None,
                    help="amino acids excluded everywhere, e.g. 'CP'")
    ap.add_argument("--per-residue-omissions", default=None,
                    help='per-position exclusions as a JSON object, '
                         'e.g. {"A2": "GP"} (default: DEFAULTS/config)')
    ap.add_argument("--composition-target", default=None,
                    help='composition objective target as JSON, '
                         'e.g. \'{"A":0.2,"L":0.2}\' (implies the composition term)')

    # -- io --
    ap.add_argument("--seed", type=int, default=None,
                    help="random seed (default: DEFAULTS/config)")
    ap.add_argument("--output-dir", default=None,
                    help="output directory (default: DEFAULTS/config)")
    ap.add_argument("--print-summary", action="store_true")
    return ap


def _parse_objectives(spec: str, ap) -> Dict[str, float]:
    """``contact_energy,sequence_prior=0.5`` -> weighted term mapping."""
    out: Dict[str, float] = {}
    for token in spec.split(","):
        token = token.strip()
        if not token:
            continue
        name, sep, weight = token.partition("=")
        name = name.strip()
        if name not in TERM_REGISTRY:
            ap.error(f"--objectives: unknown term {name!r}; choose from {sorted(TERM_REGISTRY)}")
        try:
            out[name] = float(weight) if sep else 1.0
        except ValueError:
            ap.error(f"--objectives: bad weight for {name!r}")
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = _build_argparser()
    args = ap.parse_args(argv)
    if args.list_design_types:
        print(design_type_examples())
        return 0
    if args.pdb is None:
        ap.error("--pdb is required (or use --list-design-types)")
    if args.epsilon is not None and args.epsilon <= 0:
        ap.error("--epsilon must be > 0")
    if args.timeout is not None and args.timeout < 0:
        ap.error("--timeout must be >= 0 (0 disables the wall-clock guard)")
    omissions = None
    if args.per_residue_omissions is not None:
        try:
            omissions = json.loads(args.per_residue_omissions)
        except (ValueError, TypeError) as exc:
            ap.error(f"--per-residue-omissions is not valid JSON: {exc}")
        if not isinstance(omissions, dict) or not all(isinstance(k, str) for k in omissions):
            ap.error("--per-residue-omissions must be a JSON object mapping residue specs to strings")
        omissions = {k: str(v) for k, v in omissions.items()}
    composition_target = None
    if args.composition_target is not None:
        try:
            composition_target = json.loads(args.composition_target)
        except (ValueError, TypeError) as exc:
            ap.error(f"--composition-target is not valid JSON: {exc}")
        if not isinstance(composition_target, dict):
            ap.error("--composition-target must be a JSON object of amino acid -> fraction")
        try:
            composition_target = {str(k).upper(): float(v)
                                  for k, v in composition_target.items()}
        except (TypeError, ValueError):
            ap.error("--composition-target fractions must be numbers")

    cfg = load_config(args.config, design_type=args.design_type, overrides={
        "cycles": args.cycles,
        "solver": args.solver,
        "epsilon": args.epsilon,
        "timeout": args.timeout,
        "block_size": args.block_size,
        "grad_steps": args.grad_steps,
        "topk": args.topk,
        "temperature_start": args.temperature_start,
        "temperature_end": args.temperature_end,
        "fixed_residues": args.fixed_residues,
        "designable_residues": args.designable_residues,
        "omit_amino_acids": args.omit_amino_acids,
        "per_residue_omissions": omissions,
        "seed": args.seed,
        "output_dir": args.output_dir,
        "objectives": (_parse_objectives(args.objectives, ap)
                       if args.objectives is not None else None),
    })
    if composition_target:
        kw = dict(cfg.get("objective_term_kwargs") or {})
        kw["composition"] = dict(kw.get("composition") or {}, target=composition_target)
        cfg["objective_term_kwargs"] = kw
        if "composition" not in (cfg.get("objectives") or {}):
            obj = dict(cfg.get("objectives") or {})
            obj["composition"] = 0.6
            cfg["objectives"] = obj
    cplx = read_structure(args.pdb, designed_chain=args.designed_chain)
    summary = DesignDriver(cfg, cplx=cplx).run()
    if args.print_summary:
        print(json.dumps(summary, indent=2, default=str))
    else:
        print(f"design_type={summary['design_type']} solver={summary['solver']} "
              f"best_cycle={summary['best_cycle']} best_score={summary['best_score']:.4f} "
              f"mutations={summary['mutations']} -> {summary['output_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
