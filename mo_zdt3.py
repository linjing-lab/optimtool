# -*- coding: utf-8 -*-
"""
mo_zdt3.py -- the disconnected Pareto front of ZDT3
====================================================================

ZDT3 is a well-known "hard front":
  * 5 disconnected, non-convex front segments (weighted sum fails outright)
  * f2 contains sin(10*pi*f1), creating many local minima along f1
    (gradient methods get trapped easily)
  * sqrt(f1) has a singular gradient at f1 = 0
  * 30-D standard form with box constraints (here n=10 with a sigmoid
    parameterization)

Run:  python mo_zdt3.py
Output: pareto_front_comparison.png / results.json
"""

import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mo_solver import (SymbolicMOP, OTEpsilonAD, weighted_sum_baseline,
                   reference_front, front_segments,
                   segment_coverage, hypervolume_2d, igd)

OUT = os.path.dirname(os.path.abspath(__file__))
plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def main():
    t0 = time.time()
    print("=" * 68)
    print("Multi-objective optimization on optimtool | ZDT3 "
          "disconnected Pareto front")
    print("=" * 68)

    mop = SymbolicMOP(n=10, problem="ZDT3")
    print(f"Symbolic model: {mop.problem}, decision variables n={mop.n}, "
          f"optimtool {__import__('optimtool').__version__}")

    ref_full = reference_front("ZDT3", m=6000)
    ref = ref_full[::max(1, len(ref_full) // 800)]      # reference set for metrics
    segs = front_segments(ref_full, gap=0.012)
    print(f"Analytic front: {len(ref_full)} points, {len(segs)} connected segments: "
          + ", ".join(f"[{a:.3f},{b:.3f}]" for a, b in segs))
    scale = (1.0, float(np.ptp(ref_full[:, 1])))
    print(f"Objective-space normalization scale: {scale}")

    # ---------- main algorithm ----------
    algo = OTEpsilonAD(mop, n_slices=34, n_starts=3, alm_outer=3,
                       refine_rounds=2, polish=True, seed=42, timeout=4.0)
    res = algo.run(scale=scale)

    # ---------- baseline ----------
    base = weighted_sum_baseline(mop, n_w=41, n_starts=3, seed=7)

    # ---------- metrics ----------
    def metrics(F):
        cov, hits = segment_coverage(F, segs, ref, tol=0.06, scale=scale)
        return {
            "non_dominated": int(len(F)),
            "segments_covered": f"{cov}/{len(segs)}",
            "solutions_per_segment": hits,
            "IGD_lower_better": round(igd(F, ref, scale), 5),
            "HV_higher_better": round(hypervolume_2d(F, ref=(1.1, 1.1)), 5),
        }

    M, MB = metrics(res.F), metrics(base.F)
    print("\nMetric comparison:")
    for k in ["non_dominated", "segments_covered", "IGD_lower_better", "HV_higher_better"]:
        print(f"  {k:22s}  OT-εAD={str(M[k]):>10s}   WS={str(MB[k]):>10s}")
    print(f"  solutions_per_segment  OT-εAD={M['solutions_per_segment']}  "
          f"WS={MB['solutions_per_segment']}")
    print(f"  optimtool calls    {algo.engine.calls} "
          f"(BB {algo.engine.by_kernel['bb']}, L-BFGS {algo.engine.by_kernel['lbfgs']}), "
          f"total iterations {algo.engine.iterations}, "
          f"timeouts/failures {algo.engine.failures}")

    # ---------- plotting ----------
    fig = plt.figure(figsize=(15, 10))
    gs = fig.add_gridspec(2, 2, hspace=0.30, wspace=0.24)

    ax = fig.add_subplot(gs[0, :])
    # draw the reference front segment by segment to emphasize disconnection
    for k, (a, b) in enumerate(segs):
        R = ref_full[(ref_full[:, 0] >= a - 1e-9) & (ref_full[:, 0] <= b + 1e-9)]
        ax.plot(R[:, 0], R[:, 1], "-", color="#d62728", lw=3.2,
                label="True Pareto front" if k == 0 else None, zorder=2)
        mid = R[len(R) // 2]
        ax.annotate(f"Seg {k+1}", (mid[0], mid[1]), textcoords="offset points",
                    xytext=(0, 12), ha="center", fontsize=9, color="#8c1c13")
    ax.scatter(base.F[:, 0], base.F[:, 1], marker="^", s=110, c="#2ca02c",
               edgecolors="k", linewidths=.5,
               label="Weighted-sum baseline (same optimtool kernel)", zorder=4)
    ax.scatter(res.F[:, 0], res.F[:, 1], marker="o", s=32, c="#1f77b4",
               edgecolors="white", linewidths=.4, alpha=.9,
               label=f"OT-εAD ({len(res.F)} non-dominated solutions)", zorder=3)
    ax.set_xlabel("$f_1$", fontsize=12)
    ax.set_ylabel("$f_2$", fontsize=12)
    ax.set_title("ZDT3: 5 disconnected non-convex Pareto front segments — "
                 "epsilon-constraint decomposition with optimtool",
                 fontsize=14, fontweight="bold")
    ax.grid(alpha=.3)
    ax.legend(loc="upper right", fontsize=10)

    # metric bar chart
    ax2 = fig.add_subplot(gs[1, 0])
    keys = ["non_dominated", "segments_covered", "IGD_lower_better", "HV_higher_better"]
    def num(d, k):
        v = d[k]
        return float(str(v).split("/")[0]) if isinstance(v, str) else float(v)
    x = np.arange(len(keys))
    va = [num(M, k) for k in keys]
    vb = [num(MB, k) for k in keys]
    ax2.bar(x - .19, va, .38, label="OT-εAD", color="#1f77b4")
    ax2.bar(x + .19, vb, .38, label="Weighted sum", color="#2ca02c")
    for i, (a, b) in enumerate(zip(va, vb)):
        ax2.text(i - .19, a, f"{a:g}", ha="center", va="bottom", fontsize=9)
        ax2.text(i + .19, b, f"{b:g}", ha="center", va="bottom", fontsize=9)
    ax2.set_xticks(x)
    ax2.set_xticklabels(["#ND solutions", "Segments", "IGD", "HV"], fontsize=10)
    ax2.set_yscale("symlog", linthresh=1)
    ax2.set_title("Front quality metrics (IGD lower is better; others higher)", fontsize=12)
    ax2.legend()
    ax2.grid(alpha=.3, axis="y")

    # coverage distribution along f1
    ax3 = fig.add_subplot(gs[1, 1])
    bins = np.linspace(0, 1, 41)
    ax3.hist(res.F[:, 0], bins=bins, color="#1f77b4", alpha=.8, label="OT-εAD",
             edgecolor="white")
    ax3.hist(base.F[:, 0], bins=bins, color="#2ca02c", alpha=.85, label="Weighted sum",
             edgecolor="white")
    for k, (a, b) in enumerate(segs):
        ax3.axvspan(a, b, color="#d62728", alpha=.10)
        ax3.text((a + b) / 2, ax3.get_ylim()[1] * .92, f"{k+1}", ha="center",
                 color="#8c1c13", fontsize=9)
    ax3.set_xlabel("$f_1$ (region of the true front)")
    ax3.set_ylabel("#ND solutions per 0.025 bin")
    ax3.set_title("Uniformity along $f_1$ (shaded = true front segments)", fontsize=12)
    ax3.legend()
    ax3.grid(alpha=.3, axis="y")

    png = os.path.join(OUT, "pareto_front_comparison.png")
    fig.savefig(png, dpi=160, bbox_inches="tight")
    plt.close(fig)

    # ---------- result files ----------
    report = {
        "problem": "ZDT3 (n=10, sigmoid-Box parameterization)",
        "optimtool_version": __import__("optimtool").__version__,
        "true_front_segments": [[round(a, 4), round(b, 4)] for a, b in segs],
        "OT_epsAD": {**M, "elapsed_seconds": round(res.elapsed, 2),
                     "optimtool_calls": algo.engine.calls,
                     "total_iterations": algo.engine.iterations,
                     "solver_timeouts_or_failures": algo.engine.failures,
                     "kernel_calls": algo.engine.by_kernel,
                     "refinement_rounds": algo.refine_rounds},
        "weighted_sum_baseline": MB,
        "total_elapsed_seconds": round(time.time() - t0, 2),
    }
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\nGenerated: {png}\n           results.json")
    print(f"Total runtime {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
