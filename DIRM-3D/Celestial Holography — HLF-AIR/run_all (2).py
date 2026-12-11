#!/usr/bin/env python3
"""
One-command progressive reproducibility driver for the complete Phases 1–3
3+1D Lattice Celestial Holography research suite (František Nemergut).
Runs all 17 unit/integration tests, Experiments 1–10 (saving results progressively),
generates all 11 publication figures (PNG + SVG), and builds all self-contained HTML papers.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run_step(label: str, cmd: list[str]):
    print(f"\n{'=' * 72}\n[RUN] {label}\n{'=' * 72}")
    t0 = time.perf_counter()
    subprocess.run(cmd, cwd=str(ROOT), check=True)
    print(f"[DONE] {label} ({time.perf_counter() - t0:.2f}s)")


def main():
    py = sys.executable
    steps = [
        ("Unit & Mathematical Identity Test Suite (pytest)", [py, "-m", "pytest", "-v", "tests/test_celestial_mellin.py"]),
        ("Experiment 1: Bug Audit, Ablation & Analytical Benchmarks", [py, "experiments/exp1_bug_audit_benchmarks.py"]),
        ("Experiment 2: 112^3 3+1D Scalar Lattice (Near-Field & Memory)", [py, "experiments/exp2_scalar_3d_lattice.py"]),
        ("Experiment 3: 112^3 3+1D Lorenz-Gauge Vector Helicity & Soft Photon", [py, "experiments/exp3_vector_helicity_3d.py"]),
        ("Experiment 4: Spatial Brillouin-Zone UV Dispersion & IR Invariance", [py, "experiments/exp4_uv_cutoff_dispersion.py"]),
        ("Experiment 5: Grid Refinement & Fibonacci Sphere Convergence", [py, "experiments/exp5_convergence_ablations.py"]),
        ("Generate Phase 1 Publication Figures 1-6 (PNG + SVG)", [py, "experiments/generate_figures.py"]),
        ("Build Phase 1 Self-Contained HTML Paper", [py, "experiments/build_html_paper.py"]),
        ("Experiment 6 (Linchpin Test 1): Off-Center DIRM-3D Hopfion Collision & Pasterski Spin Memory", [py, "experiments/exp6_hopfion_collision_spin_memory.py"]),
        ("Experiment 7 (Linchpin Test 2): Off-Axis SL(2,C) Covariance & Q_H -> (h, h_bar) Dictionary", [py, "experiments/exp7_hopfion_sl2c_conformal_weights.py"]),
        ("Experiment 8: Non-Perturbative UV Regulator, delta(z-z_bar) Regularity & w_{1+inf} Soft Tower", [py, "experiments/exp8_w1inf_uv_regulator_check.py"]),
        ("Generate Phase 2 Publication Figures 7-9 (PNG + SVG)", [py, "experiments/generate_phase2_figures.py"]),
        ("Build Phase 2 Self-Contained HTML Paper & Celestial Holography Group Brief", [py, "experiments/build_phase2_html.py"]),
        ("Experiment 9 (Phase 3A): Quartic Faddeev-Skyrme Locking & Nonlinear Christodoulou Memory", [py, "experiments/exp9_faddeev_skyrme_christodoulou_memory.py"]),
        ("Experiment 10 (Phase 3B): Collinear Celestial OPE Benchmark & Finite-Core r_0 Form Factors", [py, "experiments/exp10_collinear_celestial_ope_benchmark.py"]),
        ("Generate Phase 3 Publication Figures 10-11 (PNG + SVG)", [py, "experiments/generate_phase3_figures.py"]),
        ("Build Phase 3 Self-Contained HTML Paper", [py, "experiments/build_phase3_html.py"]),
        ("Build & Verify Celestial Holography Group Submission Package (.zip)", [py, "experiments/build_submission_package.py"]),
    ]
    t_total = time.perf_counter()
    for label, cmd in steps:
        run_step(label, cmd)
    print(f"\nAll steps completed cleanly in {time.perf_counter() - t_total:.2f}s!")


if __name__ == "__main__":
    main()
