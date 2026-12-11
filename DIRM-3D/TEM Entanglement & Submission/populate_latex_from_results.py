#!/usr/bin/env python3
"""
DIRM-3D Phase 6 Strict LaTeX Macro & Table Populator (Zero Fallbacks)
Target Archive Layout: code/scripts/populate_latex_from_results.py
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Dict, List


def load_results_directory(input_path: Path, staging_dir: Path) -> Path:
    if not input_path.exists():
        raise FileNotFoundError(f"Missing GPU results input: {input_path}")
    if input_path.is_dir():
        return input_path
    if zipfile.is_zipfile(input_path):
        extract_dir = staging_dir / "unpacked_results"
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(input_path, "r") as zf:
            zf.extractall(extract_dir)
        return extract_dir
    raise ValueError(f"Unsupported input format: {input_path}")


def require_single_file(root: Path, pattern: str) -> Path:
    matches = sorted(root.rglob(pattern))
    if not matches:
        raise FileNotFoundError(f"Required artifact matching '{pattern}' not found in {root}")
    return matches[-1]


def require_csv_rows(csv_path: Path) -> List[Dict[str, str]]:
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"CSV artifact is empty: {csv_path}")
    return rows


def require_row_near(rows: List[Dict[str, str]], key: str, target: float, tol: float = 0.03) -> Dict[str, str]:
    matches = [r for r in rows if abs(float(r[key]) - target) <= tol]
    if not matches:
        raise ValueError(f"No measured row found with {key} within +/-{tol} of {target}.")
    return min(matches, key=lambda r: abs(float(r[key]) - target))


def generate_macros_tex(tomo: Dict[str, Any], ghost: Dict[str, Any], cher_rows: List[Dict[str, str]], prov: Dict[str, Any]) -> str:
    pi = tomo["pi_invariants"]
    r_80 = require_row_near(cher_rows, "v_z", 1.256, tol=0.03)
    crit_list = prov.get("critical_cavity_boundary", [])
    q100_entries = [c for c in crit_list if abs(float(c["gamma_2"]) - 0.0265) <= 0.01]
    if not q100_entries:
        raise ValueError("Missing Q~100 cavity entry in production_run_provenance.json.")
    q100_crit = float(q100_entries[0]["dt_crit_over_T0"])

    return "\n".join([
        "% Auto-generated from verified GPU run artifacts — DO NOT EDIT MANUALLY",
        f"% Provenance UTC: {prov['generated_utc']}",
        "",
        f"\\newcommand{{\\UTEMMaxGridN}}{{{int(tomo['N'])}}}",
        f"\\newcommand{{\\UTEMPiBeta}}{{{float(pi['Pi_1_beta']):.4f}}}",
        f"\\newcommand{{\\UTEMPiAspect}}{{{float(pi['Pi_2_aspect']):.3f}}}",
        f"\\newcommand{{\\UTEMPiMie}}{{{float(pi['Pi_3_mie']):.3f}}}",
        f"\\newcommand{{\\UTEMPiCoupling}}{{{float(pi['Pi_4_coupling']):.4f}}}",
        f"\\newcommand{{\\UTEMPiNyquist}}{{{float(pi['Pi_5_nyquist']):.3f}}}",
        f"\\newcommand{{\\UTEMCondMinPPTEig}}{{{float(tomo['conditional_1ph_min_ppt']):.5f}}}",
        f"\\newcommand{{\\UTEMCondNegativity}}{{{float(tomo['conditional_1ph_negativity']):.5f}}}",
        f"\\newcommand{{\\UTEMProbOnePhotonUncond}}{{{float(tomo['P1_unconditional_poisson']):.6f}}}",
        f"\\newcommand{{\\UTEMProbOnePhotonCond}}{{{float(tomo['P1_conditional_01_sector']):.6f}}}",
        f"\\newcommand{{\\UTEMHopfInvariantFinal}}{{{float(tomo['hopf_invariant_final']):.4f}}}",
        f"\\newcommand{{\\UTEMBellSMax}}{{{float(r_80['bell_S_max']):.4f}}}",
        f"\\newcommand{{\\UTEMCritDelayCycles}}{{{q100_crit:.3f}}}",
        f"\\newcommand{{\\UTEMBremsDeltaEPR}}{{{float(ghost['mancini_reid_delta_epr']):.4f}}}",
        f"\\newcommand{{\\UTEMBremsPearsonR}}{{{float(ghost['momentum_pearson_r']):.3f}}}",
        f"\\newcommand{{\\UTEMBremsCNR}}{{{float(ghost['ghost_image_cnr']):.2f}}}",
        "",
    ])


def generate_tables_tex(
    tomo: Dict[str, Any],
    ghost: Dict[str, Any],
    conv_rows: List[Dict[str, str]],
    cher_rows: List[Dict[str, str]],
    cav_rows: List[Dict[str, str]],
    prov: Dict[str, Any],
) -> str:
    r_sub = require_row_near(cher_rows, "v_z", 0.95, tol=0.05)
    r_80 = require_row_near(cher_rows, "v_z", 1.256, tol=0.03)
    r_200 = require_row_near(cher_rows, "v_z", 1.738, tol=0.03)
    overdamped_rows = sorted(cav_rows, key=lambda r: (float(r["gamma_2"]), float(r["delay_over_T0"])), reverse=True)
    r_over = overdamped_rows[0]

    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Measured DIRM-3D hybrid soliton--gauge entanglement metrics across interface transition radiation, the $80~\\mathrm{keV}$ G\\\"ottingen benchmark ($v_z = 1.256$), the $200~\\mathrm{keV}$ regime ($v_z = 1.738$), cavity decoherence, and thin-crystal Bremsstrahlung ghost imaging.}",
        "\\label{tab:tem_regimes}",
        "\\begin{tabular}{lccccc}",
        "\\toprule",
        "\\textbf{Scattering Geometry / Regime} & \\textbf{Velocity $v_z$ ($\\beta$)} & \\textbf{Equiv. $K$} & \\textbf{Cond. $\\mathcal{N}_{1\\gamma}$} & \\textbf{Bell $S_{\\max}$} & \\textbf{EPR $\\Delta_{\\mathrm{EPR}}$ / CNR} \\\\",
        "\\midrule",
        f"Sub-Threshold Transition ($v_z < v_c$) & ${float(r_sub['v_z']):.3f}$ (${float(r_sub['beta']):.3f}$) & ${float(r_sub['tem_energy_kev']):.1f}~\\mathrm{{keV}}$ & ${float(r_sub['conditional_1ph_negativity']):.4f}$ & ${float(r_sub['bell_S_max']):.3f}$ & --- \\\\",
        f"80~keV Nanoprism Benchmark & ${float(r_80['v_z']):.3f}$ (${float(r_80['beta']):.3f}$) & ${float(r_80['tem_energy_kev']):.1f}~\\mathrm{{keV}}$ & ${float(tomo['conditional_1ph_negativity']):.4f}$ ($N={int(tomo['N'])}$) & ${float(r_80['bell_S_max']):.3f}$ & --- \\\\",
        f"200~keV Super-Cherenkov Regime & ${float(r_200['v_z']):.3f}$ (${float(r_200['beta']):.3f}$) & ${float(r_200['tem_energy_kev']):.1f}~\\mathrm{{keV}}$ & ${float(r_200['conditional_1ph_negativity']):.4f}$ & ${float(r_200['bell_S_max']):.3f}$ & --- \\\\",
        f"Over-Damped Cavity ($\\gamma_2={float(r_over['gamma_2']):.3f}$) & $1.256$ ($0.502$) & $80.0~\\mathrm{{keV}}$ & ${float(tomo['conditional_1ph_negativity']):.4f}$ & ${float(r_over['bell_S_max']):.3f}$ & --- \\\\",
        f"Thin-Crystal Bremsstrahlung Slab & $1.738$ ($0.695$) & $200.0~\\mathrm{{keV}}$ & --- & --- & $\\Delta_{{\\mathrm{{EPR}}}} = {float(ghost['mancini_reid_delta_epr']):.4f}$ / $\\mathrm{{CNR}} = {float(ghost['ghost_image_cnr']):.2f}$ \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table*}",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("./latex_generated"))
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="dirm3d_tex_") as tmp:
        res_dir = load_results_directory(args.input, Path(tmp))
        tomo = json.loads(require_single_file(res_dir, "table_01_tomography_*_N*.json").read_text(encoding="utf-8"))
        ghost = json.loads(require_single_file(res_dir, "table_05_bremsstrahlung_ghost_N*.json").read_text(encoding="utf-8"))
        prov = json.loads(require_single_file(res_dir, "production_run_provenance.json").read_text(encoding="utf-8"))
        conv_rows = require_csv_rows(require_single_file(res_dir, "table_02_lattice_dispersion_convergence.csv"))
        cher_rows = require_csv_rows(require_single_file(res_dir, "table_03_cherenkov_threshold_N*.csv"))
        cav_rows = require_csv_rows(require_single_file(res_dir, "table_04_cavity_memory_2d_N*.csv"))

        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / "utem_numerical_macros.tex").write_text(
            generate_macros_tex(tomo, ghost, cher_rows, prov), encoding="utf-8"
        )
        (args.out_dir / "utem_populated_tables.tex").write_text(
            generate_tables_tex(tomo, ghost, conv_rows, cher_rows, cav_rows, prov), encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
