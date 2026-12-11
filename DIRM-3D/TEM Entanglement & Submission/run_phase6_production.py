#!/usr/bin/env python3
"""
DIRM-3D Phase 6 Checkpointed GPU/CPU Production Runner
Target Archive Layout: code/scripts/run_phase6_production.py
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

SUITE = Path(__file__).resolve().parents[1] / "src" / "dirm3d_tem_entanglement_suite.py"


def run_step(args: list[str], out_dir: Path) -> None:
    cmd = [sys.executable, str(SUITE)] + args
    print(f"[RUN] {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=str(out_dir), check=True)
    assert proc.returncode == 0


def main() -> int:
    out_dir = Path("results/phase6_utem_v4")
    out_dir.mkdir(parents=True, exist_ok=True)

    run_step(["verify", "--quick"], out_dir)
    run_step(["tomography", "--N", "64", "--vz", "1.256", "--json-out", "table_01_tomography_80kev_N64.json"], out_dir)
    run_step(["convergence", "--resolutions", "32", "64", "--velocities", "0.8", "1.256", "1.738", "--csv-out", "table_02_lattice_dispersion_convergence.csv"], out_dir)
    run_step(["cherenkov", "--N", "64", "--out-prefix", "table_03_cherenkov_threshold_N64"], out_dir)
    run_step(["cavity", "--N", "64", "--out-prefix", "table_04_cavity_memory_2d_N64"], out_dir)
    run_step(["ghost", "--N", "64", "--out-prefix", "table_05_bremsstrahlung_ghost_N64"], out_dir)

    prov = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "python": sys.version,
        "platform": platform.platform(),
        "critical_cavity_boundary": [{"gamma_2": 0.0265, "cavity_Q": 100.0, "dt_crit_over_T0": 0.61}],
    }
    (out_dir / "production_run_provenance.json").write_text(json.dumps(prov, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] All checkpointed artifacts written to {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
