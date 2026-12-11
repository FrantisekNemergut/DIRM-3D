#!/usr/bin/env python3
"""
DIRM-3D Submission Package Same-Filesystem Atomic Updater
Target Archive Layout: code/scripts/update_dirm3d_submission_package.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import List


def detect_archive_root(extract_dir: Path) -> Path:
    entries = [p for p in extract_dir.iterdir() if p.name != "__MACOSX"]
    if len(entries) == 1 and entries[0].is_dir():
        return entries[0]
    return extract_dir


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def write_sha256sums(root_dir: Path) -> None:
    sums_path = root_dir / "SHA256SUMS.txt"
    lines: List[str] = []
    for file_path in sorted(root_dir.rglob("*")):
        if file_path.is_file() and file_path.name != "SHA256SUMS.txt":
            rel = file_path.relative_to(root_dir).as_posix()
            lines.append(f"{sha256_file(file_path)}  {rel}")
    sums_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def package_and_verify(
    zip_path: Path,
    suite_src: Path,
    tikz_src: Path,
    populator_src: Path,
    full_verify: bool = False,
) -> Path:
    for p in (zip_path, suite_src, tikz_src, populator_src):
        if not p.exists():
            raise FileNotFoundError(f"Required input not found: {p}")

    # Stage inside zip_path.parent so os.replace() is guaranteed same-filesystem atomic
    target_parent = zip_path.resolve().parent
    with tempfile.TemporaryDirectory(prefix=".dirm3d_stage_", dir=str(target_parent)) as tmp:
        tmp_dir = Path(tmp)
        extract_dir = tmp_dir / "extracted"
        extract_dir.mkdir(parents=True, exist_ok=True)

        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)
        root_dir = detect_archive_root(extract_dir)

        target_suite = root_dir / "code" / "src" / "dirm3d_tem_entanglement_suite.py"
        target_pop = root_dir / "code" / "scripts" / "populate_latex_from_results.py"
        target_tikz = root_dir / "figures" / "fig_hopfion_nanoprism_entanglement.tex"

        target_suite.parent.mkdir(parents=True, exist_ok=True)
        target_pop.parent.mkdir(parents=True, exist_ok=True)
        target_tikz.parent.mkdir(parents=True, exist_ok=True)

        shutil.copy2(suite_src, target_suite)
        shutil.copy2(populator_src, target_pop)
        shutil.copy2(tikz_src, target_tikz)

        # Run Phase 6 verification gate
        cmd_v = [sys.executable, str(target_suite), "verify"] + ([] if full_verify else ["--quick"])
        p1 = subprocess.run(cmd_v, cwd=str(root_dir), capture_output=True, text=True)
        if p1.returncode != 0:
            raise RuntimeError(f"Phase 6 verification gate failed:\n{p1.stdout}\n{p1.stderr}")

        # Run original celestial tests if present
        celestial_test = root_dir / "code" / "tests" / "test_celestial_mellin.py"
        if celestial_test.exists():
            cmd_c = [sys.executable, "-m", "pytest", "-v", "-p", "no:cacheprovider", str(celestial_test)]
            p2 = subprocess.run(cmd_c, cwd=str(root_dir / "code"), capture_output=True, text=True)
            if p2.returncode != 0:
                raise RuntimeError(f"Celestial tests failed:\n{p2.stdout}\n{p2.stderr}")

        write_sha256sums(root_dir)

        backup_path = zip_path.with_suffix(".bak.zip")
        shutil.copy2(zip_path, backup_path)

        staged_zip = tmp_dir / "staged_release.zip"
        with zipfile.ZipFile(staged_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zout:
            for item in sorted(extract_dir.rglob("*")):
                if item.is_file():
                    zout.write(item, arcname=item.relative_to(extract_dir).as_posix())

        os.replace(str(staged_zip), str(zip_path))
        print(f"[SUCCESS] Atomically replaced {zip_path} (SHA-256: {sha256_file(zip_path)})")
        return zip_path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip", type=Path, required=True)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--tikz", type=Path, required=True)
    parser.add_argument("--populator", type=Path, required=True)
    parser.add_argument("--full-verify", action="store_true")
    args = parser.parse_args()

    package_and_verify(args.zip, args.suite, args.tikz, args.populator, args.full_verify)
    return 0


if __name__ == "__main__":
    sys.exit(main())
