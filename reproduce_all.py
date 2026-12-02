#!/usr/bin/env python3
"""Standalone one-command reproducibility check for the GitHub release."""
import os
import pathlib
import py_compile
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent
FIG_DIR = ROOT / "figures"
SRC_DIR = FIG_DIR / "src"
PIPELINE_DIR = ROOT / "code" / "pipeline"
OUT_DIR = pathlib.Path(os.environ.get("FIG_OUT", ROOT / "repro_check_out"))


def run_step(cmd, cwd, env=None):
    print(f"[RUN] {' '.join(cmd)}")
    res = subprocess.run(cmd, cwd=str(cwd), env=env, capture_output=True, text=True)
    if res.returncode != 0:
        print(res.stdout)
        print(res.stderr, file=sys.stderr)
        raise RuntimeError(f"Command failed ({res.returncode}): {' '.join(cmd)}")
    if res.stdout.strip():
        print(res.stdout.strip())


def main():
    py = sys.executable
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=== 1. Checking syntax of code/pipeline/ scripts ===")
    py_files = sorted(PIPELINE_DIR.rglob("*.py"))
    for pf in py_files:
        py_compile.compile(str(pf), doraise=True)
    print(f"  OK: {len(py_files)} pipeline Python files compiled cleanly.")

    print("\n=== 2. Rebuilding Figure 2 & Figures 3-5 tables ===")
    run_step([py, str(SRC_DIR / "build_fig2_data.py")], cwd=FIG_DIR)
    run_step([py, str(SRC_DIR / "build_fig345_data.py")], cwd=FIG_DIR)

    print(f"\n=== 3. Regenerating Figures 1-5 into {OUT_DIR} ===")
    env = os.environ.copy()
    env["FIG_OUT"] = str(OUT_DIR)
    for n in range(1, 6):
        run_step([py, str(SRC_DIR / f"make_figure{n}.py")], cwd=FIG_DIR, env=env)
        pdf_out = OUT_DIR / f"Figure{n}.pdf"
        assert pdf_out.is_file() and pdf_out.stat().st_size > 10_000, f"Missing/empty {pdf_out}"
        print(f"  OK: {pdf_out.name} ({pdf_out.stat().st_size / 1024:.1f} KB)")

    print("\n=== ALL GITHUB REPRODUCIBILITY CHECKS PASSED ===")


if __name__ == "__main__":
    main()
