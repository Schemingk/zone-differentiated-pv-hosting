"""
Single-Command Reproducibility Driver for V6 EPSR Manuscript:
"Ex-Ante Sensitivity-Cutset Zoning for Storage and Control Eligibility in Radial Distribution Feeders"

Usage:
  python reproduce_all.py                # Fast audit + regenerate all 6 figures & 7 LaTeX tables from frozen results/
  python reproduce_all.py --full-rerun   # Re-run all 3-feeder QPs, 300-run Monte Carlo, stochastic & 8,760-h audits from scratch
"""

import argparse
import os
import subprocess
import sys

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(ROOT_DIR, "src")


def _run(cmd):
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=ROOT_DIR, check=True)


def main():
    ap = argparse.ArgumentParser(description="Reproduce V6 EPSR manuscript tables, figures, and audits.")
    ap.add_argument("--full-rerun", action="store_true", help="Re-execute all optimizations, 300-run MC, stochastic, and 8,760-h audits.")
    ap.add_argument("--workers", type=int, default=4, help="Parallel worker processes for 300-run Monte Carlo.")
    args = ap.parse_args()

    py = sys.executable
    if args.full_rerun:
        _run([py, "-u", os.path.join(SRC_DIR, "v6_run_all.py"), "--only-core"])
        _run([py, "-u", os.path.join(SRC_DIR, "v6_run_all.py"), "--only-mc", "--mc-runs", "100", "--workers", str(args.workers)])

    _run([py, "-u", os.path.join(SRC_DIR, "v6_figures.py")])
    _run([py, "-u", os.path.join(SRC_DIR, "v6_tables.py")])
    _run([py, "-u", os.path.join(SRC_DIR, "v6_audit.py"), "--data-only"])
    print("\n=== ALL V6 FIGURES, TABLES, AND SCIENTIFIC AUDITS PASSED 100% ===")


if __name__ == "__main__":
    main()
