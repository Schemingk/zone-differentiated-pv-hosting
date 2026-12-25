"""
Single-Command Reproducibility Driver for:
"Ex-Ante Sensitivity-Cutset Zoning for Storage and Control Eligibility in Radial Distribution Feeders"

Usage:
  python reproduce_all.py                # Regenerate all 6 figures & 18 LaTeX tables from results/ and run forensic audit
  python reproduce_all.py --full-rerun   # Re-run all 3-feeder QPs, Oracle, Reconfig, 450-draw MC, stochastic & 5-yr ERA5 audits
"""

import argparse
import os
import subprocess
import sys

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(ROOT_DIR, "src")


def _run(cmd, env=None):
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=ROOT_DIR, env=env, check=True)


def main():
    ap = argparse.ArgumentParser(description="Reproduce manuscript tables, figures, and forensic audits.")
    ap.add_argument(
        "--full-rerun",
        action="store_true",
        help="Re-execute all optimizations, 174-state Oracle, 450-draw MC, unclamped stochastic, and 5-yr ERA5 audits.",
    )
    ap.add_argument("--workers", type=int, default=4, help="Parallel worker processes for Monte Carlo runs.")
    args = ap.parse_args()

    py = sys.executable
    env = os.environ.copy()
    env["PYTHONPATH"] = SRC_DIR + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

    if args.full_rerun:
        _run([py, "-u", os.path.join(SRC_DIR, "run_all.py"), "--all", "--workers", str(args.workers)], env=env)

    _run([py, "-u", os.path.join(SRC_DIR, "figures.py")], env=env)
    _run([py, "-u", os.path.join(SRC_DIR, "tables.py")], env=env)
    _run([py, "-u", os.path.join(SRC_DIR, "audit.py")], env=env)
    print("\n=== ALL FIGURES, TABLES, AND FORENSIC AUDITS PASSED (0 ERRORS) ===")


if __name__ == "__main__":
    main()
