#!/usr/bin/env python3
"""
Single-command reproducibility entrypoint for:
  "Zone-Differentiated Flexible Interconnection and Targeted Storage Siting for
   Radial Distribution Feeders: Techno-Economic Comparison and Operational Stress Audits"

Author: Fengrong Gu (School of Electrical and Electronic Engineering,
        Nanyang Technological University, Singapore)

Usage:
  python reproduce_all.py                # Full end-to-end regeneration (Studies 1-6 + V4 Audits A-F + tables + figures + audit)
  python reproduce_all.py --fast-v4      # Re-run V4 supplemental audits A-F + regenerate tables/figures (~4 min)
  python reproduce_all.py --tables-only  # Regenerate all 14 LaTeX tables & 8 figures from frozen JSON/NPZ + run full audit (<10 s)
"""

import argparse
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable


def _run(cmd, desc):
    print(f"\n>>> [{desc}] {' '.join(cmd)}", flush=True)
    t0 = time.perf_counter()
    res = subprocess.run(cmd, cwd=ROOT)
    if res.returncode != 0:
        raise SystemExit(f"FAILED ({res.returncode}): {desc}")
    print(f"<<< [{desc}] completed in {time.perf_counter() - t0:.1f} s", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Reproduce all results, tables, figures, and audits.")
    ap.add_argument(
        "--fast-v4",
        action="store_true",
        help="Use frozen v2_summary.json for Core Studies 1-6; re-run V4 Audits A-F, tables, figures, and audit.",
    )
    ap.add_argument(
        "--tables-only",
        action="store_true",
        help="Regenerate all 14 LaTeX tables & 8 publication figures from frozen JSON/NPZ and run full audit.",
    )
    args = ap.parse_args()

    t_all = time.perf_counter()
    if not args.tables_only and not args.fast_v4:
        _run(
            [PY, "src/v2_suite.py", "--stage", "1"],
            "Core Studies 1-5 (4-feeder benchmark, DL/T 2041 screening, 33/69-bus strategies, 24-h AR(1), 416V LV)",
        )
        _run(
            [PY, "src/v2_suite.py", "--stage", "2"],
            "Core Study 6 (BESS capex phase diagram, parametric sweeps, 3 stylized tariff archetypes)",
        )

    if not args.tables_only:
        _run(
            [PY, "src/v4_stress_audits.py", "--stage", "1"],
            "V4 Audits A-E (Case 3-Zone, 22-row AC residuals, OOS local droop, DCF reconciliation, k-means contiguity, 72-h/SOC0/Student-t stress)",
        )
        _run(
            [PY, "src/v4_stress_audits.py", "--stage", "2"],
            "V4 Audit F (416V Dyn1 LV sensitivity matrix, 4-wire neutral currents, post-solve AC residuals)",
        )

    _run([PY, "src/export_v2_tables.py"], "Export all 10 main manuscript LaTeX tables")
    _run([PY, "src/build_v2_appendix_tables.py"], "Export all 4 Appendix A reproducibility & audit LaTeX tables")
    _run([PY, "src/plot_v2_figures.py"], "Generate all 8 publication figures (300 DPI PNG + vector PDF)")
    _run([PY, "src/audit_v2_all.py", "--full"], "Run automated physics, DCF closure, residual, and manuscript audit")

    print(f"\n=== REPRODUCTION COMPLETE IN {time.perf_counter() - t_all:.1f} s ===", flush=True)


if __name__ == "__main__":
    main()
