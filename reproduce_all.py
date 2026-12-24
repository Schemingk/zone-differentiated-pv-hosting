#!/usr/bin/env python3
"""
Single-command reproducibility entrypoint (V5) for:
  "Zone-Differentiated Flexible Interconnection and Targeted Storage Siting for
   Radial Distribution Feeders: Techno-Economic Comparison and Operational Stress Audits"

Author: Fengrong Gu (School of Electrical and Electronic Engineering,
        Nanyang Technological University, Singapore)

Usage:
  python reproduce_all.py                # Full end-to-end regeneration (Studies 1-6 + Audits A-F + tables + figures + audit)
  python reproduce_all.py --fast-audits  # Re-run V5 supplemental audits A-F + regenerate tables/figures (~7 min)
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
    ap = argparse.ArgumentParser(description="Reproduce all V5 results, tables, figures, and audits.")
    ap.add_argument(
        "--fast-audits", "--fast-v4",
        dest="fast_audits",
        action="store_true",
        help="Use frozen v2_summary.json for Core Studies 1-6; re-run Audits A-F, tables, figures, and audit.",
    )
    ap.add_argument(
        "--tables-only",
        action="store_true",
        help="Regenerate all 14 LaTeX tables & 8 publication figures from frozen JSON/NPZ and run full audit.",
    )
    args = ap.parse_args()

    t_all = time.perf_counter()
    if not args.tables_only and not args.fast_audits:
        _run(
            [PY, "src/v2_suite.py", "--stage", "1"],
            "Core Studies 1-4 (4-feeder benchmark, DL/T 2041 screening, 33/69-bus brownfield strategies, full-24h AC stochastic)",
        )
        _run(
            [PY, "src/v2_suite.py", "--stage", "2"],
            "Core Study 5 (907-bus discrete 1-ph 416V Dyn1 LV neutral-capped VUF-SOCP)",
        )
        _run(
            [PY, "src/v2_suite.py", "--stage", "3"],
            "Core Study 6 (BESS capex phase diagram, parametric sweeps, 3 stylized tariff archetypes + CSV/JSON/NPZ export)",
        )

    if not args.tables_only:
        _run(
            [PY, "src/v4_stress_audits.py", "--stage", "1"],
            "Audits A-E (2x2 factorial & 24-schedule AC residuals, OOS local droop, 9-QP DCF reconciliation, repaired zoning & bus rules, full 24h/72h stochastic)",
        )
        _run(
            [PY, "src/v4_stress_audits.py", "--stage", "2"],
            "Audit F (Discrete 1-ph 416V Dyn1 LV sensitivity matrix, true 10% phase-ID error & neutral SOC bounds)",
        )

    _run([PY, "src/export_v2_tables.py"], "Export all 10 main manuscript LaTeX tables")
    _run([PY, "src/build_v2_appendix_tables.py"], "Export all 4 Appendix A reproducibility & audit LaTeX tables")
    _run([PY, "src/plot_v2_figures.py"], "Generate all 8 publication figures (300 DPI PNG + vector PDF)")
    _run([PY, "src/audit_v2_all.py", "--full"], "Run automated V5 physics, brownfield, DCF closure, AC residual, and manuscript-to-JSON audit")

    print(f"\n=== V5 REPRODUCTION COMPLETE IN {time.perf_counter() - t_all:.1f} s ===", flush=True)


if __name__ == "__main__":
    main()
