# Ex-Ante Sensitivity-Cutset Zoning for Storage and Control Eligibility in Radial Distribution Feeders

Official code, ERA5 weather datasets, simulation outputs, publication figures, and LaTeX manuscripts for:

> **Ex-Ante Sensitivity-Cutset Zoning for Storage and Control Eligibility in Radial Distribution Feeders**  
> Fengrong Gu  
> *School of Electrical and Electronic Engineering, Nanyang Technological University, Singapore*  
> Target Journal: *Sustainable Energy, Grids and Networks (SEGAN)*

---

## Overview

Distribution system operators (DSOs) face a core eligibility decision when screening medium-voltage (MV) photovoltaic (PV) interconnection queues: which electrically stiff upstream applicants can be fast-tracked without supervisory telemetry or storage mandates (Tier 0), which require only zero-telemetry autonomous IEEE 1547-2018 local inverter droop (Tier 1), and which require coordinated Tier-2 dynamic operating envelopes (DOEs) and optional PV-coupled battery energy storage (BESS).

This repository implements the complete **Multi-Hour Ex-Ante Radial Sensitivity-Cutset (RSC)** zoning framework, its theoretical regret certification, and six empirical validation layers across three radial MV feeders (**IEEE-33** 12.66 kV, **IEEE-69** 12.66 kV, and **Oberrhein-108** 20 kV German underground cable network extracted from `pandapower mv_oberrhein`).

All voltage tolerances, coupling caps, and tail overshoots are strictly expressed in **milli-per-unit** (`1 mp.u. = 1e-3 p.u. = 0.1%` of nominal voltage, corresponding to `12.66 V` on 12.66 kV feeders and `20.0 V` on 20 kV feeders).

### Key Technical Components

1. **Multi-Hour Ex-Ante RSC Zoning & Coupling Peeling (`src/zoning.py`)**
   - Screens a 5-hour ERA5-calibrated critical snapshot set via batched exact nonlinear AC power flow in **3.3–11.8 ms** (~1,500–2,200× faster than a 120-h planning QP).
   - Enforces root-connected administrative contiguity of the Stiff-Exempt zone ($\mathcal{G}$) and peels upstream boundary buses until linearized inter-zone coupling obeys $\Delta U_c^{\max} = 4\,\text{mp.u.}$ (`50.6 V` at 12.66 kV; `80.0 V` at 20 kV), with exact AC linearization errors below `0.25 mp.u.`
   - Verified across a complete **90-cell parameter ablation**, an **exhaustive 174-state contiguous Oracle** on IEEE-33, and **N-0 tie-switch reconfiguration tests** on Oberrhein-108 (100% topology invariance at `4 mp.u.`).

2. **Convex QP Planning, Proposition 1 Regret Bound & Investor Variational GNE (`src/planning.py`)**
   - Self-contained strictly convex quadratic program (Clarabel, `tol_feas=1e-6`) with exact inscribed inverter chord polygons, 8-sided branch thermal octagons, PV-coupled BESS dynamics, strict exact AC-PF verification (`<= 0.1 mp.u.`), and verified continuous complementarity (`< 1e-6 MW`, zero artificial battery energy burning).
   - Evaluates **14 strategies** across hardware reinforcement (`Reconductoring-MinCost` $k \in \{0,\dots,12\}$), Tier 0 (`Rigid`, `OLTC-2step`), Tier 1 (`Fixed-PF95`, `VoltWatt-Only`, `Local-VV`, `Local-VV+VW`, `RSC-T0+T1`, `OLTC+Local-VV`), and Tier 2 (`Zonal-Ctrl`, `Opt-Zonal`, `RSC-T1Floor+DOE`, `OLTC+RSC-Zonal`, `Opt-All`, `Mand-Uniform`, `Mand-Zonal`).
   - Dual co-primary valuations (**Wholesale-Only** and **Uniform Retail TOU** at 1.30 and 0.80 CNY/Wh), **Whole-Site PCC vs. New-PV-Only** legacy inverter retrofit sensitivity, native **German EUR** sensitivity on Oberrhein-108, and **Investor Variational Generalized Nash Equilibrium (`VGNE-*`)** under uniform shadow-price congestion rationing.
   - Evaluates Proposition 1 on its substantive metrics: **83.8% (1,206/1,440)** pure closed-form Step-2 feasibility (`< 1 ms` without an auxiliary QP), **1.04×** pooled median upper-bound tightness, and exact AC–QP discrepancy $|\mathcal{R}^{\mathrm{AC}} - \mathcal{R}^{\mathrm{QP}}|$.

3. **450-Draw Randomized Queue Monte Carlo Audit (`src/montecarlo.py`)**
   - Benchmarks 8 zoning methods across **300 Wholesale-Only** (100/feeder) and **150 Uniform Retail TOU** (50/feeder) randomized brownfield/queue draws with transparent `n_feas / n_base_feas` denominators (100% feasibility for every queue-aware method).
   - Demonstrates that coupling peeling acts as **post-telemetry tail-risk insurance**, reducing worst-5% `CVaR5` NetGain losses by **5.0–5.1×** versus threshold zoning on resistive 12.66 kV feeders, complemented by a multi-feeder coupling-cap Pareto sweep ($\Delta U_c^{\max} \in \{2, 4, 6, 8, 12, \infty\}\,\text{mp.u.}$).

4. **Unclamped Stochastic Risk Audit & Strictly Out-of-Sample ERA5 Validation (`src/stochastic_and_era5.py`)**
   - Audits $N = 1{,}000$ AR(1) Gaussian, heavy-tailed Student-$t(4)$, and negatively correlated PV–load forecast trajectories with completely **unclamped (0–100%) Forecast-DOE** and a damped ($\alpha = 0.12$) **Hybrid DOE + Local IEEE 1547-2018 VV+VW** override (`0.0%` VVP, `CVaR95 = 0.00 mp.u.`, max fixed-point residual `1.0e-5 p.u.`).
   - Calibrates representative planning days strictly on **2019–2020 ECMWF ERA5** data and evaluates all tiers chronologically across **2019–2023 (43,824 h/site)**, isolating **2021–2023 (26,280 h/site)** as a strictly out-of-sample holdout set using causal closed-form VVO and PV-coupled Forecast-MPC at both 1.30 and 0.80 CNY/Wh.

---

## Repository Structure

```text
├── manuscripts/
│   ├── paper_en.tex            # Main manuscript (Elsevier SEGAN two-column LaTeX)
│   ├── paper_en.pdf            # Compiled main manuscript PDF (17 pages)
│   ├── supplementary.tex       # Supplementary Material (proofs, formulations, Tables S1–S9)
│   ├── supplementary.pdf       # Compiled Supplementary Material PDF (14 pages)
│   └── references.bib          # Clean BibTeX bibliography
├── src/
│   ├── feeders.py              # IEEE-33, IEEE-69, and Oberrhein-108 network builders & AC-PF
│   ├── era5_calibration.py     # ERA5 2019–2020 representative-day calibration & hourly loaders
│   ├── zoning.py               # Multi-hour RSC zoning, peeling, 174-state Oracle, reconfiguration
│   ├── planning.py             # Convex QP planner, Prop. 1 bound, VGNE, reconductoring, EUR tests
│   ├── montecarlo.py           # 450-draw MC queue audit & coupling-cap Pareto sweep
│   ├── stochastic_and_era5.py  # Unclamped stochastic audit & 5-year/OOS chronological ERA5 engine
│   ├── run_all.py              # End-to-end experiment runner
│   ├── figures.py              # Generates Figures 1–6 (PDF + 300 DPI PNG)
│   ├── tables.py               # Generates all 18 LaTeX tables (Main Tables 1–9, Supp Tables S1–S9)
│   ├── audit.py                # Automated forensic unit, AC-PF, complementarity, and LaTeX verifier
│   └── ...                     # Radial DistFlow, economics, and statistical helper modules
├── results/                    # ERA5 weather series (2019–2023) and 31 canonical simulation CSVs
├── figures/                    # All 6 publication-grade figures (PDF + PNG)
├── tables/                     # All 18 generated LaTeX tables
├── reproduce_all.py            # Single-command figure/table regeneration and forensic verification
├── requirements.txt            # Python dependencies
└── LICENSE                     # MIT License
```

---

## Quick Start & Reproducibility

### 1. Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Fast Verification (Regenerate All 6 Figures, 18 Tables & Run Forensic Audit)

```bash
python reproduce_all.py
```

### 3. Full End-to-End Experiment Re-Execution

```bash
python reproduce_all.py --full-rerun --workers 4
```

### 4. Compile LaTeX Manuscripts and Run LaTeX Hygiene Audit

```bash
cd manuscripts
pdflatex paper_en.tex && bibtex paper_en && pdflatex paper_en.tex && pdflatex paper_en.tex
pdflatex supplementary.tex && bibtex supplementary && pdflatex supplementary.tex && pdflatex supplementary.tex
cd ..
PYTHONPATH=src python src/audit.py --latex
```

---

## License

This project is released under the [MIT License](LICENSE).
