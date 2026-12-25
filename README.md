# Ex-Ante Sensitivity-Cutset Zoning for Storage and Control Eligibility in Radial Distribution Feeders

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Complete simulation code, exact network parameters, 5-year historical ECMWF ERA5 meteorological reanalysis data (2019–2023), frozen result CSVs, LaTeX manuscripts, and reproduction scripts for:

> **Fengrong Gu**, *"Ex-Ante Sensitivity-Cutset Zoning for Storage and Control Eligibility in Radial Distribution Feeders"*, School of Electrical and Electronic Engineering, Nanyang Technological University, Singapore (`fengrong.gu@e.ntu.edu.sg`).

---

## Key Contributions & Verified Results

1. **Binary Ex-Ante Radial Sensitivity-Cutset (RSC) Zoning (`src/zoning.py`)**:
   - Partitions balanced radial MV feeders into a root-connected Stiff-Exempt zone ($\mathcal{G}$) and Managed zone ($\mathcal{M}$) in **1.1–2.0 ms** using one prospective nonlinear AC power flow, a thermal screen ($\tau_{\mathrm{th}}=0.95$), root-connectedness closure, and iterative inter-zone voltage-coupling peeling ($\Delta U_c^{\max}=4$ mV).
   - Proves **Lemma 1** (Radial Cutset Uniformity) and **Proposition 1** (Constructive Primal-Projection Global Upper Bound $\mathcal{R}^{\mathrm{QP}}(\mathcal{G}) \le \overline{\mathcal{R}}(\mathcal{G})$), certified with **0 violations across 1,415/1,415** reference, ablation, and Monte Carlo evaluations—contrasting against naive first-order dual linearization, which fails to bound global regret from either side.

2. **Three-Tier Benchmarks & Co-Primary Dual Valuation (`src/planning.py`)**:
   - Evaluates 12 strategies spanning **Tier 0** (`Rigid`, `OLTC-2step`, targeted minimum-cost `Reconductoring-MinCost`), **Tier 1** zero-telemetry autonomous IEEE Std 1547-2018 Cat. B (`Fixed-PF95`, `VoltWatt-Only`, `Local-VV`, `Local-VV+VW`, `OLTC+Local-VV`), and **Tier 2** telemetered managed access (`Mand-Uniform`, `Mand-Zonal`, `Zonal-Ctrl`, `Opt-Zonal`, `OLTC+RSC-Zonal`, `Opt-All`).
   - Reports **Wholesale-Only (Zero Retail Transfer)** and **Uniform Retail TOU (2.7:1)** side by side across **IEEE-33 (12.66 kV)**, **IEEE-69 (12.66 kV)**, and **Oberrhein-108 (20 kV, Substation 319 subnetwork from pandapower `mv_oberrhein`)**, plus **Compressed Retail 2.0:1** on the BESS capex phase transition (crossover shifts from ~0.79 to ~1.03 and ~1.23 CNY/Wh on IEEE-33).
   - Solves **Self-Interested Investor Best-Response Equilibria** showing uncoordinated investors inflict **0.39–1.89 M CNY** of extra DSO $I^2R$ losses while blunt 40% storage floors reduce *both* Investor NPV and Combined NPV on every feeder and tariff.

3. **Exact 174-State Oracle, 450-Draw Monte Carlo & Tie-Switch Reconfiguration (`src/zoning.py`, `src/montecarlo.py`)**:
   - Exhaustive enumeration of all **174** root-connected contiguous partitions on IEEE-33: `RSC-8mV` achieves **Rank 14/174** (Wholesale, 1.3% gap) and **Rank 5/174** (Retail, 0.34% gap); `RSC-4mV` cuts coupling by 57% and regret by 6.4x.
   - **300-draw Wholesale + 150-draw Retail** randomized queue-aware Monte Carlo against six same-information comparators (`RSC-NoPeel`, `Uprosp-Thresh`, `kMeans`, `Modularity` [Chai et al., 2018], `Spectral` [Sánchez-García et al., 2014], `Ubase-Blind`): RSC preserves **100% root-connectedness** and reduces 95th-percentile operational regret by **3.3x–5.0x**.
   - N-0 peak-load-feasible Oberrhein tie-switch reconfiguration tests (`Reconfig-1`: invariant, Jaccard = 1.000; `Reconfig-2`: 47 shifted buses, Jaccard = 0.365, re-executing RSC in <2 ms reduces Retail regret from 0.538 to 0.170 M CNY).

4. **Exact $\mathrm{CVaR}_{95}$ Stochastic Audit & Paired 5-Year Real ERA5 Validation (`src/stochastic_and_era5.py`)**:
   - $N=1{,}000$ coupled AR(1) Gaussian & heavy-tailed Student-$t(4)$ trajectories using exact Rockafellar–Uryasev $\mathrm{CVaR}_{95}$: pairing 1-h forecast DOE with an autonomous IEEE 1547-2018 `Local VV+VW` backstop (**Hybrid**) achieves **0.0% VVP and 0.00 mV $\mathrm{CVaR}_{95}$** across both Retail and Wholesale plans.
   - Paired 5-year historical ECMWF ERA5 validation (**2019–2023; 43,824 h/site**, Nanjing & Karlsruhe/Oberrhein; 210 strategy-year causal continuous-SOC AC-PF runs): `Opt-Zonal` beats `Opt-All` on **30/30** feeder–tariff–year pairs (`+0.11` to `+1.20 M CNY`) with **0.0 h/yr** residual violations, while candidly revealing climatic BESS over-sizing on Oberrhein Retail under lower German irradiance.

---

## Repository Layout

```text
├── manuscripts/
│   ├── paper_en.pdf              # Compiled main manuscript (Elsevier EPSR 5p twocolumn, 18 pp.)
│   ├── paper_en.tex              # Main LaTeX source
│   ├── supplementary.pdf         # Compiled Supplementary Material (7 pp., Tables S1–S6)
│   ├── supplementary.tex         # Supplementary LaTeX source
│   └── references.bib            # BibTeX database (47 references)
├── src/
│   ├── feeders.py                # IEEE-33, IEEE-69, Oberrhein-108 network builders & exact AC-PF
│   ├── zoning.py                 # Binary RSC, 6 comparators, 174-state Oracle, Oberrhein reconfiguration
│   ├── planning.py               # 120-h LinDistFlow QP, Prop. 1 bound, IEEE 1547 droop, Investor equilibria
│   ├── montecarlo.py             # Queue-aware parallel Monte Carlo engine
│   ├── stochastic_and_era5.py    # Exact Rockafellar-Uryasev CVaR95 & 5-year causal ERA5 evaluator
│   ├── stochastic_utils.py       # Clopper-Pearson CI & correlated AR(1) generator
│   ├── run_all.py                # Modular experiment orchestration CLI
│   ├── tables.py                 # Automated LaTeX table generator (Tables 1–9 & S1–S6)
│   ├── figures.py                # Publication figure generator (Figs. 1–6, PDF + 300-DPI PNG)
│   └── audit.py                  # Strict forensic verifier (0.1 mV AC-PF, Prop. 1, LaTeX logs)
├── results/                      # All 22 frozen numerical CSVs (incl. 87,648-row ERA5 weather dataset)
├── figures/                      # All 6 vector PDF and 300-DPI PNG figures
├── tables/                       # All 15 generated LaTeX table files
├── reproduce_all.py              # One-command audit & figure/table reproduction driver
└── requirements.txt              # Pinned Python 3.12 dependencies
```

---

## Quick Reproduction

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Fast mode (~15 s): regenerate all 6 figures & 15 LaTeX tables from frozen results/ and run strict forensic audit
python reproduce_all.py

# Full rerun from scratch (re-solves all QPs, exact 174-state Oracle, 450-draw MC, stochastic & 5-yr ERA5 audits)
python reproduce_all.py --full-rerun --workers 4
```

To recompile the manuscripts locally:

```bash
cd manuscripts
pdflatex paper_en && bibtex paper_en && pdflatex paper_en && pdflatex paper_en
pdflatex supplementary && bibtex supplementary && pdflatex supplementary && pdflatex supplementary
```

## License

MIT License — see [LICENSE](LICENSE).
