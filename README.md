# Zone-Differentiated Flexible Interconnection and Targeted Storage Siting for Radial Distribution Feeders

Executable code, frozen datasets, per-bus capacity exports, LaTeX tables, and publication figures for:

> **Zone-Differentiated Flexible Interconnection and Targeted Storage Siting for Radial Distribution Feeders: Techno-Economic Comparison and Operational Stress Audits**  
> Fengrong Gu, School of Electrical and Electronic Engineering, Nanyang Technological University, Singapore  
> *Submitted to Electric Power Systems Research (Elsevier)*

## Key Modeling & Audit Guarantees (V5 Release)

- **Brownfield Existing-PV Preservation:** Every brownfield strategy enforces $C_j^{\mathrm{PV,existing}} \le C_j^{\mathrm{PV}} \le \bar{C}_j^{\mathrm{PV}}$ at every candidate bus (verified on all 297 bus-strategy entries in `results_v2/v5_bus_capacities.csv`). Under baseline PV, rigid unity-PF Case 1 is infeasible ($1.0941$ / $1.0702$ p.u.); Case 1-GF ($C_j \ge 0$) is retained explicitly as a greenfield lower reference.
- **Per-Site $\le 5\%$ Annual Curtailment:** `src/strategies.py` matches Eq. (A.3) verbatim, enforcing $\le 5\%$ annual curtailment individually at every flexible PV bus alongside aggregate curtailment reporting.
- **Complete $2\times 2$ Control $\times$ Siting Factorial:** Cases 3-Zone, 3, 7, **7-AllControl** (all PV Q+DOE, BESS restricted to Yellow+Red), and 6 isolate Green-zone active-control exemptions ($\le 0.24\%$, $\le 0.07$ M CNY) from Green-zone BESS eligibility (94.1% / 96.7% of the Case 7--Case 6 gap).
- **Combined Investor–DSO NPV & Wear Sensitivity:** Reconciles **all 9 IEEE 33-bus QP strategies** to $\le 1.0\times 10^{-8}$ M CNY algebraic closure (`results_v2/v4_tab_cashflow_reconciliation.csv`), including explicit sensitivity treating the 0.02 CNY/kWh dispatch regularizer as a cash expense.
- **Zoning Sensitivity & Ex-Ante Bus Comparators:** Audits contiguous-repaired $k=2\text{--}6$ economic regret vs. Cases 4 and 6, Tight/Base/Loose threshold sweeps on **repaired** $k=3$ and $k=4$ (`results_v2/v5_tab_repaired_thresholds.csv`), and four ex-ante bus-level voltage/$R_{jj}$ comparators (`results_v2/v5_tab_bus_comparators.csv`).
- **Full-Horizon 24-h & 72-h Nonlinear AC Stochastic Audits:** Evaluates nonlinear AC power flow on **every hour** (including non-solar night/evening hours) across all 5 constraint families (`OverV`, `UnderV`, `Thermal`, `SubRev`, `InvS`), enforces pre/post-recourse inverter nameplate clamping (`HW_Clip` logged separately from network curtailment), computes matched ratio-of-sums bootstrap 95% CIs and paired fallback-to-closed-loop ratio CIs, and tracks both partial (`Any`) and fleet-wide (`All`) $\ge 89.5\%$ SOC saturation.
- **Discrete Single-Phase 416 V Dyn1 LV Audit:** Models all 55 homes as discrete single-phase rooftop PV (`PhA=21, PhB=19, PhC=15`), enforces explicit convex neutral-current SOC bounds ($1.5 I_{\mathrm{leg}}$ standard vs. $2.5 I_{\mathrm{leg}}$ oversized) in proximal trust-region VUF-SOCP ($\max|\Delta u| < 10^{-4}$ and linearization residual $< 10^{-4}$ p.u. across all skews 0%–+40%), and implements true 10% phase-ID mislabeling without altering physical feeder injections.

## Quickstart Reproduction

Tested on **Python 3.12** (Ubuntu 24.04, Intel Xeon 2.30 GHz, OpenBLAS).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Fast check (< 10 s): regenerate all 14 LaTeX tables & 8 figures from frozen JSON/NPZ + run full audit
python reproduce_all.py --tables-only

# 2. Re-run V5 supplemental stress & audit experiments (~7 min) + regenerate tables/figures + audit
python reproduce_all.py --fast-audits

# 3. Full end-to-end regeneration from scratch (Core Studies 1-6 + Audits A-F + tables + figures + audit)
python reproduce_all.py
```

### Compiling the LaTeX Manuscript

```bash
cd manuscripts
pdflatex -interaction=nonstopmode paper_en.tex
bibtex paper_en
pdflatex -interaction=nonstopmode paper_en.tex
pdflatex -interaction=nonstopmode paper_en.tex
```

## Repository Structure

```text
.
├── reproduce_all.py              # Single-command reproduction entrypoint
├── requirements.txt              # Exact pinned Python 3.12 dependencies
├── LICENSE                       # MIT License
├── src/
│   ├── network_model.py          # Adapted IEEE 33-bus (12.66 kV) testbed, 5-day 120-h PV/load arrays
│   ├── ieee69_model.py           # Adapted MATPOWER IEEE 69-bus (12.66 kV) parser & testbed
│   ├── matpower_case69.m         # Standard MATPOWER 69-bus radial feeder data
│   ├── fast_hc.py                # Matrix DistFlow, vectorized LCLDF, batched Z-bus BFS, proportional HC
│   ├── warning_model.py          # DL/T 2041-2025 Cl. 6.3-8.6 & complementary feeder-zone screening
│   ├── economics.py              # Unified CRF / 25-yr DCF & Combined Investor-DSO NPV accounting
│   ├── strategies.py             # Convex multi-period brownfield QP (per-site <=5% curt.) & nonlinear AC-PF
│   ├── lv_threephase_v2.py       # 907-bus discrete 1-ph 416 V Dyn1 LV proximal VUF-SOCP (1.5/2.5 I_leg caps)
│   ├── v2_suite.py               # Core Studies 1-6 runner (v2_summary.json, v2_plot_cache.npz, v5_bus_capacities.csv)
│   ├── v4_stress_audits.py       # Audits A-F runner (v4_extras.json, v4_tab_*.csv, v5_tab_*.csv)
│   ├── export_v2_tables.py       # Exports all 10 main LaTeX tables
│   ├── build_v2_appendix_tables.py # Exports all 4 Appendix A reproducibility & audit LaTeX tables
│   ├── plot_v2_figures.py        # Generates all 8 publication figures (300 DPI PNG + vector PDF)
│   ├── plotting_style.py         # Publication matplotlib theme & colorblind-safe Okabe-Ito palette
│   ├── audit_v2_all.py           # Automated V5 physics, brownfield, DCF closure, AC residual & JSON-to-TeX linter
│   └── print_v2_key_numbers.py   # Utility to print key summary metrics from frozen JSON
├── results_v2/
│   ├── v2_summary.json           # Frozen Core Studies 1-6 outputs
│   ├── v2_plot_cache.npz         # Frozen plotting arrays (profiles, trajectories, phasors)
│   ├── v4_extras.json            # Frozen Audits A-F outputs
│   ├── v5_bus_capacities.csv     # Per-bus installed PV & BESS capacities across all feasible strategies
│   ├── *.csv                     # 23 frozen CSV result tables (v2_tab*, v4_tab_*, v5_tab_*)
│   └── tables/*.tex              # 14 auto-generated modular LaTeX tables (Tables 3-13, A.14-A.17)
├── figures/v2/                   # All 8 publication figures (PNG + vector PDF)
└── manuscripts/
    ├── paper_en.tex              # Elsevier elsarticle (5p, twocolumn) V5 LaTeX manuscript
    ├── references.bib            # 38 verified BibTeX references (incl. Moring, Jang, Ozay, Mathieu 2024)
    └── paper_en.pdf              # Compiled V5 manuscript PDF
```

## Exact Table-by-Table & Figure-by-Figure Reproduction Map

| Paper Element | Description | Generator Script | Frozen Data Source |
| :--- | :--- | :--- | :--- |
| **Table 3 & Fig. 2** | 4-feeder matched-tolerance solver benchmark (33 to 906 buses) | `src/v2_suite.py --stage 1` | `results_v2/v2_tab1_solver_4feeders.csv` |
| **Table 4** | DL/T 2041-2025 Cl. 6.3-8.6 vs. pre-connection feeder-zone screening | `src/v2_suite.py --stage 1` | `results_v2/v2_summary.json` |
| **Tables 5-6 & Figs. 3-4** | Brownfield 12-strategy + Case 1-GF comparison (incl. 2x2 factorial Case 3-Zone & Case 7-AllControl) & signed one-zone BESS counterfactuals | `src/v2_suite.py --stage 1` | `results_v2/v2_tab3_ieee33_10strategies.csv`, `v2_tab4_ieee69_10strategies.csv`, `v5_bus_capacities.csv` |
| **Fig. 5 & Sec. 4.3 (OOS)** | Brownfield Case 5 clear-sky dispatch, 120-h fit vs. OOS Days 0-3 local Volt-Var & 100-traj test | `src/v2_suite.py --stage 1` + `src/v4_stress_audits.py --stage 1` | `results_v2/v2_plot_cache.npz`, `v4_tab_local_oos.csv` |
| **Table 7 & Fig. 6** | Full-horizon 24-h AR(1) audit (all 5 AC limits, matched ratio-of-sums CIs, cached-schedule fallback, Any/All SOC saturation) | `src/v2_suite.py --stage 1` + `src/v4_stress_audits.py --stage 1` | `results_v2/v2_tab5_stochastic_24h.csv`, `v4_tab_stochastic_baseline_ci.csv` |
| **Table 8** | 7 extended full-horizon stress tests (72-h SSS/CSS, SOC0 10-70%, Student-t w/ HW clipping, feeder-wide rho=-0.30, paired FB/CL CIs) | `src/v4_stress_audits.py --stage 1` | `results_v2/v4_tab_stochastic_stress.csv` |
| **Table 9 & Fig. 7** | Discrete 1-ph 907-bus 416 V Dyn1 LV audit (1.5 & 2.5 I_leg neutral caps) & Bus 886 phasors | `src/v2_suite.py --stage 2` | `results_v2/v2_tab6_lv_3ph_vuf.csv` |
| **Table 10** | Discrete 1-ph 416 V LV sensitivity matrix (`v_mv`, alt. hubs, non-uniform PV, true unchanged-network 10% phase-ID error) | `src/v4_stress_audits.py --stage 2` | `results_v2/v4_tab_lv_sensitivity.csv` |
| **Table 11 & Fig. 8** | Brownfield BESS capex spectrum (0.65-1.50 CNY/Wh) & 2D capex-export Combined NPV surface | `src/v2_suite.py --stage 3` | `results_v2/v2_tab7_bess_phase_diagram.csv`, `v2_tab8_npv_grid.csv` |
| **Table 12** | Parametric sweeps, contiguous-repaired k=2-6 regret vs. C4/C6, repaired k=3 & k=4 threshold sweeps & 4 ex-ante bus comparators | `src/v2_suite.py --stage 3` + `src/v4_stress_audits.py --stage 1` | `results_v2/v2_tab9_parametric_sweeps.csv`, `v4_tab_kmeans_contiguity.csv`, `v5_tab_repaired_thresholds.csv`, `v5_tab_bus_comparators.csv` |
| **Table 13** | Cross-tariff sensitivity across 3 stylized archetypes (incl. Case 3-Zone & Case 7-AllControl) | `src/v2_suite.py --stage 3` | `results_v2/v2_tab10_international_regimes.csv` |
| **Tables A.14-A.15** | Complete network modifications, conductor tiers, PV allocations, VUF-SOCP weights, seeds & stylized tariffs | `src/build_v2_appendix_tables.py` | `results_v2/tables/v2_tabA1_network_params.tex`, `v2_tabA2_tariff_params.tex` |
| **Table A.16** | Full 9-QP 25-year DCF & Combined Investor-DSO NPV reconciliation (closure $\le 1.0\times 10^{-8}$ M CNY) + wear-as-expense sensitivity | `src/v4_stress_audits.py --stage 1` | `results_v2/v4_tab_cashflow_reconciliation.csv` |
| **Table A.17** | Complete 24-row nonlinear AC power-flow constraint residuals (12 feasible strategies $\times$ 2 feeders, per-site curtailment $\le 5.0\%$) | `src/v4_stress_audits.py --stage 1` | `results_v2/v4_tab_ac_residuals.csv` |

## Random Seeds & Determinism

All stochastic experiments use explicit `numpy.random.default_rng(seed)` seeds:
- **2028**: Baseline full-horizon 24-h AR(1) operational stress audit (`S = 1,000`, `rho = 0.75`)
- **2029**: Out-of-sample local controller stochastic test (`S = 100`, full 24-h AC)
- **2030 / 2031**: 72-h consecutive Sunny-Sunny-Sunny & Cloudy-Sunny-Sunny live-SOC stress tests (`S = 1,000`)
- **2032**: Heavy-tailed scaled Student-t (`nu = 4`) AR(1) stress test with pre/post-recourse inverter clamping (`S = 1,000`)
- **2033**: Negatively correlated feeder-wide PV-load innovation AR(1) stress test (`rho_pv_ld = -0.30`, `S = 1,000`)
- **301-303 / 401-403**: Discrete single-phase 416 V LV non-uniform customer PV & true unchanged-network 10% phase-ID error seeds

## Citation

```bibtex
@article{gu2026zonediff,
  author  = {Gu, Fengrong},
  title   = {Zone-Differentiated Flexible Interconnection and Targeted Storage Siting for Radial Distribution Feeders: Techno-Economic Comparison and Operational Stress Audits},
  journal = {Electric Power Systems Research},
  year    = {2026},
  note    = {Preprint; V5 code and frozen datasets archived at https://github.com/Schemingk/zone-differentiated-pv-hosting}
}
```

## License

Released under the [MIT License](LICENSE).
