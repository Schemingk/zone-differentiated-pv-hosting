# Zone-Differentiated Flexible Interconnection and Targeted Storage Siting for Radial Distribution Feeders

Official code, frozen datasets, LaTeX tables, and publication figures for:

> **Zone-Differentiated Flexible Interconnection and Targeted Storage Siting for Radial Distribution Feeders: Techno-Economic Comparison and Operational Stress Audits**
> Fengrong Gu, School of Electrical and Electronic Engineering, Nanyang Technological University, Singapore
> *Submitted to Electric Power Systems Research (Elsevier)*

## Quickstart Reproduction

Tested on **Python 3.12** (Ubuntu 24.04, Intel Xeon 2.30 GHz, OpenBLAS).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Fast check (< 10 s): regenerate all 14 LaTeX tables & 8 figures from frozen JSON/NPZ + run full audit
python reproduce_all.py --tables-only

# 2. Re-run all V4 supplemental stress & audit experiments (~4 min) + regenerate tables/figures + audit
python reproduce_all.py --fast-v4

# 3. Full end-to-end regeneration from scratch (Core Studies 1-6 + V4 Audits A-F + tables + figures + audit)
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
│   ├── economics.py              # Unified CRF / 25-yr DCF & Loss-Inclusive Social NPV accounting
│   ├── strategies.py             # Convex multi-period QP (CVXPY/CLARABEL) & nonlinear AC-PF verification
│   ├── lv_threephase_v2.py       # 907-bus 416 V Dyn1 IEEE European LV sequential VUF-SOCP (pandapower runpp_3ph)
│   ├── v2_suite.py               # Core Studies 1-6 runner (generates results_v2/v2_summary.json & v2_plot_cache.npz)
│   ├── v4_stress_audits.py       # V4 Audits A-F runner (generates results_v2/v4_extras.json & v4_tab_*.csv)
│   ├── export_v2_tables.py       # Exports all 10 main LaTeX tables
│   ├── build_v2_appendix_tables.py # Exports all 4 Appendix A reproducibility & audit LaTeX tables
│   ├── plot_v2_figures.py        # Generates all 8 publication figures (300 DPI PNG + vector PDF)
│   ├── plotting_style.py         # Publication matplotlib theme & colorblind-safe Okabe-Ito palette
│   ├── audit_v2_all.py           # Automated physics, DCF closure, AC residual, and manuscript audit
│   └── print_v2_key_numbers.py   # Utility to print key summary metrics from frozen JSON
├── results_v2/
│   ├── v2_summary.json           # Frozen Core Studies 1-6 outputs
│   ├── v2_plot_cache.npz         # Frozen plotting arrays (profiles, trajectories, phasors)
│   ├── v4_extras.json            # Frozen V4 Audits A-F outputs
│   ├── *.csv                     # 22 frozen CSV result tables (v2_tab* and v4_tab_*)
│   └── tables/*.tex              # 14 auto-generated modular LaTeX tables (Tables 3-13, A.14-A.17)
├── figures/v2/                   # All 8 publication figures (PNG + vector PDF)
└── manuscripts/
    ├── paper_en.tex              # Elsevier elsarticle (5p, twocolumn) LaTeX manuscript
    ├── references.bib            # 38 verified BibTeX references
    └── paper_en.pdf              # Compiled V4 manuscript PDF
```

## Exact Table-by-Table & Figure-by-Figure Reproduction Map

| Paper Element | Description | Generator Script | Frozen Data Source |
| :--- | :--- | :--- | :--- |
| **Table 3 & Fig. 2** | 4-feeder matched-tolerance solver benchmark (33 to 906 buses) | `src/v2_suite.py --stage 1` | `results_v2/v2_tab1_solver_4feeders.csv` |
| **Table 4** | DL/T 2041-2025 Cl. 6.3-8.6 vs. pre-connection feeder-zone screening | `src/v2_suite.py --stage 1` | `results_v2/v2_summary.json` |
| **Tables 5-6 & Figs. 3-4** | 11-strategy MV comparison on IEEE 33-bus & 69-bus (incl. single-factor Case 3-Zone) & one-zone BESS counterfactuals | `src/v2_suite.py --stage 1` + `src/v4_stress_audits.py --stage 1` | `results_v2/v2_tab3_ieee33_10strategies.csv`, `v2_tab4_ieee69_10strategies.csv`, `v4_tab_case3zone.csv` |
| **Fig. 5 & Sec. 4.3 (OOS)** | Case 5 clear-sky dispatch, local Volt-Var fitting & strict out-of-sample Day-4 / 100-traj test | `src/v2_suite.py --stage 1` + `src/v4_stress_audits.py --stage 1` | `results_v2/v2_plot_cache.npz`, `v4_tab_local_oos.csv` |
| **Table 7 & Fig. 6** | Baseline 1,000-trajectory 24-h AR(1) audit with 95% Clopper-Pearson & bootstrap CIs + active-recourse SOC-full % | `src/v2_suite.py --stage 1` + `src/v4_stress_audits.py --stage 1` | `results_v2/v2_tab5_stochastic_24h.csv`, `v4_tab_stochastic_baseline_ci.csv` |
| **Table 8** | 7 extended stress tests (72-h SSS/CSS live SOC, initial SOC 10-70%, Student-t nu=4, neg. PV-load corr.) | `src/v4_stress_audits.py --stage 1` | `results_v2/v4_tab_stochastic_stress.csv` |
| **Table 9 & Fig. 7** | 907-bus, 416 V Dyn1 IEEE European LV 2x2 hardware-control factorial & Bus 886 phasors | `src/v2_suite.py --stage 1` | `results_v2/v2_tab6_lv_3ph_vuf.csv` |
| **Table 10** | 416 V LV sensitivity matrix (`v_mv`, alt. hubs, non-uniform PV, 10% phase-ID error), 4-wire neutral currents & AC residuals | `src/v4_stress_audits.py --stage 2` | `results_v2/v4_tab_lv_sensitivity.csv` |
| **Table 11 & Fig. 8** | BESS capex spectrum (0.65-1.50 CNY/Wh) & 2D capex-export Social NPV surface | `src/v2_suite.py --stage 2` | `results_v2/v2_tab7_bess_phase_diagram.csv`, `v2_tab8_npv_grid.csv` |
| **Table 12** | Parametric sweeps (load growth, beta, thresholds) & k=2-6 R-matrix k-means spatial-contiguity repair | `src/v2_suite.py --stage 2` + `src/v4_stress_audits.py --stage 1` | `results_v2/v2_tab9_parametric_sweeps.csv`, `v4_tab_kmeans_contiguity.csv` |
| **Table 13** | Cross-tariff sensitivity across 3 stylized tariff-capex archetypes (with Case 3-Zone) | `src/v2_suite.py --stage 2` + `src/v4_stress_audits.py --stage 1` | `results_v2/v2_tab10_international_regimes.csv`, `v4_tab_case3zone_regimes.csv` |
| **Tables A.14-A.15** | Complete network modifications, conductor tiers, PV allocations, VUF-SOCP weights, seeds & stylized tariffs | `src/build_v2_appendix_tables.py` | `results_v2/tables/v2_tabA1_network_params.tex`, `v2_tabA2_tariff_params.tex` |
| **Table A.16** | Auditable 25-year DCF & Loss-Inclusive Social NPV reconciliation (closure `< 2.1e-8` M CNY) | `src/v4_stress_audits.py --stage 1` | `results_v2/v4_tab_cashflow_reconciliation.csv` |
| **Table A.17** | Complete 22-row nonlinear AC power-flow constraint residuals (signed voltage, thermal, inverter, complementarity) | `src/v4_stress_audits.py --stage 1` | `results_v2/v4_tab_ac_residuals.csv` |

## Random Seeds & Determinism

All stochastic experiments use explicit `numpy.random.default_rng(seed)` seeds:
- **2028**: Baseline 24-h AR(1) operational stress audit (`S = 1,000`, `rho = 0.75`)
- **2029**: Strict out-of-sample local controller stochastic test (`S = 100`)
- **2030 / 2031**: 72-h consecutive Sunny-Sunny-Sunny & Cloudy-Sunny-Sunny live-SOC stress tests (`S = 1,000`)
- **2032**: Heavy-tailed scaled Student-t (`nu = 4`) AR(1) stress test (`S = 1,000`)
- **2033**: Negatively correlated PV-load AR(1) stress test (`rho_pv_ld = -0.30`, `S = 1,000`)
- **301-303 / 401-403**: 416 V LV non-uniform customer PV & 10% customer phase-ID misassignment seeds

## Citation

```bibtex
@article{gu2026zonediff,
  author  = {Gu, Fengrong},
  title   = {Zone-Differentiated Flexible Interconnection and Targeted Storage Siting for Radial Distribution Feeders: Techno-Economic Comparison and Operational Stress Audits},
  journal = {Electric Power Systems Research},
  year    = {2026},
  note    = {Preprint; code and frozen datasets archived at https://github.com/Schemingk/zone-differentiated-pv-hosting}
}
```

## License

Released under the [MIT License](LICENSE).
