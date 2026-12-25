"""
V6 Automated Compact LaTeX Table Builder (7 main tables, strictly <= 9 columns each).

Reads frozen CSVs from `results_v6/` and emits publication-ready Elsevier `booktabs` tables
in `tables_v6/`:
  - tab1_lit_gap.tex          : Literature Gap Matrix (2021-2027 state-of-the-art)
  - tab2_feeders_zoning.tex   : 3-Feeder Benchmark Summary & Ex-Ante RSC Zoning Stratification
  - tab3_baselines_u0.tex     : First-Line DSO Baselines & U0 Setpoint Robustness (1.00..1.03)
  - tab4_main_strategies.tex  : Main Like-for-Like Comparison (3 Feeders, Binding 1.30 vs. Low 0.80)
  - tab5_mc300_regret.tex     : 300-Deployment Monte Carlo Regret & Rule-vs.-Rule Summary
  - tab6_stochastic_8760.tex  : Forecast-Based Stochastic Audit & 8,760-h Annual Verification
  - tab7_ofat_robustness.tex  : Economic Robustness & OFAT Sensitivity (Uniform/Zone/Wholesale/DC-AC/WACC)
"""

import json
import os
import numpy as np
import pandas as pd

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SRC_DIR)
RES_DIR = os.path.join(ROOT_DIR, "results_v6") if os.path.isdir(os.path.join(ROOT_DIR, "results_v6")) else os.path.join(ROOT_DIR, "results")
TAB_DIR = os.path.join(ROOT_DIR, "tables_v6") if os.path.isdir(os.path.join(ROOT_DIR, "results_v6")) else os.path.join(ROOT_DIR, "tables")


def _write(fname: str, content: str):
    os.makedirs(TAB_DIR, exist_ok=True)
    p = os.path.join(TAB_DIR, fname)
    with open(p, "w", encoding="utf-8") as f:
        f.write(content.strip() + "\n")
    print(f"  Wrote {fname}")


def build_tab1_lit_gap():
    tex = r"""
\begin{table*}[t]
\centering
\caption{Positioning against state-of-the-art distribution interconnection, operating-envelope, and storage-planning literature.}
\label{tab:lit_gap}
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lccccccc@{}}
\toprule
Study / Stream & Ex-Ante Zone & Inter-Zone & Rule-vs.-Rule & Telemetry & First-Line & Multi-Feeder & Forecast \\
               & Cutset Rule  & Coupling   & New-PV Mand.  & Break-Even & Baselines\textsuperscript{a} & + MC Regret & Recourse \\
\midrule
UK Flexible Connections \cite{anaya2015appliedenergy,anaya2017energypolicy,anaya2022appliedenergy} & -- & -- & Partial & -- & Wires & Case study & -- \\
OPF-Based DOEs \cite{petrou2021tsg,liu2022opf_doe,noori2024der} & -- & -- & -- & -- & Fixed export & 1--2 feeders & $\checkmark$ \\
Robust / Fair DOEs \cite{yi2022epsr,liu2023rdoe_tpwrs,liu2024superellipsoid_tpwrs,moring2024epsr,seculex2027epsr} & -- & -- & -- & -- & -- & 1--2 feeders & $\checkmark$ \\
OLTC / Inverter HC \cite{wang2016robust,santos2024epsr,oliveira2025epsr} & -- & -- & -- & -- & OLTC / VV & 1--2 feeders & -- \\
China Storage Mandate Policy \cite{liu2023jrse_mandatory,zhao2024energies} & -- & -- & Macro & -- & -- & Macro & -- \\
Tariff / Congestion Design \cite{hennig2023utilities,morelldameto2024enpol,daviarderius2025apenergy} & -- & -- & -- & -- & -- & Single / macro & -- \\
\textbf{This study (RSC Framework)} & $\checkmark$ & $\checkmark$ & $\checkmark$ & $\checkmark$ & $\checkmark$ & \textbf{3 feeders + 300 MC} & $\checkmark$ \\
\bottomrule
\end{tabular}
\par\vspace{2pt}\begin{minipage}{\textwidth}\scriptsize
\textsuperscript{a}Includes substation OLTC setpoint optimization, passive fixed $\cos\phi = 0.95$ absorption, Volt--Watt-only, and line reconductoring.
\end{minipage}
\end{table*}
"""
    _write("tab1_lit_gap.tex", tex)


def build_tab2_feeders_zoning():
    df = pd.read_csv(os.path.join(RES_DIR, "tab2_feeders_zoning.csv"))
    rsc = df[df["Method"].str.startswith("RSC")].copy()
    km4 = df[df["Method"] == "KMeans(k=4)"].set_index("Feeder")

    rows = []
    for _, r in rsc.iterrows():
        fk = r["Feeder"]
        k4 = km4.loc[fk]
        k4_str = "n/a\\textsuperscript{b}" if int(k4["M_app_sites"]) == 0 else f"{k4['Max_Coupling_mV']:.1f}"
        rows.append(
            f"{fk} ({r['Vn_kV']:.2f}~kV) & {int(r['N_buses'])} & {r['Peak_Load_MW']:.1f} & "
            f"{r['Exist_PV_MW']:.2f} / {r['Pending_PV_MW']:.2f} & "
            f"[{r['U_lim_lo']:.2f}, {r['U_lim_hi']:.2f}] & "
            f"{int(r['G_buses'])}/{int(r['Y_buses'])}/{int(r['R_buses'])} & "
            f"{int(r['G_app_sites'])}/{int(r['G_app_sites']+r['M_app_sites'])} ({r['Exempt_pct']:.0f}\\%) & "
            f"{r['Max_Coupling_mV']:.2f} ({k4_str}) \\\\"
        )

    tex = r"""
\begin{table*}[t]
\centering
\caption{Three radial benchmark feeders and ex-ante Resistance--Sensitivity Cutset (RSC) zoning at default $U_0 = 1.02$~p.u. ($\mathrm{DC/AC}=1.20$).}
\label{tab:feeders}
\footnotesize
\setlength{\tabcolsep}{4.5pt}
\begin{tabular}{@{}lccccccc@{}}
\toprule
Feeder Benchmark & Buses & Peak Load & Exist. / Pend. & Voltage Band & RSC Buses & Exempt Sites & Max Coupling\textsuperscript{a} \\
                 &       & (MW)      & PV (MW$_{\mathrm{dc}}$) & (p.u.) & (G / Y / R) & (Green / All) & RSC ($k$-Means $k{=}4$) (mV) \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\par\vspace{2pt}\begin{minipage}{\textwidth}\scriptsize
\textsuperscript{a}Peak-hour voltage rise injected by all exempt Green pending PV onto the worst stressed bus ($\Delta U_{\mathcal{G}\to\mathcal{M}}$). All RSC Green zones are root-contiguous. \textsuperscript{b}$k$-Means ($k=4$) classifies all 107 non-slack buses as Green on Oberrhein-108 (zero managed buses), missing the prospective 1.065~p.u.\ queue violation.
\end{minipage}
\end{table*}
"""
    _write("tab2_feeders_zoning.tex", tex)


def build_tab3_baselines_u0():
    df = pd.read_csv(os.path.join(RES_DIR, "tab3_baselines_u0.csv"))
    label_map = {
        "Rigid-NoCtrl": "Rigid (Unity PF)",
        "OLTC-Opt": "OLTC Setpoint (2-step)",
        "Fixed-PF95": "Fixed PF 0.95 Absorb.",
        "VoltWatt-Only": "Volt--Watt Only",
        "Reconductoring": "Line Reconductoring",
        "Flex-Zonal": "Zonal Control Only",
        "Opt-Zonal-ZonalCtrl": "Zonal Control + BESS",
    }
    order = list(label_map.keys())
    rows = []
    for fk in ["IEEE-33", "IEEE-69", "Oberrhein-108"]:
        sub = df[df["feeder"] == fk]
        for idx_s, sk in enumerate(order):
            s = sub[sub["strategy"] == sk].set_index("u0_pu")
            cells = []
            for u0 in [1.00, 1.01, 1.02, 1.03]:
                if u0 in s.index and bool(s.loc[u0, "feasible"]):
                    npv = s.loc[u0, "comb_inc_npv_mcny"]
                    pv = s.loc[u0, "pv_new_mw"]
                    cells.append(f"{npv:.2f} ({pv:.2f})")
                else:
                    cells.append("Infeas.")
            u102 = s.loc[1.02] if 1.02 in s.index and bool(s.loc[1.02, "feasible"]) else None
            dso102 = f"{u102['dso_npv_mcny']:+.2f}" if u102 is not None else "--"
            f_col = f"\\multirow{{7}}{{*}}{{{fk}}}" if idx_s == 0 else ""
            rows.append(f"{f_col} & {label_map[sk]} & " + " & ".join(cells) + f" & {dso102} \\\\")
        if fk != "Oberrhein-108":
            rows.append(r"\midrule")

    tex = r"""
\begin{table*}[t]
\centering
\caption{First-line DSO baselines versus RSC zonal strategies across substation setpoints $U_0 \in \{1.00, 1.01, 1.02, 1.03\}$~p.u. (Binding regime, 1.30~CNY/Wh, uniform tariff). Entries report Combined Incremental NPV in M~CNY (with hosted new PV in MW$_{\mathrm{dc}}$).}
\label{tab:baselines_u0}
\footnotesize
\setlength{\tabcolsep}{4.5pt}
\begin{tabular}{@{}llccccc@{}}
\toprule
Feeder & Strategy & $U_0 = 1.00$ & $U_0 = 1.01$ & $U_0 = 1.02$ & $U_0 = 1.03$ & DSO NPV ($U_0{=}1.02$) \\
       &          & \multicolumn{4}{c}{Combined Incremental NPV, M~CNY (Hosted New PV, MW$_{\mathrm{dc}}$)} & (M~CNY) \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\par\vspace{2pt}\begin{minipage}{\textwidth}\scriptsize
Notes: OLTC optimizes diurnal $U_0(t) \in [0.97, 1.03]$~p.u. independently of fixed $U_0$; its row is independent of fixed $U_0$. Reconductoring upgrades 13.4--33.7~km of bottleneck lines (at $U_0=1.02$~p.u.) at 450--650~kCNY/km.
\end{minipage}
\end{table*}
"""
    _write("tab3_baselines_u0.tex", tex)


def build_tab4_main_strategies():
    df = pd.read_csv(os.path.join(RES_DIR, "tab4_main_strategies.csv"))
    with open(os.path.join(RES_DIR, "v6_core_summary.json")) as f:
        summ = json.load(f)

    label_map = {
        "Flex-All": "All-Feeder Control (No BESS)",
        "Flex-Zonal": "Zonal Control (No BESS)",
        "Mandate-Uniform": "Uniform Mandate (New PV)",
        "Mandate-Zonal": "Zonal Mandate (New PV)",
        "Opt-Zonal-AllCtrl": "Zonal BESS / All Control",
        "Opt-Zonal-ZonalCtrl": "Zonal BESS / Zonal Control",
        "Opt-All": "Unrestricted Optimal",
    }
    order = list(label_map.keys())

    rows = []
    for fk in ["IEEE-33", "IEEE-69", "Oberrhein-108"]:
        s = df[(df["feeder"] == fk) & (df["regime"] == "Binding_1.30")].set_index("strategy")
        be_info = summ["telemetry_breakeven"][f"{fk}_Binding_1.30"]
        for i_s, sk in enumerate(order):
            r = s.loc[sk]
            f_col = f"\\multirow{{7}}{{*}}{{\\shortstack[l]{{{fk}\\\\\\scriptsize($c_{{\\mathrm{{tel}}}}^*={be_info['opt_zonal_ctrl_vs_allctrl_kcny']:.1f}$)}}}}" if i_s == 0 else ""
            irr_s = f"{r['inc_irr_pct']:.1f}\\%" if pd.notna(r["inc_irr_pct"]) else "--"
            bold = sk in ("Mandate-Zonal", "Opt-Zonal-ZonalCtrl")
            nm = f"\\textbf{{{label_map[sk]}}}" if bold else label_map[sk]
            comb_s = f"\\textbf{{{r['comb_inc_npv_mcny']:.2f}}}" if bold else f"{r['comb_inc_npv_mcny']:.2f}"
            rows.append(
                f"{f_col} & {nm} & {r['pv_new_mw']:.2f} & {r['bess_total_mwh']:.2f} & "
                f"{int(r['n_ctrl_sites'])} & {r['net_curt_pct']:.2f}\\% & "
                f"{r['inc_inv_npv_mcny']:.2f} ({irr_s}) & {r['dso_npv_mcny']:+.2f} & {comb_s} \\\\"
            )
        if fk != "Oberrhein-108":
            rows.append(r"\midrule")

    tex = r"""
\begin{table*}[t]
\centering
\caption{Like-for-like policy comparison across all three feeders under the Binding-Mandate regime (1.30~CNY/Wh, uniform TOU tariff, $\mathrm{DC/AC}=1.20$, $c_{\mathrm{tel}}=25$~kCNY/site). Mandates apply strictly to new PV capacity ($0.40$~MWh/MW$_{\mathrm{dc}}$).}
\label{tab:main_strategies}
\footnotesize
\setlength{\tabcolsep}{3.8pt}
\begin{tabular}{@{}llccccccc@{}}
\toprule
Feeder & Strategy & New PV & BESS & Ctrl. & Curt. & Investor $\Delta$NPV & DSO NPV & Combined \\
($c_{\mathrm{tel}}^*$, kCNY/site)\textsuperscript{a} & & (MW$_{\mathrm{dc}}$) & (MWh) & Sites & (\%) & M~CNY (Inc. IRR) & (M~CNY) & NPV (M~CNY) \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\par\vspace{2pt}\begin{minipage}{\textwidth}\scriptsize
\textsuperscript{a}Break-even telemetry capex $c_{\mathrm{tel}}^*$ (kCNY/site, with 10\%/yr O\&M) above which Green-zone control exemption is strictly net-positive. All rows satisfy exact nonlinear AC power flow limits.
\end{minipage}
\end{table*}
"""
    _write("tab4_main_strategies.tex", tex)


def build_tab5_mc300():
    df = pd.read_csv(os.path.join(RES_DIR, "tab5_mc_300_summary.csv"))
    m_lbl = {"RSC": "\\textbf{RSC (Proposed)}", "KM3": "$k$-Means ($k{=}3$)", "KM4": "$k$-Means ($k{=}4$)", "UBase": "$U_{\\mathrm{base}}$ Threshold"}
    rows = []
    for fk in ["IEEE-33", "IEEE-69", "Oberrhein-108"]:
        g = df[df["Feeder"] == fk].set_index("Method")
        for i_m, mk in enumerate(["RSC", "KM3", "KM4", "UBase"]):
            r = g.loc[mk]
            f_col = f"\\multirow{{4}}{{*}}{{{fk}}}" if i_m == 0 else ""
            rule_s = f"+{r['Rule_MandZ_Gain_med_M']:.2f} ({r['Rule_MandZ_Win_pct']:.0f}\\%)" if mk == "RSC" else "--"
            dual_s = f"{r['Duality_Bound_med_M']:.2f}" if mk == "RSC" else "--"
            rows.append(
                f"{f_col} & {m_lbl[mk]} & {r['Feasible_pct']:.0f}\\% & {r['Exempt_mean_pct']:.1f}\\% & "
                f"{r['Regret_pct_med']:.2f}\\% / {r['Regret_pct_p90']:.2f}\\% / {r['Regret_pct_max']:.2f}\\% & "
                f"{r['NetGain_Tel_med_M']:+.2f} ({r['NetGain_Tel_win_pct']:.0f}\\%) & {rule_s} & {dual_s} \\\\"
            )
        if fk != "Oberrhein-108":
            rows.append(r"\midrule")

    tex = r"""
\begin{table*}[t]
\centering
\caption{Ex-ante zoning performance across 300 randomized brownfield deployments (100 deployments per feeder, uniform tariff, 1.30~CNY/Wh, $c_{\mathrm{tel}}=25$~kCNY/site).}
\label{tab:mc300}
\footnotesize
\setlength{\tabcolsep}{3.6pt}
\begin{tabular}{@{}llcccccc@{}}
\toprule
Feeder & Ex-Ante Rule & Feas. & Mean & Op. Regret vs. Oracle & Net Gain vs. Opt-All & Rule-vs.-Rule Gain\textsuperscript{a} & KKT Bound \\
       &              & (\%)  & Exempt & Med. / P90 / Max (\%) & Med. M~CNY (Win \%) & Med. M~CNY (Win \%) & Med. (M~CNY) \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\par\vspace{2pt}\begin{minipage}{\textwidth}\scriptsize
\textsuperscript{a}Combined NPV gain of Zonal Mandate over Uniform Mandate on new PV capacity under RSC zoning. All 300 RSC Green zones are root-contiguous.
\end{minipage}
\end{table*}
"""
    _write("tab5_mc300_regret.tex", tex)


def build_tab6_stochastic_8760():
    df = pd.read_csv(os.path.join(RES_DIR, "tab6_stochastic_audit.csv"))
    df8 = pd.read_csv(os.path.join(RES_DIR, "tab6b_8760h_validation.csv"))

    keep_labels = [
        "Open-Loop (Day-Ahead)",
        "Local IEEE 1547 VV (1.040-1.060)",
        "Local IEEE 1547 VV+VW (1.060-1.075)",
        "Fcst-Recourse (margin=0 mV, DOE<=15%)",
        "Fcst-Recourse (margin=6 mV, DOE<=15%)",
        "Fcst-Recourse (margin=9 mV, DOE<=15%)",
        "Fcst-Recourse (margin=12 mV, DOE<=15%)",
        "Sunrise SOC0 = 10%",
        "Sunrise SOC0 = 50%",
        "Sunrise SOC0 = 70%",
        "Heavy-Tail Student-t (nu=4)",
        "Neg. PV-Load Corr (rho=-0.30)",
    ]
    d = df.set_index("Label")
    rows = []
    for lbl in keep_labels:
        if lbl not in d.index:
            continue
        r = d.loc[lbl]
        if isinstance(r, pd.DataFrame):
            r = r.iloc[0]
        clean_lbl = lbl.replace("%", "\\%").replace("<=", "$\\le$").replace("nu=4", "$\\nu{=}4$").replace("rho=-0.30", "$\\rho{=}-0.30$").replace("SOC0", "$\\mathrm{SOC}_0$")
        rows.append(
            f"{clean_lbl} & {r['vvp_pct']:.1f}\\% [{r['vvp_ci_lo']:.1f}, {r['vvp_ci_hi']:.1f}] & "
            f"{r['cvar95_mv']:.2f} & {r['max_vmax_pu']:.4f} & "
            f"{r['curt_pct']:.2f}\\% [{r['curt_ci_lo']:.2f}, {r['curt_ci_hi']:.2f}] & {r['hw_clip_pct']:.2f}\\% \\\\"
        )
        if lbl == "Local IEEE 1547 VV+VW (1.060-1.075)" or lbl == "Fcst-Recourse (margin=12 mV, DOE<=15%)":
            rows.append(r"\midrule")

    s8_parts = []
    for _, r8 in df8.iterrows():
        s8_parts.append(f"{r8['Feeder']}: {int(r8['viol_hours_8760'])}/8,760 viol., $U_{{\\max}}={r8['ac_max_v_8760_pu']:.4f}$, EFC$={r8['efc_8760_yr']:.0f}$/yr ($\\Delta$rev$={r8['rev_diff_pct']:+.1f}\\%$)")
    note_8760 = "; ".join(s8_parts)

    tex = r"""
\begin{table*}[t]
\centering
\caption{Forecast-based stochastic operational audit ($N=1{,}000$ trajectories, exact AC-PF on all 24~h) on the recommended Zonal Control + BESS design (IEEE-33). Stress rows use 9~mV forecast margin and $\mathrm{DOE}\le 15\%$.}
\label{tab:stochastic}
\footnotesize
\setlength{\tabcolsep}{4.5pt}
\begin{tabular}{@{}lccccc@{}}
\toprule
Operational Mode / Stress Scenario & VVP [95\% CI] & CVaR$_{95}$ Exc. & Max AC $U$ & Network Curt. [95\% CI] & DC/AC Clip \\
                                   & (\%)          & (mV)             & (p.u.)     & (\% of AC avail.)       & (\% of DC) \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\par\vspace{2pt}\begin{minipage}{\textwidth}\scriptsize
8,760-h continuous-SOC AC-PF audit on recommended designs: """ + note_8760 + r""".
\end{minipage}
\end{table*}
"""
    _write("tab6_stochastic_8760.tex", tex)


def build_tab7_ofat():
    df = pd.read_csv(os.path.join(RES_DIR, "tab7_ofat_sensitivity.csv"))
    s33 = df[df["Feeder"] == "IEEE-33"].set_index("Case")
    s69 = df[df["Feeder"] == "IEEE-69"].set_index("Case")

    short_names = [
        ("Baseline (Uniform Retail, 1.30, DC/AC=1.2, 2h, 6%, 5%)", "Baseline (Uniform Retail, 1.30 CNY/Wh)"),
        ("Tariff: Zone-Differentiated Retail", "Zone-Differentiated Retail Tariff"),
        ("Valuation: Wholesale-Only (Zero Retail Transfer)", "Wholesale-Only Valuation (1.30 CNY/Wh)"),
        ("Valuation: Wholesale-Only at Low Capex (0.80)", "Wholesale-Only Valuation (0.80 CNY/Wh)"),
        ("Inverter Sizing: DC/AC = 1.00", "Inverter Sizing $\\mathrm{DC/AC}=1.00$"),
        ("Inverter Sizing: DC/AC = 1.30", "Inverter Sizing $\\mathrm{DC/AC}=1.30$"),
        ("BESS Duration: 1 h (1C)", "BESS Duration 1~h (1C)"),
        ("BESS Duration: 4 h (0.25C)", "BESS Duration 4~h (0.25C)"),
        ("Discount Rate (WACC): 4%", "Discount Rate $\\mathrm{WACC}=4\\%$"),
        ("Discount Rate (WACC): 8%", "Discount Rate $\\mathrm{WACC}=8\\%$"),
        ("Per-Site Curtailment Cap: 2%", "Per-Site Curtailment Cap $2\\%$"),
        ("Midday Export Tariff: 0.15 CNY/kWh", "Midday Export Tariff $0.15$~CNY/kWh"),
        ("Midday Export Tariff: 0.40 CNY/kWh", "Midday Export Tariff $0.40$~CNY/kWh"),
    ]
    rows = []
    for key, lbl in short_names:
        r3, r6 = s33.loc[key], s69.loc[key]
        rows.append(
            f"{lbl} & {r3['MandZ_minus_MandU_M']:+.2f} & {r3['OptZ_minus_OptAll_M']:+.2f} & "
            f"{r3['Flex_c_tel_star_kcny']:.1f} & "
            f"{r6['MandZ_minus_MandU_M']:+.2f} & {r6['OptZ_minus_OptAll_M']:+.2f} & "
            f"{r6['Flex_c_tel_star_kcny']:.1f} \\\\"
        )

    tex = r"""
\begin{table*}[t]
\centering
\caption{One-factor-at-a-time (OFAT) economic and technical sensitivity on IEEE-33 and IEEE-69 (all deltas in M~CNY; $c_{\mathrm{tel}}^*$ in kCNY/site).}
\label{tab:ofat}
\footnotesize
\setlength{\tabcolsep}{4.5pt}
\begin{tabular}{@{}lcccccc@{}}
\toprule
Sensitivity Case & \multicolumn{3}{c}{IEEE 33-Bus} & \multicolumn{3}{c}{IEEE 69-Bus} \\
\cmidrule(lr){2-4} \cmidrule(lr){5-7}
 & Zonal$-$Unif. & OptZ$-$OptAll & $c_{\mathrm{tel}}^*$ & Zonal$-$Unif. & OptZ$-$OptAll & $c_{\mathrm{tel}}^*$ \\
 & Mandate (M)   & Net Tel. (M)  & (kCNY)               & Mandate (M)   & Net Tel. (M)  & (kCNY) \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\par\vspace{2pt}\begin{minipage}{\textwidth}\scriptsize
Positive values indicate RSC zonal strategies outperform uniform/all-feeder counterparts (at $c_{\mathrm{tel}}=25$~kCNY/site). Wholesale valuation uses TOU marginal generation cost (0.25--0.68~CNY/kWh) with zero retail bill transfer.
\end{minipage}
\end{table*}
"""
    _write("tab7_ofat_robustness.tex", tex)


def build_all_v6_tables():
    print("Generating all 7 compact V6 LaTeX tables...", flush=True)
    build_tab1_lit_gap()
    build_tab2_feeders_zoning()
    build_tab3_baselines_u0()
    build_tab4_main_strategies()
    build_tab5_mc300()
    build_tab6_stochastic_8760()
    build_tab7_ofat()
    print("All 7 V6 tables generated successfully!", flush=True)


if __name__ == "__main__":
    build_all_v6_tables()
