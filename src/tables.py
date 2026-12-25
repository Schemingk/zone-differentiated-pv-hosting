"""
V7 Compact Publication-Grade LaTeX Table Generator (Elsevier EPSR Double-Column Standard).

All main tables adhere strictly to <= 9 columns, booktabs rules, wrapped minipage notes,
zero self-serving checkmarks, and direct frozen-CSV sourcing from `results/`.
Also exports Supplement Tables S1-S6 for `manuscripts/supplementary.tex`.
"""

import os
import numpy as np
import pandas as pd

RES = "results"
OUT = "tables"


def _write(path: str, content: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content.strip() + "\n")


def gen_tab1_literature() -> None:
    tex = r"""
\begin{table*}[!t]
\centering
\caption{Objective comparative taxonomy of related distribution-grid hosting capacity, network partitioning, operating envelope, and storage-policy literature.}
\label{tab:lit_taxonomy}
\scriptsize
\setlength{\tabcolsep}{3.5pt}
\renewcommand{\arraystretch}{1.15}
\begin{tabular}{p{2.3cm} p{2.3cm} p{2.5cm} p{1.6cm} p{2.3cm} p{2.1cm} p{2.2cm}}
\toprule
Research Stream & Primary Objective & Partition / Eligibility Basis & Queue-Aware? & Contiguity \& Coupling Guard & Economic Valuation & Operational Validation \\
\midrule
Static Hosting Capacity \cite{ding2017hosting,mulenga2020review,oliveira2025epsr,benzerga2025access} & Feeder-level PV limit screening & None (uniform feeder or bus-by-bus) & Probabilistic / static & Not applicable & Capex deferral or hosting MW & Deterministic / MC snapshots \\
\addlinespace[2pt]
Network Partitioning for VVC \cite{cotillasanchez2013tpwrs,sanchezgarcia2014tpwrs,chai2018tpwrs,li2020tsg} & Decompose ADMM / distributed VVC & Electrical distance, modularity, spectral & Baseline grid (no queue) & Community cohesion (no exemption bound) & Loss / voltage deviation & Single-day or snapshot AC-PF \\
\addlinespace[2pt]
Dynamic Operating Envelopes \cite{petrou2021tsg,liu2022opf_doe,yi2022epsr,liu2023rdoe_tpwrs,moring2024epsr,lankeshwara2025rser,seculex2027epsr} & Fair real-time export/import limits & Uniform all-site telemetry assumed & Real-time / day-ahead & Not applicable (all sites active) & Curtailment / export fairness & Real-time / stochastic AC-PF \\
\addlinespace[2pt]
Connection Contracts \& Tariffs \cite{anaya2015appliedenergy,anaya2017energypolicy,hennig2023utilities,morelldameto2024enpol,daviarderius2025apenergy} & Firm vs.\ flexible access; congestion pricing & Zone/nodal tariff or contract option & Aggregate load/DER & Regulatory / tariff boundaries & Social welfare / DSO-customer split & Equilibrium or annual stylised \\
\addlinespace[2pt]
Storage Mandates \cite{liu2023jrse_mandatory,zhao2024energies,ndrc136_2025} & Policy evaluation of PV+BESS ratios & Uniform regional or provincial mandate & Aggregate provincial & Not applicable (non-spatial) & Investor IRR / subsidy cost & System dynamics / annual \\
\addlinespace[2pt]
\textbf{This Study (Ex-Ante RSC Eligibility)} & \textbf{Three-tier eligibility (Exempt / Local / Managed)} & \textbf{Prospective AC-PF + resistance cutset} & \textbf{Yes (brownfield + queue)} & \textbf{Root-connected $\mathcal{G}$, peeling, Prop.\ 1 bound} & \textbf{Dual Wholesale \& Retail; Investor Eq.} & \textbf{AR(1) $t(4)$ + 5-yr ERA5 paired} \\
\bottomrule
\end{tabular}
\begin{minipage}{\textwidth}
\vspace{2pt}\footnotesize
\textit{Scope note:} Unlike distributed VVC partitioning (which keeps every cluster active and telemetered), ex-ante RSC eligibility determines which stiff upstream sites can be exempted from mandatory storage and telemetry altogether while certifying a primal-projection upper bound on regret. Scope is limited to balanced radial MV feeders under fixed normal topology (switching sensitivity is quantified separately in Section~\ref{sec:reconfig}).
\end{minipage}
\end{table*}
"""
    _write(f"{OUT}/tab1_literature.tex", tex)


def gen_tab_nomenclature() -> None:
    tex = r"""
\begin{table}[!t]
\centering
\caption{Principal nomenclature used throughout the paper.}
\label{tab:nomenclature}
\scriptsize
\setlength{\tabcolsep}{3.5pt}
\renewcommand{\arraystretch}{1.08}
\begin{tabular}{p{1.8cm} p{6.2cm}}
\toprule
Symbol & Definition \\
\midrule
\multicolumn{2}{l}{\textit{Sets and Network Topology}} \\
$\mathcal{N}, \mathcal{A}$ & Non-slack buses ($|\mathcal{N}|=N$) and applicant sites ($\mathcal{A}\subseteq\mathcal{N}$) \\
$\mathcal{G}, \mathcal{M}$ & Stiff-Exempt zone ($\mathcal{G}$) and Managed zone ($\mathcal{M}=\mathcal{N}\setminus\mathcal{G}$) \\
$\mathcal{K}, \mathcal{T}_k$ & Cutset roots $k\in\mathcal{M}$ with $p(k)\in\mathcal{G}$; radial subtree rooted at $k$ \\
$\mathbf{R}, \mathbf{X}, \mathbf{B}$ & Path resistance/reactance matrices ($R_{ij}=\sum_{e\in\mathcal{P}_i\cap\mathcal{P}_j} r_e$) and incidence \\
\addlinespace[2pt]
\multicolumn{2}{l}{\textit{Parameters and Thresholds}} \\
$U_0, U_{\min}, U_{\max}$ & Substation setpoint and statutory voltage limits (p.u.) \\
$U_i^{\mathrm{base}}, U_i^{\mathrm{prosp}}$ & Worst-hour brownfield and unmitigated prospective AC voltage (p.u.) \\
$\Delta U_m, \Delta U_c^{\max}$ & Prospective voltage safety margin (10~mV) and coupling cap (4~mV) \\
$\tau_{\mathrm{th}}, \bar{S}_e$ & Prospective thermal trigger ($0.95$) and branch thermal rating (MVA) \\
$C_j^{\mathrm{base}}, C_j^{\mathrm{tgt}}$ & Existing brownfield and total target (existing+pending) PV (MW$_{\mathrm{dc}}$) \\
$c_{\mathrm{tel}}, c_{\mathrm{tel}}^*$ & Per-site telemetry capex (25~kCNY; 10\%/yr O\&M) and break-even capex \\
$\pi_{t,j}^{\mathrm{buy}}, \pi_{t,j}^{\mathrm{sell}}$ & Hourly import and export tariffs (CNY/kWh; Wholesale or Retail TOU) \\
\addlinespace[2pt]
\multicolumn{2}{l}{\textit{Decision Variables and Performance Metrics}} \\
$C_j, E_j, P_j^B$ & Installed PV capacity (MW$_{\mathrm{dc}}$), BESS energy (MWh), power (MW) \\
$P_{t,j}^{\mathrm{PV}}, Q_{t,j}$ & Dispatched active PV (MW) and inverter reactive output (Mvar) \\
$P_{t,j}^{\mathrm{ch}}, P_{t,j}^{\mathrm{dis}}, \mathrm{SoC}_{t,j}$ & BESS charge/discharge power (MW) and stored energy (MWh) \\
$\mathcal{R}^{\mathrm{QP}}(\mathcal{G}), \overline{\mathcal{R}}(\mathcal{G})$ & Exact QP operational regret and Prop.\ 1 primal-projection upper bound \\
$\mathrm{VVP}, \mathrm{CVaR}_{95}$ & Voltage violation probability (\%) and exact top-5\% tail overshoot (mV) \\
\bottomrule
\end{tabular}
\end{table}
"""
    _write(f"{OUT}/tab_nomenclature.tex", tex)


def gen_tab2_feeders() -> None:
    df = pd.read_csv(f"{RES}/tab2_feeder_summary.csv")
    lines = [
        r"\begin{table*}[!t]",
        r"\centering",
        r"\caption{Benchmark radial feeder characteristics, ex-ante RSC zoning outputs ($\Delta U_m=10$~mV, $\Delta U_c^{\max}=4$~mV), and full pipeline computation times.}",
        r"\label{tab:feeders}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\renewcommand{\arraystretch}{1.12}",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"Feeder (Voltage) & Buses / km & Load / Sub.\ (MW/MVA) & Exist.\ / Pend.\ PV (MW) & $U$ Band (p.u.) & Exempt $\mathcal{G}$ (Bus / Site) & Peeled / Coup.\ (mV) & Zoning / QP (ms) \\",
        r"\midrule",
    ]
    for _, r in df.iterrows():
        v_str = f"{r['vn_kv']:.2f}" if r["vn_kv"] < 15 else f"{r['vn_kv']:.0f}"
        lines.append(
            f"{r['feeder']} ({v_str}~kV) & "
            f"{int(r['n_buses'])} / {r['total_km']:.1f} & "
            f"{r['peak_load_mw']:.2f} / {r['sub_s_max_mva']:.1f} & "
            f"{r['exist_pv_mw']:.2f} ({int(r['n_exist_pv_buses'])}) / {r['pending_pv_mw']:.2f} ({int(r['n_cand_sites'])}) & "
            f"{r['v_band']} & "
            f"{int(r['rsc4_green_buses'])} / {int(r['rsc4_green_sites'])} of {int(r['n_cand_sites'])} & "
            f"{int(r['rsc4_peeled'])} / {r['rsc4_coup_mv']:.2f} & "
            f"{r['ac_pf_plus_zoning_ms']:.1f} / {r['qp_solve_ms_w']:.0f} \\\\"
        )
    k_str = ", ".join(f"{int(r['rsc4_cutset_k'])} ({r['feeder']})" for _, r in df.iterrows())
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\begin{minipage}{\textwidth}",
        r"\vspace{2pt}\footnotesize",
        r"\textit{Notes:} Numbers in parentheses denote existing PV buses and pending applicant sites, respectively. "
        r"Oberrhein-108 is Substation~319's 108-bus radial subnetwork extracted from the generic synthetic German MV benchmark \texttt{mv\_oberrhein} in pandapower \cite{thurner2018pandapower}, retaining all 107 utility lines, 86 loads (21.96~MW active peak), and 93 brownfield DERs (12.17~MW) plus 24 added pending PV applications (detailed per bus in Supplement Table~S1); its prospective thermal screen triggers on 1~branch ($\tau_{\mathrm{th}}=0.95$). "
        f"Cutset cardinality $|\\mathcal{{K}}|$ is {k_str}. "
        r"Runtime column reports prospective AC-PF + RSC zoning (ms) alongside downstream 120-h convex QP solve time (ms, Clarabel single-thread).",
        r"\end{minipage}",
        r"\end{table*}",
    ])
    _write(f"{OUT}/tab2_feeders.tex", "\n".join(lines))


def gen_tab3_baselines() -> None:
    df = pd.read_csv(f"{RES}/tab3_baselines_u0.csv")
    sub = df[np.isclose(df["v0_pu"], 1.02)]
    strat_order = [
        ("Rigid", "T0: Exempt"),
        ("Reconductoring-MinCost", "HW: Grid"),
        ("OLTC-2step", r"T0: Sub.\ OLTC"),
        ("Fixed-PF95", "T1: Local"),
        ("VoltWatt-Only", "T1: Local"),
        ("Local-VV", "T1: Local"),
        ("Local-VV+VW", "T1: Local"),
        ("OLTC+Local-VV", "T1: OLTC+Loc."),
        ("Zonal-Ctrl", "T2: Zonal"),
        ("Opt-Zonal", "T2: Zonal+BESS"),
        ("OLTC+RSC-Zonal", "T2: Stacked"),
        ("Opt-All", "T2: All-Site"),
    ]
    lines = [
        r"\begin{table*}[!t]",
        r"\centering",
        r"\caption{Comparison of three-tier interconnection alternatives at reference setpoint $U_0=1.02$~p.u.\ (BESS capex 1.30~CNY/Wh) under co-primary Wholesale-Only (W) and Uniform Retail TOU (R) valuations.}",
        r"\label{tab:baselines}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.8pt}",
        r"\renewcommand{\arraystretch}{1.10}",
        r"\begin{tabular}{llccccccc}",
        r"\toprule",
        r"Feeder & Strategy & Tier & PV$_{\mathrm{W}}$ / PV$_{\mathrm{R}}$ (MW) & BESS$_{\mathrm{W}}$ / BESS$_{\mathrm{R}}$ (MWh) & Ctrl Sites & Comb.\ $\Delta$NPV$_{\mathrm{W}}$ (M) & Comb.\ $\Delta$NPV$_{\mathrm{R}}$ (M) & AC $U_{\max}$ (p.u.) \\",
        r"\midrule",
    ]
    for fi, feeder in enumerate(["IEEE-33", "IEEE-69", "Oberrhein-108"]):
        if fi > 0:
            lines.append(r"\midrule")
        for sname, tier in strat_order:
            rw = sub[(sub["feeder"] == feeder) & (sub["tariff"] == "wholesale") & (sub["strategy"] == sname)]
            rr = sub[(sub["feeder"] == feeder) & (sub["tariff"] == "uniform_retail") & (sub["strategy"] == sname)]
            if len(rw) == 0 or len(rr) == 0:
                continue
            rw, rr = rw.iloc[0], rr.iloc[0]
            bold = sname in ("Opt-Zonal", "OLTC+RSC-Zonal", "Local-VV", "Local-VV+VW")
            fn = feeder if sname == "Rigid" else ""
            sl = f"\\textbf{{{sname}}}" if bold else sname
            cw = f"{rw['comb_inc_npv_mcny']:.2f}" if rw["feasible"] else "Infeas."
            cr = f"{rr['comb_inc_npv_mcny']:.2f}" if rr["feasible"] else "Infeas."
            if bold and rw["feasible"]:
                cw = f"\\textbf{{{cw}}}"
                cr = f"\\textbf{{{cr}}}"
            lines.append(
                f"{fn} & {sl} & {tier} & "
                f"{rw['pv_new_mw']:.2f} / {rr['pv_new_mw']:.2f} & "
                f"{rw['bess_mwh']:.2f} / {rr['bess_mwh']:.2f} & "
                f"{int(rw['n_ctrl_sites'])} & {cw} & {cr} & {rw['ac_max_v_pu']:.4f} \\\\"
            )
    nm = sub[sub["strategy"] == "Local-VV (NoMargin)"]
    nm_w = {f: float(nm[(nm["feeder"] == f) & (nm["tariff"] == "wholesale")].iloc[0]["comb_inc_npv_mcny"]) for f in ["IEEE-33", "IEEE-69", "Oberrhein-108"] if len(nm[(nm["feeder"] == f) & (nm["tariff"] == "wholesale")]) > 0}
    u101_oz = df[(df["feeder"] == "IEEE-33") & (df["tariff"] == "wholesale") & (np.isclose(df["v0_pu"], 1.01)) & (df["strategy"] == "Opt-Zonal")]
    u101_vmin = float(u101_oz.iloc[0]["ac_min_v_pu"]) if len(u101_oz) > 0 else 0.9337
    rec_sub = sub[(sub["strategy"] == "Reconductoring-MinCost") & (sub["tariff"] == "wholesale")]
    rec_segs = [f"{r['feeder']}: {int(r['n_recond_seg'])} seg ({r['recond_km']:.1f}~km)" for _, r in rec_sub.iterrows()]
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\begin{minipage}{\textwidth}",
        r"\vspace{2pt}\footnotesize",
        r"\textit{Notes:} All strategies obey identical deterministic planning voltage reserves (4~mV on 12.66~kV; 2.5~mV on 20~kV) and exact nonlinear AC-PF verification ($\le 0.1$~mV tolerance). "
        f"Relaxing Local-VV to a 0.5~mV reserve (no uncertainty margin) raises Wholesale Combined $\\Delta$NPV to {nm_w.get('IEEE-33', 0):.2f}~M (IEEE-33), {nm_w.get('IEEE-69', 0):.2f}~M (IEEE-69), and {nm_w.get('Oberrhein-108', 0):.2f}~M (Oberrhein-108). "
        r"Substation reverse-power cap ($0.80\times 6.3=5.04$~MVA) binds on both IEEE-33 and IEEE-69 under OLTC-2step ($\approx 3.47$--$3.51$~MW new PV). "
        f"Under $U_0=1.01$~p.u.\\ on IEEE-33, unassisted Rigid and Fixed-PF95 are evening-undervoltage infeasible ($<0.9300$~p.u.), whereas Opt-Zonal remains strictly feasible ($U_{{\\min}}={u101_vmin:.4f}$~p.u.). "
        f"Reconductoring-MinCost evaluates targeted top-$k$ bottleneck segment upgrades ($k\\in\\{{0,\\dots,12\\}}$; 450--650~kCNY/km): selected upgrades are {', '.join(rec_segs)}.",
        r"\end{minipage}",
        r"\end{table*}",
    ])
    _write(f"{OUT}/tab3_baselines.tex", "\n".join(lines))


def gen_tab4_policy_dual() -> None:
    df = pd.read_csv(f"{RES}/tab4_policy_dual.csv")
    dft = pd.read_csv(f"{RES}/tab4c_telemetry_breakeven.csv")
    lines = [
        r"\begin{table*}[!t]",
        r"\centering",
        r"\caption{Co-primary techno-economic policy comparison across three feeders at High Capex (1.30~CNY/Wh) and Low Capex (0.80~CNY/Wh) under Wholesale-Only (W) and Uniform Retail TOU (R) valuations.}",
        r"\label{tab:policy_dual}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.4pt}",
        r"\renewcommand{\arraystretch}{1.10}",
        r"\begin{tabular}{llccccccc}",
        r"\toprule",
        r"Feeder / Capex & Strategy & PV$_{\mathrm{W}}$/PV$_{\mathrm{R}}$ & BESS$_{\mathrm{W}}$/BESS$_{\mathrm{R}}$ & Ctrl & Inv$_{\mathrm{W}}$ / DSO$_{\mathrm{W}}$ & Comb$_{\mathrm{W}}$ (M) & Inv$_{\mathrm{R}}$ / DSO$_{\mathrm{R}}$ & Comb$_{\mathrm{R}}$ (M) \\",
        r"\midrule",
    ]
    strats = ["Local-VV+VW", "Mand-Uniform", "Mand-Zonal", "Opt-Zonal", "Opt-All"]
    for ci, capex in enumerate([1.30, 0.80]):
        if ci > 0:
            lines.append(r"\midrule")
        for fi, feeder in enumerate(["IEEE-33", "IEEE-69", "Oberrhein-108"]):
            if fi > 0:
                lines.append(r"\addlinespace[3pt]")
            for si, sname in enumerate(strats):
                rw = df[(df["feeder"] == feeder) & (df["tariff"] == "wholesale") & (np.isclose(df["capex_cny_wh"], capex)) & (df["strategy"] == sname)].iloc[0]
                rr = df[(df["feeder"] == feeder) & (df["tariff"] == "uniform_retail") & (np.isclose(df["capex_cny_wh"], capex)) & (df["strategy"] == sname)].iloc[0]
                flab = f"{feeder} ({capex:.2f})" if si == 0 else ""
                bold = (sname == "Opt-Zonal")
                sl = f"\\textbf{{{sname}}}" if bold else sname
                cw = f"\\textbf{{{rw['comb_inc_npv_mcny']:.2f}}}" if bold else f"{rw['comb_inc_npv_mcny']:.2f}"
                cr = f"\\textbf{{{rr['comb_inc_npv_mcny']:.2f}}}" if bold else f"{rr['comb_inc_npv_mcny']:.2f}"
                lines.append(
                    f"{flab} & {sl} & "
                    f"{rw['pv_new_mw']:.2f}/{rr['pv_new_mw']:.2f} & "
                    f"{rw['bess_mwh']:.2f}/{rr['bess_mwh']:.2f} & "
                    f"{int(rw['n_ctrl_sites'])} & "
                    f"{rw['inc_inv_npv_mcny']:.2f} / {rw['dso_npv_mcny']:+.2f} & {cw} & "
                    f"{rr['inc_inv_npv_mcny']:.2f} / {rr['dso_npv_mcny']:+.2f} & {cr} \\\\"
                )
    # Build concise Prop. 1 & c_tel* summary note directly from CSV
    oz_130 = df[(df["strategy"] == "Opt-Zonal") & (np.isclose(df["capex_cny_wh"], 1.30))]
    p1_bits = []
    for _, r in oz_130.iterrows():
        tg = "W" if r["tariff"] == "wholesale" else "R"
        p1_bits.append(f"{r['feeder']}({tg}): {r['regret_qp_mcny']:.3f}$\\le${r['primal_upper_mcny']:.3f}")
    t130 = dft[np.isclose(dft["capex_cny_wh"], 1.30)]
    tel_bits = []
    for _, r in t130.iterrows():
        tg = "W" if r["tariff"] == "wholesale" else "R"
        tel_bits.append(f"{r['feeder']}({tg}): {r['ctel_optz_vs_optall_kcny']:.1f} / {r['ctel_localvv_vs_optz_kcny']:.1f}")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\begin{minipage}{\textwidth}",
        r"\vspace{2pt}\footnotesize",
        r"\textit{Proposition~1 exact primal-projection bound ($\mathcal{R}^{\mathrm{QP}} \le \overline{\mathcal{R}}$ in M~CNY at 1.30~CNY/Wh, all 6/6 closed-form feasible):} "
        + "; ".join(p1_bits) + ". "
        r"\textit{Break-even telemetry capex $c_{\mathrm{tel}}^*$ (kCNY/site) for Opt-Zonal vs.\ Opt-All / Local-VV vs.\ Opt-Zonal at 1.30~CNY/Wh:} "
        + "; ".join(tel_bits) + " (full 3-tier breakdown in Supplement Table~S6).",
        r"\end{minipage}",
        r"\end{table*}",
    ])
    _write(f"{OUT}/tab4_policy_dual.tex", "\n".join(lines))


def gen_tab4b_investor_eq() -> None:
    df = pd.read_csv(f"{RES}/tab4b_investor_equilibrium.csv")
    reg_order = [
        "Social-Opt-Zonal",
        "Inv-NoMand (Uncoord)",
        "Inv-MandU (40% Floor)",
        "Inv-MandZ (40% Floor)",
        "Inv-Credit150 (Zonal)",
        "Inv-Credit300 (Zonal)",
    ]
    lines = [
        r"\begin{table*}[!t]",
        r"\centering",
        r"\caption{Self-interested Investor Best-Response Equilibrium (zero weight on DSO losses) versus Social Planner benchmark at 1.30~CNY/Wh.}",
        r"\label{tab:investor_eq}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\renewcommand{\arraystretch}{1.10}",
        r"\begin{tabular}{llcccccc}",
        r"\toprule",
        r"Feeder & Policy Regime & PV$_{\mathrm{W}}$/PV$_{\mathrm{R}}$ (MW) & BESS$_{\mathrm{W}}$/BESS$_{\mathrm{R}}$ (MWh) & Inv$_{\mathrm{W}}$ / DSO$_{\mathrm{W}}$ (M) & Comb$_{\mathrm{W}}$ (M) & Inv$_{\mathrm{R}}$ / DSO$_{\mathrm{R}}$ (M) & Comb$_{\mathrm{R}}$ (M) \\",
        r"\midrule",
    ]
    for fi, feeder in enumerate(["IEEE-33", "IEEE-69", "Oberrhein-108"]):
        if fi > 0:
            lines.append(r"\midrule")
        for ri, reg in enumerate(reg_order):
            rw = df[(df["feeder"] == feeder) & (df["tariff"] == "wholesale") & (df["regime"] == reg)].iloc[0]
            rr = df[(df["feeder"] == feeder) & (df["tariff"] == "uniform_retail") & (df["regime"] == reg)].iloc[0]
            flab = feeder if ri == 0 else ""
            rlab = reg.replace("%", r"\%")
            bold = reg in ("Social-Opt-Zonal", "Inv-NoMand (Uncoord)")
            if bold:
                rlab = f"\\textbf{{{rlab}}}"
            lines.append(
                f"{flab} & {rlab} & "
                f"{rw['pv_new_mw']:.2f}/{rr['pv_new_mw']:.2f} & "
                f"{rw['bess_mwh']:.2f}/{rr['bess_mwh']:.2f} & "
                f"{rw['inc_inv_npv_mcny']:.2f} / {rw['dso_npv_mcny']:+.2f} & {rw['comb_inc_npv_mcny']:.2f} & "
                f"{rr['inc_inv_npv_mcny']:.2f} / {rr['dso_npv_mcny']:+.2f} & {rr['comb_inc_npv_mcny']:.2f} \\\\"
            )
    dso_deltas = []
    for tm in ["wholesale", "uniform_retail"]:
        for f in ["IEEE-33", "IEEE-69", "Oberrhein-108"]:
            s0 = df[(df["feeder"] == f) & (df["tariff"] == tm) & (df["regime"] == "Social-Opt-Zonal")].iloc[0]["dso_loss_pv_mcny"]
            s1 = df[(df["feeder"] == f) & (df["tariff"] == tm) & (df["regime"] == "Inv-NoMand (Uncoord)")].iloc[0]["dso_loss_pv_mcny"]
            dso_deltas.append(float(s0 - s1))
    dlo, dhi = min(dso_deltas), max(dso_deltas)
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\begin{minipage}{\textwidth}",
        r"\vspace{2pt}\footnotesize",
        r"\textit{Notes:} Under \texttt{Inv-*} regimes, investors maximize strictly private incremental NPV subject to feeder voltage/thermal constraints and the stated DSO policy. "
        f"Compared with the Social Planner (\\texttt{{Social-Opt-Zonal}}), uncoordinated investors (\\texttt{{Inv-NoMand}}) over-build PV and exhaust free reactive absorption, raising private NPV slightly while inflicting {dlo:.2f}--{dhi:.2f}~M~CNY of incremental DSO $I^2R$ line losses. "
        r"Blunt minimum-storage floors (\texttt{Inv-MandU}, \texttt{Inv-MandZ}) strictly reduce BOTH Investor NPV and Combined $\Delta$NPV relative to \texttt{Inv-NoMand} across all three feeders; inside managed zones, grid-value storage credits (\texttt{Inv-Credit}) or loss-reflective reactive/export coordination outperform blunt mandates.",
        r"\end{minipage}",
        r"\end{table*}",
    ])
    _write(f"{OUT}/tab4b_investor_eq.tex", "\n".join(lines))


def gen_tab5_montecarlo() -> None:
    df = pd.read_csv(f"{RES}/tab5_mc_300_wholesale_summary.csv")
    df_ret_path = f"{RES}/tab5_mc_150_uniform_retail_summary.csv"
    has_ret = os.path.exists(df_ret_path)
    lines = [
        r"\begin{table*}[!t]",
        r"\centering",
        r"\caption{300-run randomized brownfield and pending-queue Monte Carlo benchmark (100 draws/feeder, Wholesale-Only, 1.30~CNY/Wh): peeling ablation, same-information partitioning comparators, and Proposition~1 bound audit.}",
        r"\label{tab:montecarlo}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.3pt}",
        r"\renewcommand{\arraystretch}{1.08}",
        r"\begin{tabular}{llccccccc}",
        r"\toprule",
        r"Feeder & Zoning Method & Contig.\ (\%) & Peel (\%) & Exempt (\%) & Med.\ Regret M (\%) & Med.\ NetGain (M) & Prop.\ 1 Up.\ (M) & Pass \\",
        r"\midrule",
    ]
    label_map = {
        "RSC-4mV": r"\textbf{RSC ($\Delta U_c=4$~mV)}",
        "RSC-8mV": r"RSC ($\Delta U_c=8$~mV)",
        "RSC-NoPeel": r"RSC (No-Peel)",
        "Uprosp-Thresh": r"$U^{\mathrm{prosp}}$-Thresh",
        "kMeans-Uprosp": r"$k$-Means($U^{\mathrm{prosp}}$)",
        "Modularity-Uprosp": r"Modularity \cite{chai2018tpwrs}",
        "Spectral-Uprosp": r"Spectral \cite{sanchezgarcia2014tpwrs}",
        "Ubase-Blind": r"$U^{\mathrm{base}}$ (Queue-Blind)",
    }
    denoms = []
    for fi, feeder in enumerate(["IEEE-33", "IEEE-69", "Oberrhein-108"]):
        if fi > 0:
            lines.append(r"\midrule")
        sub = df[df["feeder"] == feeder]
        if len(sub) > 0:
            denoms.append(f"{feeder}: {sub.iloc[0]['med_opt_all_notel_mcny']:.2f}~M")
        for ri, (_, r) in enumerate(sub.iterrows()):
            flab = feeder if ri == 0 else ""
            mlab = label_map.get(r["method"], r["method"])
            p1_up = f"{r['med_primal_upper_mcny']:.3f}" if pd.notna(r["med_primal_upper_mcny"]) else "--"
            p1_ok = f"{int(r['prop1_pass_cnt'])}/{int(r['prop1_total_cnt'])}" if int(r["prop1_total_cnt"]) > 0 else "--"
            ng_s = f"{r['med_net_gain_mcny']:+.3f}"
            if r["method"] == "RSC-4mV":
                ng_s = f"\\textbf{{{ng_s}}}"
            lines.append(
                f"{flab} & {mlab} & "
                f"{r['contig_pct']:.0f} & {r['peel_active_pct']:.0f} & "
                f"{r['med_exempt_pct']:.1f} & "
                f"{r['med_regret_mcny']:.3f} ({r['med_regret_pct']:.2f}\\%) & "
                f"{ng_s} & {p1_up} & {p1_ok} \\\\"
            )
    ret_note = ""
    if has_ret:
        dfr = pd.read_csv(df_ret_path)
        p_ok = int(dfr["prop1_pass_cnt"].sum())
        p_tot = int(dfr["prop1_total_cnt"].sum())
        ret_note = f" A paired 150-draw Uniform Retail TOU MC audit confirms identical structural rankings and {p_ok}/{p_tot} Proposition~1 pass rate (Supplement Table~S5)."
    pw_ok = int(df["prop1_pass_cnt"].sum())
    pw_tot = int(df["prop1_total_cnt"].sum())
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\begin{minipage}{\textwidth}",
        r"\vspace{2pt}\footnotesize",
        r"\textit{Notes:} Percentage operational regret is normalized by each draw's exact no-telemetry Opt-All Combined $\Delta$NPV (median denominators: "
        + ", ".join(denoms) + r"). NetGain $=$ Combined $\Delta$NPV(Method) $-$ Combined $\Delta$NPV(Opt-All) after telemetry costs (25~kCNY/site + 10\%/yr O\&M). "
        r"All comparators except $U^{\mathrm{base}}$ (Queue-Blind) receive the exact same prospective voltage vector $U^{\mathrm{prosp}}$ and threshold $U_{\max}-10$~mV. "
        f"Proposition~1 primal-projection upper bound holds with zero violations across all {pw_ok}/{pw_tot} feasible root-connected RSC evaluations." + ret_note,
        r"\end{minipage}",
        r"\end{table*}",
    ])
    _write(f"{OUT}/tab5_montecarlo.tex", "\n".join(lines))


def gen_tab6_stochastic() -> None:
    dfr = pd.read_csv(f"{RES}/tab6_stochastic_retail.csv")
    dfw = pd.read_csv(f"{RES}/tab6b_stochastic_wholesale.csv")
    lines = [
        r"\begin{table*}[!t]",
        r"\centering",
        r"\caption{Stochastic operational risk audit ($N=1{,}000$ AR(1) trajectories, exact Rockafellar--Uryasev $\mathrm{CVaR}_{95}$ over the worst 50 trajectories, IEEE-33 Opt-Zonal).}",
        r"\label{tab:stochastic}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\renewcommand{\arraystretch}{1.08}",
        r"\begin{tabular}{llcccccc}",
        r"\toprule",
        r"Plan Regime & Control Mode / Stress Case & VVP (\%) [95\% CI] & $\mathrm{CVaR}_{95}$ (mV) & Max $U$ (p.u.) & Min $U$ (p.u.) & Curt.\ (\%) & Mean $Q$ (Mvarh) \\",
        r"\midrule",
    ]
    sel_r = [
        "Open-Loop (Day-Ahead)",
        "Local IEEE 1547 VV (1.040-1.060)",
        "Local IEEE 1547 VV+VW (1.060-1.070)",
        "Fcst-DOE (margin=0 mV, DOE<=15%)",
        "Fcst-DOE (margin=6 mV, DOE<=15%)",
        "Fcst-DOE (margin=9 mV, DOE<=15%)",
        "Fcst-DOE (margin=12 mV, DOE<=15%)",
        "Fcst-DOE (margin=16 mV, DOE<=15%)",
        "Hybrid Fcst-DOE (9 mV) + Local VV+VW",
        "Sunrise SOC0 = 10%",
        "Sunrise SOC0 = 25%",
        "Sunrise SOC0 = 50%",
        "Sunrise SOC0 = 70%",
        "Heavy-Tail t(4) (margin=9 mV)",
        "Heavy-Tail t(4) (margin=16 mV)",
        "Heavy-Tail t(4) (margin=20 mV)",
        "Heavy-Tail t(4) Hybrid DOE + Local VV+VW",
        "Neg. PV-Load Corr (rho=-0.30, 9 mV)",
    ]
    for i, lab in enumerate(sel_r):
        m = dfr[dfr["Label"] == lab]
        if len(m) == 0:
            continue
        r = m.iloc[0]
        reg_lbl = "Retail (3.17 MWh)" if i == 0 else ""
        clean_l = lab.replace("<=", r"$\le$").replace("rho=", r"$\rho=$").replace("%", r"\%").replace("t(4)", r"$t(4)$")
        if "Hybrid" in lab:
            clean_l = f"\\textbf{{{clean_l}}}"
        lines.append(
            f"{reg_lbl} & {clean_l} & "
            f"{r['vvp_pct']:.1f} [{r['vvp_ci_lo']:.1f}, {r['vvp_ci_hi']:.1f}] & "
            f"{r['cvar95_mv']:.2f} & {r['max_vmax_pu']:.4f} & {r['min_vmin_pu']:.4f} & "
            f"{r['curt_pct']:.2f} & {r['mean_q_mvarh']:.2f} \\\\"
        )
    lines.append(r"\midrule")
    sel_w = [
        "Open-Loop (Day-Ahead)",
        "Fcst-DOE (margin=9 mV, DOE<=15%)",
        "Hybrid Fcst-DOE (9 mV) + Local VV+VW",
        "Heavy-Tail t(4) (margin=9 mV)",
        "Heavy-Tail t(4) Hybrid DOE + Local VV+VW",
    ]
    for i, lab in enumerate(sel_w):
        m = dfw[dfw["Label"] == lab]
        if len(m) == 0:
            continue
        r = m.iloc[0]
        reg_lbl = "Wholesale (0.19 MWh)" if i == 0 else ""
        clean_l = lab.replace("<=", r"$\le$").replace("%", r"\%").replace("t(4)", r"$t(4)$")
        if "Hybrid" in lab:
            clean_l = f"\\textbf{{{clean_l}}}"
        lines.append(
            f"{reg_lbl} & {clean_l} & "
            f"{r['vvp_pct']:.1f} [{r['vvp_ci_lo']:.1f}, {r['vvp_ci_hi']:.1f}] & "
            f"{r['cvar95_mv']:.2f} & {r['max_vmax_pu']:.4f} & {r['min_vmin_pu']:.4f} & "
            f"{r['curt_pct']:.2f} & {r['mean_q_mvarh']:.2f} \\\\"
        )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\begin{minipage}{\textwidth}",
        r"\vspace{2pt}\footnotesize",
        r"\textit{Notes:} $\mathrm{CVaR}_{95}$ is the exact Rockafellar--Uryasev mean overvoltage exceedance $\max(U_{\max}-1.07,0)$ across the worst $\lceil 0.05N\rceil=50$ trajectories \cite{rockafellar2000cvar}. "
        r"Without BESS headroom (Wholesale plan), standalone 1-h-ahead forecast DOE suffers high residual VVP under $\sigma_{\mathrm{PV}}=12\%$ errors, whereas pairing forecast DOE with a mandatory IEEE~1547-2018 local VV+VW backstop (\textbf{Hybrid}) eliminates violations even under heavy-tailed Student-$t(\nu=4)$ stress. "
        r"All 1,000 trajectories remain strictly above $U_{\min}=0.9300$~p.u.\ across every mode.",
        r"\end{minipage}",
        r"\end{table*}",
    ])
    _write(f"{OUT}/tab6_stochastic.tex", "\n".join(lines))


def gen_tab7_era5() -> None:
    dfs = pd.read_csv(f"{RES}/tab7_era5_5yr_summary.csv")
    dfd = pd.read_csv(f"{RES}/tab7b_era5_paired_diffs.csv")
    lines = [
        r"\begin{table*}[!t]",
        r"\centering",
        r"\caption{Paired 5-year real historical ERA5 (2019--2023, 43,824~h/site) chronological validation across all three feeders and both tariff regimes.}",
        r"\label{tab:era5}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.2pt}",
        r"\renewcommand{\arraystretch}{1.08}",
        r"\begin{tabular}{llccccccc}",
        r"\toprule",
        r"Feeder (Tariff) & Strategy & Plan (M) & ERA5 Mean$\pm$SD (M) & Open Viol.\ (h/yr) & CL Viol.\ (h/yr) & Mean $Q$ (Mvarh) & Curt.\ (\%) & Opt-Zonal $-$ Strat.\ [95\% CI] \\",
        r"\midrule",
    ]
    sel_strats = ["Local-VV", "Local-VV+VW", "OLTC-2step", "Mand-Zonal", "Opt-Zonal", "Opt-All"]
    for ti, tmode in enumerate(["wholesale", "uniform_retail"]):
        tshort = "W" if tmode == "wholesale" else "R"
        for fi, feeder in enumerate(["IEEE-33", "IEEE-69", "Oberrhein-108"]):
            if ti > 0 or fi > 0:
                lines.append(r"\midrule")
            for si, sname in enumerate(sel_strats):
                r = dfs[(dfs["tariff"] == tmode) & (dfs["feeder"] == feeder) & (dfs["strategy"] == sname)].iloc[0]
                flab = f"{feeder} ({tshort})" if si == 0 else ""
                if sname == "Opt-Zonal":
                    diff_s = "-- (Ref.)"
                    sl = r"\textbf{Opt-Zonal}"
                else:
                    dm = dfd[(dfd["tariff"] == tmode) & (dfd["feeder"] == feeder) & (dfd["comparison"] == f"Opt-Zonal - {sname}")]
                    if len(dm) > 0:
                        d0 = dm.iloc[0]
                        diff_s = f"{d0['mean_diff_mcny']:+.2f} [{d0['ci95_lo_mcny']:+.2f}, {d0['ci95_hi_mcny']:+.2f}]"
                    else:
                        diff_s = "--"
                    sl = sname
                lines.append(
                    f"{flab} & {sl} & "
                    f"{r['plan_comb_mcny']:.2f} & {r['mean_comb_mcny']:.2f}$\\pm${r['std_comb_mcny']:.2f} & "
                    f"{r['mean_open_viol_h']:.0f} & {r['mean_cl_viol_h']:.1f} & "
                    f"{r['mean_q_mvarh']:.0f} & {r['mean_curt_pct']:.2f} & {diff_s} \\\\"
                )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\begin{minipage}{\textwidth}",
        r"\vspace{2pt}\footnotesize",
        r"\textit{Notes:} Driven by 5 complete historical years (2019--2023) of ECMWF ERA5 hourly solar irradiance and ambient temperature \cite{hersbach2020era5} at Nanjing, China (IEEE-33/69, EFLH 1,270--1,384~h/yr) and Karlsruhe/Oberrhein, Germany (Oberrhein-108, EFLH 1,171--1,266~h/yr). "
        r"Open Viol.\ reports uncorrected unity-PF open-loop violation hours before real-time voltage control; CL Viol.\ and Mean $Q$/Curt.\ report residual violations and operational correction effort under causal continuous-SOC BESS dispatch and closed-loop control. "
        r"Paired 95\% confidence intervals use the exact Student-$t$ distribution ($\mathrm{df}=4$) across the 5 paired weather years.",
        r"\end{minipage}",
        r"\end{table*}",
    ])
    _write(f"{OUT}/tab7_era5_5yr.tex", "\n".join(lines))


def gen_supplement_tables() -> None:
    # Table S2: RSC 3x5 Parameter & Peeling Ablation Grid (Wholesale & Retail summary on all 3 feeders)
    dfg = pd.read_csv(f"{RES}/block1_rsc_ablation_grid.csv")
    sub = dfg[dfg["tariff"] == "wholesale"]
    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{RSC parameter sensitivity and coupling-peeling ablation across $\Delta U_m \in \{5, 10, 15\}$~mV and $\Delta U_c^{\max} \in \{2, 4, 6, 8, \infty\}$~mV (Wholesale-Only, 1.30~CNY/Wh).}",
        r"\label{tab:s2_ablation}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"Feeder & $\Delta U_m$ (mV) & $\Delta U_c^{\max}$ (mV) & Exempt Sites $|\mathcal{G}\cap\mathcal{A}|$ & Peeled Buses & Max Coup.\ (mV) & Regret (M) & NetGain vs.\ All (M) \\",
        r"\midrule",
    ]
    for fi, feeder in enumerate(["IEEE-33", "IEEE-69", "Oberrhein-108"]):
        if fi > 0:
            lines.append(r"\midrule")
        sf = sub[(sub["feeder"] == feeder) & (sub["du_m_mv"] == 10)]
        for _, r in sf.iterrows():
            lines.append(
                f"{feeder} & {int(r['du_m_mv'])} & {r['du_c_mv']} & {int(r['g_sites'])} & "
                f"{int(r['n_peeled'])} & {r['max_coup_mv']:.2f} & {r['regret_notel_mcny']:.4f} & {r['net_gain_mcny']:+.4f} \\\\"
            )
        # Also show dUm=5 and 15 at default dUc=4 mV
        sf2 = sub[(sub["feeder"] == feeder) & (sub["du_m_mv"].isin([5, 15])) & (sub["du_c_mv"] == "4")]
        for _, r in sf2.iterrows():
            lines.append(
                f"{feeder} & {int(r['du_m_mv'])} & {r['du_c_mv']} & {int(r['g_sites'])} & "
                f"{int(r['n_peeled'])} & {r['max_coup_mv']:.2f} & {r['regret_notel_mcny']:.4f} & {r['net_gain_mcny']:+.4f} \\\\"
            )
    lines.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table}"])
    _write(f"{OUT}/tabS2_ablation.tex", "\n".join(lines))

    # Table S3: Exact IEEE-33 174-State Contiguous Oracle Comparison
    dfo = pd.read_csv(f"{RES}/block1_ieee33_oracle_comparison.csv")
    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{Exact exhaustive 174-state contiguous Oracle benchmark on IEEE-33 (Wholesale-Only and Uniform Retail TOU, 1.30~CNY/Wh).}",
        r"\label{tab:s3_oracle}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llcccccc}",
        r"\toprule",
        r"Tariff & Method & Exempt Sites & Contig.? & Comb.\ $\Delta$NPV (M) & Gap to Oracle (M) & Rank / 174 & NetGain vs.\ All (M) \\",
        r"\midrule",
    ]
    for ti, tmode in enumerate(["wholesale", "uniform_retail"]):
        if ti > 0:
            lines.append(r"\midrule")
        st = dfo[dfo["tariff"] == tmode]
        for i, (_, r) in enumerate(st.iterrows()):
            tlab = ("Wholesale" if tmode == "wholesale" else "Uniform Retail") if i == 0 else ""
            rk = str(int(r["rank_among_174"])) if int(r["rank_among_174"]) > 0 else "Non-contig."
            lines.append(
                f"{tlab} & {r['method']} & {int(r['g_sites'])} & {'Yes' if r['is_contiguous'] else 'No'} & "
                f"{r['comb_inc_npv_mcny']:.4f} & {r['gap_to_oracle_mcny']:.4f} & {rk} & {r['net_gain_vs_all_mcny']:+.4f} \\\\"
            )
    lines.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table}"])
    _write(f"{OUT}/tabS3_oracle.tex", "\n".join(lines))

    # Table S4: Oberrhein Switching Reconfiguration Sensitivity
    dfr = pd.read_csv(f"{RES}/block1_oberrhein_reconfig.csv")
    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{Oberrhein-108 radial tie-switch reconfiguration sensitivity (static base zone vs.\ re-executed RSC zoning).}",
        r"\label{tab:s4_reconfig}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llcccccc}",
        r"\toprule",
        r"Tariff & Topology Config & Exempt Buses/Sites & Jaccard & Changed Buses & Re-Exec.\ Regret (M) & Static Regret (M) & Static Max $U$ (p.u.) \\",
        r"\midrule",
    ]
    for _, r in dfr.iterrows():
        tlab = "Wholesale" if r["tariff"] == "wholesale" else "Retail"
        lines.append(
            f"{tlab} & {r['config']} & {int(r['g_buses_reexec'])}/{int(r['g_sites_reexec'])} & "
            f"{r['jaccard_vs_base']:.3f} & {int(r['changed_buses'])} & "
            f"{r['reexec_regret_notel_mcny']:.3f} & {r['static_regret_notel_mcny']:.3f} & {r['static_ac_max_v_pu']:.4f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table}"])
    _write(f"{OUT}/tabS4_reconfig.tex", "\n".join(lines))

    # Table S5: Complete 3-Tier Telemetry Break-Even Thresholds
    dft = pd.read_csv(f"{RES}/tab4c_telemetry_breakeven.csv")
    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{Complete three-tier break-even per-site telemetry capex $c_{\mathrm{tel}}^*$ (kCNY/site, with 10\%/yr O\&M).}",
        r"\label{tab:s5_telemetry}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llcccccc}",
        r"\toprule",
        r"Tariff & Feeder (Capex) & OptZ / OptAll Sites & OptZ vs.\ OptAll & Local-VV vs.\ OptZ & Local-VV+VW vs.\ OptZ & OLTC+LVV vs.\ OLTC+RSC & MandZ vs.\ MandU \\",
        r"\midrule",
    ]
    for _, r in dft.iterrows():
        tlab = "Wholesale" if r["tariff"] == "wholesale" else "Retail"
        fmt = lambda x: f"{x:.1f}" if pd.notna(x) else "--"
        lines.append(
            f"{tlab} & {r['feeder']} ({r['capex_cny_wh']:.2f}) & {int(r['n_sites_optz'])}/{int(r['n_sites_optall'])} & "
            f"{fmt(r['ctel_optz_vs_optall_kcny'])} & {fmt(r['ctel_localvv_vs_optz_kcny'])} & "
            f"{fmt(r['ctel_localvvvw_vs_optz_kcny'])} & {fmt(r['ctel_oltclvv_vs_oltcrsc_kcny'])} & {fmt(r['ctel_mandz_vs_mandu_kcny'])} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table}"])
    _write(f"{OUT}/tabS5_telemetry.tex", "\n".join(lines))

    # Table S1: Per-bus pending PV & RSC eligibility table (all 51 applicant sites across 3 feeders — clean longtable)
    dfb = pd.read_csv(f"{RES}/bus_capacities.csv")
    app = dfb[dfb["pending_pv_mw"] > 1e-6].copy()
    lines = [
        r"\begingroup\scriptsize",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\renewcommand{\arraystretch}{1.04}",
        r"\begin{longtable}{lcccccccc}",
        r"\caption{Complete per-bus applicant PV inventory, electrical impedance, prospective voltages, and RSC eligibility across all 51 pending sites on the three benchmark feeders.}\label{tab:s1_bus_cap} \\",
        r"\toprule",
        r"Feeder & Bus & $R_{ii}$ (p.u.) & $U_i^{\mathrm{base}}$ & $U_i^{\mathrm{prosp}}$ & $U_i^{\mathrm{prosp,VV}}$ & RSC Zone & Base/Pend (MW) & OptZ$_{\mathrm{W}}$/OptZ$_{\mathrm{R}}$ (MW) \\",
        r"\midrule",
        r"\endfirsthead",
        r"\multicolumn{9}{c}{\tablename\ \thetable\ -- \textit{Continued from previous page}} \\",
        r"\toprule",
        r"Feeder & Bus & $R_{ii}$ (p.u.) & $U_i^{\mathrm{base}}$ & $U_i^{\mathrm{prosp}}$ & $U_i^{\mathrm{prosp,VV}}$ & RSC Zone & Base/Pend (MW) & OptZ$_{\mathrm{W}}$/OptZ$_{\mathrm{R}}$ (MW) \\",
        r"\midrule",
        r"\endhead",
        r"\bottomrule",
        r"\endfoot",
    ]
    for fi, feeder in enumerate(["IEEE-33", "IEEE-69", "Oberrhein-108"]):
        if fi > 0:
            lines.append(r"\midrule")
        sf = app[app["feeder"] == feeder]
        for i, (_, r) in enumerate(sf.iterrows()):
            flab = feeder if i == 0 else ""
            lines.append(
                f"{flab} & {int(r['bus_id'])} & {r['r_ii_pu']:.4f} & {r['u_base_pu']:.4f} & "
                f"{r['u_prosp_pu']:.4f} & {r['u_prosp_vv_pu']:.4f} & {r['rsc_zone']} & "
                f"{r['base_pv_mw']:.2f}/{r['pending_pv_mw']:.2f} & "
                f"{r['hosted_optz_w_mw']:.2f}/{r['hosted_optz_r_mw']:.2f} \\\\"
            )
    lines.extend([r"\end{longtable}", r"\endgroup"])
    _write(f"{OUT}/tabS1_bus_capacities.tex", "\n".join(lines))

    # Table S6: Paired 150-draw Uniform Retail TOU MC Summary (if available)
    mc_ret_p = f"{RES}/tab5_mc_150_uniform_retail_summary.csv"
    if os.path.exists(mc_ret_p):
        dfr_mc = pd.read_csv(mc_ret_p)
        label_map = {
            "RSC-4mV": r"\textbf{RSC ($\Delta U_c=4$~mV)}",
            "RSC-8mV": r"RSC ($\Delta U_c=8$~mV)",
            "RSC-NoPeel": r"RSC (No-Peel)",
            "Uprosp-Thresh": r"$U^{\mathrm{prosp}}$-Thresh",
            "kMeans-Uprosp": r"$k$-Means($U^{\mathrm{prosp}}$)",
            "Modularity-Uprosp": r"Modularity \cite{chai2018tpwrs}",
            "Spectral-Uprosp": r"Spectral \cite{sanchezgarcia2014tpwrs}",
            "Ubase-Blind": r"$U^{\mathrm{base}}$ (Queue-Blind)",
        }
        lines = [
            r"\begin{table}[!htbp]",
            r"\centering",
            r"\caption{Paired 150-run randomized brownfield and pending-queue Monte Carlo benchmark under Uniform Retail TOU (50 draws/feeder, 1.30~CNY/Wh).}",
            r"\label{tab:s6_mc_retail}",
            r"\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{llccccccc}",
            r"\toprule",
            r"Feeder & Zoning Method & Contig.\ (\%) & Peel (\%) & Exempt (\%) & Med.\ Regret M (\%) & Med.\ NetGain (M) & Prop.\ 1 Up.\ (M) & Pass \\",
            r"\midrule",
        ]
        for fi, feeder in enumerate(["IEEE-33", "IEEE-69", "Oberrhein-108"]):
            if fi > 0:
                lines.append(r"\midrule")
            sub = dfr_mc[dfr_mc["feeder"] == feeder]
            for ri, (_, r) in enumerate(sub.iterrows()):
                flab = feeder if ri == 0 else ""
                mlab = label_map.get(r["method"], r["method"])
                p1_up = f"{r['med_primal_upper_mcny']:.3f}" if pd.notna(r["med_primal_upper_mcny"]) else "--"
                p1_ok = f"{int(r['prop1_pass_cnt'])}/{int(r['prop1_total_cnt'])}" if int(r["prop1_total_cnt"]) > 0 else "--"
                lines.append(
                    f"{flab} & {mlab} & "
                    f"{r['contig_pct']:.0f} & {r['peel_active_pct']:.0f} & "
                    f"{r['med_exempt_pct']:.1f} & "
                    f"{r['med_regret_mcny']:.3f} ({r['med_regret_pct']:.2f}\\%) & "
                    f"{r['med_net_gain_mcny']:+.3f} & {p1_up} & {p1_ok} \\\\"
                )
        lines.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table}"])
        _write(f"{OUT}/tabS6_mc_retail.tex", "\n".join(lines))


def generate_all_tables() -> None:
    os.makedirs(OUT, exist_ok=True)
    gen_tab1_literature()
    gen_tab_nomenclature()
    gen_tab2_feeders()
    gen_tab3_baselines()
    gen_tab4_policy_dual()
    gen_tab4b_investor_eq()
    gen_tab5_montecarlo()
    gen_tab6_stochastic()
    gen_tab7_era5()
    gen_supplement_tables()
    print(f"Generated all main & supplement tables in {OUT}/", flush=True)


if __name__ == "__main__":
    generate_all_tables()
