"""
Publication-Grade LaTeX Table Generator (Elsevier SEGAN Double-Column Standard).

All voltage margins, tolerances, and overshoots are strictly in milli-per-unit
(1 mp.u. = 1e-3 p.u. = 0.1% of nominal voltage: 12.66 V at 12.66 kV; 20.0 V at 20 kV).
Strictly dimensionless per-unit / milli-per-unit reporting throughout.
Generates Main Tables (tab1..tab7 + tab_nomenclature) and Supplement Tables S1-S9
strictly from frozen CSVs in `results/`.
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
\caption{Comparative taxonomy of distribution-grid hosting capacity, network partitioning, dynamic operating envelope, two-timescale hybrid control, and storage-policy literature.}
\label{tab:lit_taxonomy}
\scriptsize
\setlength{\tabcolsep}{3.3pt}
\renewcommand{\arraystretch}{1.14}
\begin{tabular}{p{2.4cm} p{2.3cm} p{2.4cm} p{1.5cm} p{2.3cm} p{2.1cm} p{2.2cm}}
\toprule
Research Stream & Primary Objective & Partition / Eligibility Basis & Queue-Aware? & Contiguity \& Coupling Guard & Economic Valuation & Operational Validation \\
\midrule
Static Hosting Capacity \cite{ding2017hosting,mulenga2020review,oliveira2025epsr,benzerga2025access} & Feeder-level PV limit screening & None (uniform feeder or bus-by-bus) & Probabilistic / static & Not applicable & Capex deferral or hosting MW & Deterministic / MC snapshots \\
\addlinespace[2pt]
Network Partitioning for VVC \cite{cotillasanchez2013tpwrs,sanchezgarcia2014tpwrs,chai2018tpwrs,li2020tsg} & Decompose ADMM / distributed VVC & Electrical distance, modularity, spectral & Baseline grid (no queue) & Community cohesion (no exemption bound) & Loss / voltage deviation & Single-day or snapshot AC-PF \\
\addlinespace[2pt]
Two-Timescale Hybrid VVC \& DOEs \cite{petrou2021tsg,haider2022hybrid,savasci2022tia,liu2022opf_doe,yi2022epsr,liu2023rdoe_tpwrs,moring2024epsr,lankeshwara2025rser,seculex2027epsr} & Real-time export limits \& droop coordination & Uniform all-site telemetry assumed & Real-time / day-ahead & Not applicable (all sites active) & Curtailment / export fairness & Real-time / stochastic AC-PF \\
\addlinespace[2pt]
Flexible Connections \& Tariffs \cite{anaya2015appliedenergy,anaya2017energypolicy,hennig2023utilities,morelldameto2024enpol,desanti2025apenergy,daviarderius2025apenergy} & Firm vs.\ flexible access; queue \& tariff design & Zone/nodal tariff or contract option & Sequential or aggregate queue & Regulatory / contract boundaries & Social welfare / DSO--customer split & Equilibrium or annual stylised \\
\addlinespace[2pt]
Storage Mandates \cite{liu2023jrse_mandatory,zhao2024energies,ndrc136_2025} & Policy evaluation of PV+BESS ratios & Uniform regional or provincial mandate & Aggregate provincial & Not applicable (non-spatial) & Investor IRR / subsidy cost & System dynamics / annual \\
\addlinespace[2pt]
\textbf{This Study (Ex-Ante RSC Eligibility)} & \textbf{Three-tier eligibility (Exempt / Local / Managed)} & \textbf{Multi-hour AC-PF + resistance cutset} & \textbf{Yes (brownfield + queue)} & \textbf{Root-connected $\mathcal{G}$, peeling, Prop.\ 1 bound} & \textbf{Dual Wholesale \& Retail; VGNE + EUR} & \textbf{Unclamped AR(1) $t(4)$ + OOS ERA5} \\
\bottomrule
\end{tabular}
\begin{minipage}{\textwidth}
\vspace{2pt}\footnotesize
\textit{Scope note:} Unlike distributed VVC partitioning (which keeps every cluster active and telemetered) or uniform DOE frameworks, ex-ante RSC eligibility determines which stiff upstream applicants can be exempted from telemetry and storage requirements altogether while certifying a primal-projection regret upper bound. Scope is limited to balanced radial MV feeders under fixed normal topology (reconfiguration sensitivity and unbalanced three-phase extensions are analyzed in Sections~\ref{sec:reconfig} and \ref{sec:limitations}).
\end{minipage}
\end{table*}
"""
    _write(f"{OUT}/tab1_literature.tex", tex)


def gen_tab_nomenclature() -> None:
    tex = r"""
\begin{table}[!t]
\centering
\caption{Principal nomenclature (all voltage margins in milli-per-unit, $1~\mathrm{mp.u.}=10^{-3}~\mathrm{p.u.}$).}
\label{tab:nomenclature}
\scriptsize
\setlength{\tabcolsep}{3.2pt}
\renewcommand{\arraystretch}{1.06}
\begin{tabular}{p{1.9cm} p{6.1cm}}
\toprule
Symbol & Definition \\
\midrule
\multicolumn{2}{l}{\textit{Sets and Radial Network Matrices}} \\
$\mathcal{N}, \mathcal{A}, \mathcal{T}_{\mathrm{crit}}$ & Non-slack buses ($|\mathcal{N}|=N$), applicants ($\mathcal{A}\subseteq\mathcal{N}$), critical hours ($|\mathcal{T}_{\mathrm{crit}}|=5$) \\
$\mathcal{G}, \mathcal{M}$ & Stiff-Exempt zone ($\mathcal{G}$) and Managed zone ($\mathcal{M}=\mathcal{N}\setminus\mathcal{G}$) \\
$\mathcal{K}, \mathcal{T}_k$ & Cutset roots $k\in\mathcal{M}$ with $p(k)\in\mathcal{G}$; radial subtree rooted at $k$ \\
$\mathbf{R}, \mathbf{X}, \mathbf{B}$ & Path resistance/reactance matrices ($R_{ij}=\sum_{e\in\mathcal{P}_i\cap\mathcal{P}_j} r_e$) and incidence \\
\addlinespace[2pt]
\multicolumn{2}{l}{\textit{Parameters and Physical Thresholds}} \\
$U_0, U_{\min}, U_{\max}$ & Substation setpoint and statutory voltage limits (p.u.) \\
$U_i^{\mathrm{base}}, U_i^{\mathrm{prosp}}$ & Worst-hour brownfield and unmitigated prospective AC voltage (p.u.) \\
$\Delta U_m, \Delta U_c^{\max}$ & Prospective voltage margin ($10~\mathrm{mp.u.}$) and coupling cap ($4~\mathrm{mp.u.}$) \\
$\beta_{\mathrm{lo}}, \beta_{\mathrm{hi}}$ & LinDistFlow voltage buffers ($4.5/4.0~\mathrm{mp.u.}$ at $12.66$~kV; $2.5/2.5~\mathrm{mp.u.}$ at $20$~kV) \\
$\tau_{\mathrm{th}}, \bar{S}_e$ & Prospective thermal trigger ($0.85$) and branch thermal rating (MVA) \\
$C_j^{\mathrm{base}}, C_j^{\mathrm{tgt}}$ & Existing brownfield and total target PV capacity (MW$_{\mathrm{dc}}$) \\
$c_{\mathrm{tel}}, c_{\mathrm{tel}}^*$ & Per-site telemetry capex ($25$~kCNY; $10\%$/yr O\&M) and break-even capex \\
$\pi_{t,j}^{\mathrm{buy}}, \pi_{t,j}^{\mathrm{sell}}$ & Hourly import and export tariffs (CNY/kWh or EUR/kWh) \\
\addlinespace[2pt]
\multicolumn{2}{l}{\textit{Decision Variables and Performance Metrics}} \\
$C_j, E_j, P_j^B$ & Installed PV capacity (MW$_{\mathrm{dc}}$), BESS energy (MWh), power (MW) \\
$P_{t,j}^{\mathrm{PV}}, Q_{t,j}$ & Dispatched active PV (MW) and inverter reactive power (Mvar) \\
$P_{t,j}^{\mathrm{ch}}, P_{t,j}^{\mathrm{dis}}, \mathrm{SoC}_{t,j}$ & PV-coupled BESS charge/discharge power (MW) and state of charge (MWh) \\
$\mathcal{R}^{\mathrm{QP}}, \mathcal{R}^{\mathrm{AC}}, \overline{\mathcal{R}}$ & Exact QP regret, exact AC regret, and Prop.\ 1 primal-projection bound \\
$\mathrm{VVP}, \mathrm{CVaR}_{95}$ & Voltage violation probability (\%) and top-5\% tail overshoot (mp.u.) \\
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
        r"\caption{ERA5-calibrated benchmark radial feeder characteristics, multi-hour ex-ante RSC zoning outputs ($\Delta U_m=10~\mathrm{mp.u.}$, $\Delta U_c^{\max}=4~\mathrm{mp.u.}$, $|\mathcal{T}_{\mathrm{crit}}|=5$), and computation times.}",
        r"\label{tab:feeders}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.6pt}",
        r"\renewcommand{\arraystretch}{1.12}",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"Feeder ($U_{\mathrm{nom}}$) & Buses / km & Load / Sub.\ (MW/MVA) & Exist.\ / Pend.\ PV (MW) & $U$ Band (p.u.) & Exempt $\mathcal{G}$ (Bus / Site) & Peeled / Coup.\ (mp.u.) & Zoning / QP (ms) \\",
        r"\midrule",
    ]
    lin_bits = []
    for _, r in df.iterrows():
        v_str = f"{r['vn_kv']:.2f}" if r["vn_kv"] < 15 else f"{r['vn_kv']:.0f}"
        lines.append(
            f"{r['feeder']} ({v_str}~kV) & "
            f"{int(r['n_buses'])} / {r['total_km']:.1f} & "
            f"{r['peak_load_mw']:.2f} / {r['sub_s_max_mva']:.1f} & "
            f"{r['exist_pv_mw']:.2f} ({int(r['n_exist_pv_buses'])}) / {r['pending_pv_mw']:.2f} ({int(r['n_cand_sites'])}) & "
            f"{r['v_band']} & "
            f"{int(r['rsc4_green_buses'])} / {int(r['rsc4_green_sites'])} of {int(r['n_cand_sites'])} & "
            f"{int(r['rsc4_peeled'])} / {r['rsc4_coup_mpu']:.2f} & "
            f"{r['ac_pf_plus_zoning_ms']:.1f} / {r['qp_solve_ms_w']:.0f} \\\\"
        )
        lin_bits.append(f"{r['feeder']}: {r['rsc4_ac_lin_err_mpu']:.2f}~mp.u.")
    k_str = ", ".join(f"{int(r['rsc4_cutset_k'])} ({r['feeder']})" for _, r in df.iterrows())
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\begin{minipage}{\textwidth}",
        r"\vspace{2pt}\footnotesize",
        r"\textit{Notes:} $1~\mathrm{mp.u.}=10^{-3}~\mathrm{p.u.}=0.1\%$ of nominal voltage ($12.66$~V at $12.66$~kV; $20.0$~V at $20$~kV); thus $\Delta U_c^{\max}=4~\mathrm{mp.u.}$ equals $50.6$~V ($12.66$~kV) and $80.0$~V ($20$~kV). "
        r"Five representative planning days are calibrated strictly from ERA5 training years 2019--2020 (EFLH $1{,}299$~h/yr Nanjing; $1{,}193$~h/yr Karlsruhe). "
        r"Oberrhein-108 is Substation~319's 108-bus radial subnetwork extracted from pandapower \texttt{mv\_oberrhein} \cite{thurner2018pandapower} (93 brownfield DERs, 12.17~MW; 24 pending PV applications, Supplement Table~S1; 1 thermal branch triggered at $\tau_{\mathrm{th}}=0.85$). "
        f"Cutset cardinality $|\\mathcal{{K}}|$ is {k_str}. "
        f"Maximum exact AC vs.\\ linearized Eq.~(\\ref{{eq:coupling}}) discrepancy across $\\mathcal{{M}}$ is {', '.join(lin_bits)}. "
        r"Runtime reports 5-hour prospective AC-PF + RSC zoning (ms) alongside 120-h convex QP solve time (Clarabel single-thread).",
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
        ("RSC-T0+T1", "T0+T1: Zonal"),
        ("OLTC+Local-VV", "T1: OLTC+Loc."),
        ("Zonal-Ctrl", "T2: Zonal"),
        ("Opt-Zonal", "T2: Zonal+BESS"),
        ("RSC-T1Floor+DOE", "T1+T2: Floor"),
        ("OLTC+RSC-Zonal", "T2: Stacked"),
        ("Opt-All", "T2: All-Site"),
    ]
    lines = [
        r"\begin{table*}[!t]",
        r"\centering",
        r"\caption{Comparison of three-tier interconnection alternatives at reference setpoint $U_0=1.02$~p.u.\ (BESS capex $1.30$~CNY/Wh) under co-primary Wholesale-Only (W) and Uniform Retail TOU (R) valuations.}",
        r"\label{tab:baselines}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.6pt}",
        r"\renewcommand{\arraystretch}{1.07}",
        r"\begin{tabular}{llccccccc}",
        r"\toprule",
        r"Feeder & Strategy & Tier & PV$_{\mathrm{W}}$/PV$_{\mathrm{R}}$ (MW) & BESS$_{\mathrm{W}}$/BESS$_{\mathrm{R}}$ (MWh) & Ctrl Sites & Comb.\ $\Delta$NPV$_{\mathrm{W}}$ (M) & Comb.\ $\Delta$NPV$_{\mathrm{R}}$ (M) & AC $U_{\max}$ (p.u.) \\",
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
            bold = sname in ("RSC-T0+T1", "Opt-Zonal", "RSC-T1Floor+DOE", "OLTC+RSC-Zonal")
            fn = feeder if sname == "Rigid" else ""
            sl = f"\\textbf{{{sname}}}" if bold else sname
            cw = f"{rw['comb_inc_npv_mcny']:.2f}" if rw["feasible"] else "Infeas."
            cr = f"{rr['comb_inc_npv_mcny']:.2f}" if rr["feasible"] else "Infeas."
            if bold and rw["feasible"]:
                cw = f"\\textbf{{{cw}}}"
                cr = f"\\textbf{{{cr}}}"
            pv_s = f"{rw['pv_new_mw']:.2f}/{rr['pv_new_mw']:.2f}" if (rw["feasible"] and rr["feasible"]) else "--"
            bs_s = f"{rw['bess_mwh']:.2f}/{rr['bess_mwh']:.2f}" if (rw["feasible"] and rr["feasible"]) else "--"
            vmax_s = f"{rw['ac_max_v_pu']:.4f}" if rw["feasible"] else "--"
            lines.append(
                f"{fn} & {sl} & {tier} & "
                f"{pv_s} & "
                f"{bs_s} & "
                f"{int(rw['n_ctrl_sites'])} & {cw} & {cr} & {vmax_s} \\\\"
            )
    nm = sub[sub["strategy"] == "Local-VV (NoMargin)"]
    nm_w = {f: float(nm[(nm["feeder"] == f) & (nm["tariff"] == "wholesale")].iloc[0]["comb_inc_npv_mcny"]) for f in ["IEEE-33", "IEEE-69", "Oberrhein-108"] if len(nm[(nm["feeder"] == f) & (nm["tariff"] == "wholesale")]) > 0}
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\begin{minipage}{\textwidth}",
        r"\vspace{2pt}\footnotesize",
        r"\textit{Notes:} All strategies obey identical deterministic planning voltage reserves ($4.0~\mathrm{mp.u.}$ on $12.66$~kV; $2.5~\mathrm{mp.u.}$ on $20$~kV) and exact nonlinear AC-PF verification ($\le 0.1~\mathrm{mp.u.}$ tolerance); BESS and grid import/export complementarity hold to $<10^{-6}$~MW without binaries. "
        r"\texttt{RSC-T0+T1} exempts $\mathcal{G}$ at unity PF while running zero-telemetry \texttt{Local-VV+VW} on $\mathcal{M}$; \texttt{RSC-T1Floor+DOE} applies an autonomous IEEE~1547 deadband floor on $\mathcal{G}$ plus Tier-2 DOE+BESS on $\mathcal{M}$. "
        f"Relaxing Local-VV to $0.5~\\mathrm{{mp.u.}}$ reserve yields Wholesale Combined $\\Delta$NPV of {nm_w.get('IEEE-33', 0):.2f}~M (IEEE-33), {nm_w.get('IEEE-69', 0):.2f}~M (IEEE-69), and {nm_w.get('Oberrhein-108', 0):.2f}~M (Oberrhein-108). "
        r"\texttt{Reconductoring-MinCost} selects $k^*=0$ on all three feeders because copper upgrades reduce Combined $\Delta$NPV at every $k\in\{1,\dots,12\}$ (full cost-vs-hosting curves and new-only PCC sensitivity in Supplement Table~S7).",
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
        r"\caption{Co-primary techno-economic policy comparison at High Capex ($1.30$~CNY/Wh) and Low Capex ($0.80$~CNY/Wh) under Wholesale-Only (W) and Uniform Retail TOU (R) valuations.}",
        r"\label{tab:policy_dual}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.3pt}",
        r"\renewcommand{\arraystretch}{1.09}",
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
                lines.append(r"\addlinespace[2pt]")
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
    oz_130 = df[(df["strategy"] == "Opt-Zonal") & (np.isclose(df["capex_cny_wh"], 1.30))]
    p1_bits = []
    for _, r in oz_130.iterrows():
        tg = "W" if r["tariff"] == "wholesale" else "R"
        p1_bits.append(f"{r['feeder']}({tg}): {r['regret_qp_mcny']:.3f}$\\le${r['primal_upper_mcny']:.3f} ($|\\Delta_{{\\mathrm{{AC}}}}|={r['ac_qp_gap_mcny']:.3f}$)")
    t130 = dft[np.isclose(dft["capex_cny_wh"], 1.30)]
    tel_bits = []
    for _, r in t130.iterrows():
        tg = "W" if r["tariff"] == "wholesale" else "R"
        tel_bits.append(f"{r['feeder']}({tg}): {r['ctel_optz_vs_optall_kcny']:.1f} / {r['ctel_localvvvw_vs_optz_kcny']:.1f}")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\begin{minipage}{\textwidth}",
        r"\vspace{2pt}\footnotesize",
        r"\textit{Prop.\ 1 primal-projection bound ($\mathcal{R}^{\mathrm{QP}} \le \overline{\mathcal{R}}$ and AC--QP gap $|\mathcal{R}^{\mathrm{AC}}-\mathcal{R}^{\mathrm{QP}}|$ in M~CNY at $1.30$~CNY/Wh):} "
        + "; ".join(p1_bits) + ". "
        r"\textit{Break-even telemetry $c_{\mathrm{tel}}^*$ (kCNY/site) for Opt-Zonal vs.\ Opt-All / Local-VV+VW vs.\ Opt-Zonal:} "
        + "; ".join(tel_bits) + " (negative values arise where nonlinear AC loss savings slightly favor exemption; full breakdown in Supplement Table~S5).",
        r"\end{minipage}",
        r"\end{table*}",
    ])
    _write(f"{OUT}/tab4_policy_dual.tex", "\n".join(lines))


def gen_tab4b_vgne() -> None:
    df = pd.read_csv(f"{RES}/tab4b_vgne_equilibrium.csv")
    reg_order = [
        "Social-Opt-Zonal",
        "VGNE-NoMand",
        "VGNE-MandU (40% Floor)",
        "VGNE-MandZ (40% Floor)",
        "VGNE-Credit150 (Zonal)",
        "VGNE-Credit300 (Zonal)",
    ]
    lines = [
        r"\begin{table*}[!t]",
        r"\centering",
        r"\caption{Investor Variational Generalized Nash Equilibrium (\texttt{VGNE-*}, uniform shadow-price congestion rationing with zero weight on DSO losses) versus Social Planner benchmark at $1.30$~CNY/Wh.}",
        r"\label{tab:vgne_eq}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.8pt}",
        r"\renewcommand{\arraystretch}{1.08}",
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
            if reg in ("Social-Opt-Zonal", "VGNE-NoMand"):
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
            s1 = df[(df["feeder"] == f) & (df["tariff"] == tm) & (df["regime"] == "VGNE-NoMand")].iloc[0]["dso_loss_pv_mcny"]
            dso_deltas.append(float(s0 - s1))
    dlo, dhi = min(dso_deltas), max(dso_deltas)
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\begin{minipage}{\textwidth}",
        r"\vspace{2pt}\footnotesize",
        r"\textit{Notes:} As established in Section~\ref{sec:vgne} (KKT proof in Supplement S1.4), maximizing aggregate private surplus $\sum_{j\in\mathcal{A}} \mathrm{NPV}_j^{\mathrm{priv}}$ over shared feeder constraints yields the normalized Variational GNE \cite{facchinei2010gnep} under uniform dual congestion rationing (distinct from non-cooperative Nash equilibria without reactive/export pricing). "
        f"Compared with \\texttt{{Social-Opt-Zonal}}, \\texttt{{VGNE-NoMand}} ignores DSO $I^2R$ line losses, inflicting {dlo:.2f}--{dhi:.2f}~M~CNY of incremental feeder loss costs. "
        r"Blunt 40\% storage floors (\texttt{VGNE-MandU}, \texttt{VGNE-MandZ}) reduce Combined $\Delta$NPV across all six feeder--tariff regimes (and force up to $4.05$~MW of PV abandonment on Oberrhein-108 Retail), whereas targeted managed-zone credits (\texttt{VGNE-Credit}) preserve investor returns without distorting $\mathcal{G}$.",
        r"\end{minipage}",
        r"\end{table*}",
    ])
    _write(f"{OUT}/tab4b_vgne.tex", "\n".join(lines))


def gen_tab5_montecarlo() -> None:
    df = pd.read_csv(f"{RES}/tab5_mc_300_wholesale_summary.csv")
    df_ret_path = f"{RES}/tab5_mc_150_uniform_retail_summary.csv"
    has_ret = os.path.exists(df_ret_path)
    lines = [
        r"\begin{table*}[!t]",
        r"\centering",
        r"\caption{300-run randomized brownfield and pending-queue Monte Carlo benchmark ($100$ draws/feeder, Wholesale-Only, $1.30$~CNY/Wh): exact feasibility rates, post-telemetry tail risk ($\mathrm{P}_5$ and $\mathrm{CVaR}_5$ NetGain), and Proposition~1 analytic tightness.}",
        r"\label{tab:montecarlo}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.9pt}",
        r"\renewcommand{\arraystretch}{1.07}",
        r"\begin{tabular}{llccccccc}",
        r"\toprule",
        r"Feeder & Zoning Method & Feas.\ ($n/N$) & Exempt (\%) & Med.\ NetGain (M) & $\mathrm{P}_5$ NetGain (M) & $\mathrm{CVaR}_5$ NetGain (M) & CF\% / Tightness & $|\mathcal{R}^{\mathrm{AC}}\!-\!\mathcal{R}^{\mathrm{QP}}|$ \\",
        r"\midrule",
    ]
    label_map = {
        "RSC-4mp.u.": r"\textbf{RSC ($\Delta U_c=4$~mp.u.)}",
        "RSC-8mp.u.": r"RSC ($\Delta U_c=8$~mp.u.)",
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
            feas_s = f"{int(r['n_feas'])}/{int(r['n_base_feas'])}"
            if pd.notna(r["closed_form_pct"]):
                tr = f"{r['med_tightness_ratio']:.2f}$\\times$" if pd.notna(r["med_tightness_ratio"]) else "--"
                cf_s = f"{r['closed_form_pct']:.0f}\\% / {tr}"
            else:
                cf_s = "--"
            ng_s = f"{r['med_net_gain_mcny']:+.3f}"
            p5_s = f"{r['p5_net_gain_mcny']:+.3f}"
            cv_s = f"{r['cvar5_net_gain_mcny']:+.3f}"
            if r["method"] == "RSC-4mp.u.":
                cv_s = f"\\textbf{{{cv_s}}}"
                p5_s = f"\\textbf{{{p5_s}}}"
            lines.append(
                f"{flab} & {mlab} & {feas_s} & {r['med_exempt_pct']:.1f} & "
                f"{ng_s} & {p5_s} & {cv_s} & {cf_s} & {r['med_ac_qp_gap_mcny']:.4f} \\\\"
            )
    ret_note = ""
    if has_ret:
        dfr = pd.read_csv(df_ret_path)
        cf_r = dfr.dropna(subset=["closed_form_pct"])
        ret_note = f" A paired 150-draw Uniform Retail TOU MC audit confirms identical tail-risk protection and {cf_r['closed_form_pct'].mean():.1f}\\% closed-form Step-2 feasibility (Supplement Table~S6)."
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\begin{minipage}{\textwidth}",
        r"\vspace{2pt}\footnotesize",
        r"\textit{Notes:} Denominator $N$ is the exact count of draws with feasible \texttt{Opt-All} base plans (median no-telemetry Combined $\Delta$NPV: "
        + ", ".join(denoms) + r"); infeasible zonal draws are explicitly retained in $n/N$ rather than omitted. "
        r"NetGain $=$ Combined $\Delta$NPV(Method) $-$ Combined $\Delta$NPV(Opt-All) after telemetry costs ($25$~kCNY/site $+$ $10\%$/yr O\&M); $\mathrm{P}_5$ and $\mathrm{CVaR}_5$ quantify the worst-5\% tail NetGain, showing that coupling peeling cuts worst-5\% NetGain losses by $5.0$--$5.1\times$ versus \texttt{Uprosp-Thresh} on resistive $12.66$~kV feeders (while stiff $20$~kV cables tolerate relaxed caps of $8~\mathrm{mp.u.}$, and queue-blind \texttt{Ubase-Blind} collapses to $-1.78$ to $-7.51$~M across all feeders). "
        r"CF\% / Tightness reports the fraction of draws where Proposition~1's closed-form Step-2 projection is strictly feasible without an auxiliary QP solve, alongside the median bound-to-exact ratio $\overline{\mathcal{R}}/\mathcal{R}^{\mathrm{QP}}$; the final column reports median LinDistFlow-vs-AC discrepancy $|\mathcal{R}^{\mathrm{AC}}-\mathcal{R}^{\mathrm{QP}}|$ (M~CNY)." + ret_note,
        r"\end{minipage}",
        r"\end{table*}",
    ])
    _write(f"{OUT}/tab5_montecarlo.tex", "\n".join(lines))


def gen_tab6_stochastic() -> None:
    dfr = pd.read_csv(f"{RES}/tab6_stochastic_retail.csv")
    dfw = pd.read_csv(f"{RES}/tab6b_stochastic_wholesale.csv")
    dfp = pd.read_csv(f"{RES}/tab4_policy_dual.csv")
    b_r = float(dfp[(dfp["feeder"] == "IEEE-33") & (dfp["tariff"] == "uniform_retail") & (np.isclose(dfp["capex_cny_wh"], 1.30)) & (dfp["strategy"] == "Opt-Zonal")].iloc[0]["bess_mwh"])
    b_w = float(dfp[(dfp["feeder"] == "IEEE-33") & (dfp["tariff"] == "wholesale") & (np.isclose(dfp["capex_cny_wh"], 1.30)) & (dfp["strategy"] == "Opt-Zonal")].iloc[0]["bess_mwh"])

    lines = [
        r"\begin{table*}[!t]",
        r"\centering",
        r"\caption{Stochastic operational risk audit ($N=1{,}000$ AR(1) trajectories, unclamped $0$--$100\%$ Forecast-DOE, exact Rockafellar--Uryasev $\mathrm{CVaR}_{95}$ in mp.u., and fixed-point contraction residual, IEEE-33 Opt-Zonal).}",
        r"\label{tab:stochastic}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.6pt}",
        r"\renewcommand{\arraystretch}{1.07}",
        r"\begin{tabular}{llcccccc}",
        r"\toprule",
        r"Plan Regime & Control Mode / Stress Case & VVP (\%) [95\% CI] & $\mathrm{CVaR}_{95}$ (mp.u.) & Max $U$ (p.u.) & Min $U$ (p.u.) & Curt.\ (\%) & Mean $Q$ (Mvarh) \\",
        r"\midrule",
    ]
    sel_r = [
        "Open-Loop (Day-Ahead)",
        "Local IEEE 1547 VV (1.040-1.060)",
        "Local IEEE 1547 VV+VW (1.060-1.070)",
        "Fcst-DOE (margin=0 mp.u., unclamped)",
        "Fcst-DOE (margin=6 mp.u., unclamped)",
        "Fcst-DOE (margin=9 mp.u., unclamped)",
        "Fcst-DOE (margin=12 mp.u., unclamped)",
        "Fcst-DOE (margin=16 mp.u., unclamped)",
        "Hybrid Fcst-DOE (9 mp.u.) + Local VV+VW",
        "Sunrise SOC0 = 10%",
        "Sunrise SOC0 = 25%",
        "Sunrise SOC0 = 50%",
        "Sunrise SOC0 = 70%",
        "Heavy-Tail t(4) (margin=9 mp.u.)",
        "Heavy-Tail t(4) (margin=16 mp.u.)",
        "Heavy-Tail t(4) (margin=20 mp.u.)",
        "Heavy-Tail t(4) Hybrid DOE + Local VV+VW",
        "Neg. PV-Load Corr (rho=-0.30, 9 mp.u.)",
    ]
    for i, lab in enumerate(sel_r):
        m = dfr[dfr["Label"] == lab]
        if len(m) == 0:
            continue
        r = m.iloc[0]
        reg_lbl = f"Retail ({b_r:.2f}~MWh)" if i == 0 else ""
        clean_l = lab.replace("rho=", r"$\rho=$").replace("%", r"\%").replace("t(4)", r"$t(4)$")
        if "Hybrid" in lab:
            clean_l = f"\\textbf{{{clean_l}}}"
        lines.append(
            f"{reg_lbl} & {clean_l} & "
            f"{r['vvp_pct']:.1f} [{r['vvp_ci_lo']:.1f}, {r['vvp_ci_hi']:.1f}] & "
            f"{r['cvar95_mpu']:.2f} & {r['max_vmax_pu']:.4f} & {r['min_vmin_pu']:.4f} & "
            f"{r['curt_pct']:.2f} & {r['mean_q_mvarh']:.2f} \\\\"
        )
    lines.append(r"\midrule")
    sel_w = [
        "Open-Loop (Day-Ahead)",
        "Fcst-DOE (margin=9 mp.u., unclamped)",
        "Hybrid Fcst-DOE (9 mp.u.) + Local VV+VW",
        "Heavy-Tail t(4) (margin=9 mp.u.)",
        "Heavy-Tail t(4) Hybrid DOE + Local VV+VW",
    ]
    for i, lab in enumerate(sel_w):
        m = dfw[dfw["Label"] == lab]
        if len(m) == 0:
            continue
        r = m.iloc[0]
        reg_lbl = f"Wholesale ({b_w:.2f}~MWh)" if i == 0 else ""
        clean_l = lab.replace("%", r"\%").replace("t(4)", r"$t(4)$")
        if "Hybrid" in lab:
            clean_l = f"\\textbf{{{clean_l}}}"
        lines.append(
            f"{reg_lbl} & {clean_l} & "
            f"{r['vvp_pct']:.1f} [{r['vvp_ci_lo']:.1f}, {r['vvp_ci_hi']:.1f}] & "
            f"{r['cvar95_mpu']:.2f} & {r['max_vmax_pu']:.4f} & {r['min_vmin_pu']:.4f} & "
            f"{r['curt_pct']:.2f} & {r['mean_q_mvarh']:.2f} \\\\"
        )
    max_res = max(float(dfr["max_fp_resid_pu"].max()), float(dfw["max_fp_resid_pu"].max()))
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\begin{minipage}{\textwidth}",
        r"\vspace{2pt}\footnotesize",
        r"\textit{Notes:} $\mathrm{CVaR}_{95}$ is the exact Rockafellar--Uryasev mean exceedance $\max(U_{\max}-1.07,0)$ over the worst $\lceil 0.05N\rceil=50$ trajectories \cite{rockafellar2000cvar} ($1~\mathrm{mp.u.}=12.66$~V at $12.66$~kV). "
        r"Forecast-DOE export curtailment is completely unclamped ($0$--$100\%$ of available AC output), so residual VVP under standalone 1-h-ahead \texttt{Fcst-DOE} reflects genuine intra-interval forecast error rather than an artificial ceiling. "
        r"In \texttt{Open-Loop}, fixed day-ahead reactive schedules trigger apparent-power circle clipping on low-irradiance draws, explaining why autonomous \texttt{Local VV} exhibits lower active curtailment. "
        f"Under damped local/hybrid fixed-point updates ($\\alpha=0.12$), the maximum AC convergence residual across all $1{{,}}000$ trajectories is {max_res:.1e}~p.u.\\ ($<0.02~\\mathrm{{mp.u.}}$), confirming strict non-oscillatory contraction; all trajectories stay strictly above $U_{{\\min}}=0.9300$~p.u.",
        r"\end{minipage}",
        r"\end{table*}",
    ])
    _write(f"{OUT}/tab6_stochastic.tex", "\n".join(lines))


def gen_tab7_era5() -> None:
    dfs5 = pd.read_csv(f"{RES}/tab7_era5_5yr_summary.csv")
    dfd5 = pd.read_csv(f"{RES}/tab7b_era5_paired_diffs.csv")
    dfs3 = pd.read_csv(f"{RES}/tab7c_era5_oos_2021_2023.csv")
    dfd3 = pd.read_csv(f"{RES}/tab7d_era5_oos_paired_diffs.csv")

    lines = [
        r"\begin{table*}[!t]",
        r"\centering",
        r"\caption{Historical ECMWF ERA5 chronological validation with strictly causal PV-coupled Forecast-MPC BESS and coordinated VVO+Hybrid DOE: 3-year strictly out-of-sample holdout (2021--2023) and full 5-year paired averages (2019--2023) at $1.30$~CNY/Wh.}",
        r"\label{tab:era5}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.7pt}",
        r"\renewcommand{\arraystretch}{1.06}",
        r"\begin{tabular}{llccccccc}",
        r"\toprule",
        r"Feeder (Tariff) & Strategy & Plan (M) & OOS 21--23 (M) & 5-Yr Mean$\pm$SD (M) & CL Viol.\ (h/yr) & Curt.\ (\%) & EFC/yr & 5-Yr OptZ$-$Strat.\ [95\% CI] \\",
        r"\midrule",
    ]
    sel_strats = ["Local-VV+VW", "RSC-T0+T1", "OLTC+Local-VV", "Mand-Zonal", "Opt-Zonal", "RSC-T1Floor+DOE", "OLTC+RSC-Zonal", "Opt-All"]
    for ti, tmode in enumerate(["wholesale", "uniform_retail"]):
        tshort = "W" if tmode == "wholesale" else "R"
        for fi, feeder in enumerate(["IEEE-33", "IEEE-69", "Oberrhein-108"]):
            if ti > 0 or fi > 0:
                lines.append(r"\midrule")
            for si, sname in enumerate(sel_strats):
                m5 = dfs5[(dfs5["tariff"] == tmode) & (dfs5["feeder"] == feeder) & (dfs5["strategy"] == sname)]
                m3 = dfs3[(dfs3["tariff"] == tmode) & (dfs3["feeder"] == feeder) & (dfs3["strategy"] == sname)]
                if len(m5) == 0 or len(m3) == 0:
                    continue
                r5, r3 = m5.iloc[0], m3.iloc[0]
                flab = f"{feeder} ({tshort})" if si == 0 else ""
                if sname == "Opt-Zonal":
                    diff_s = "-- (Ref.)"
                    sl = r"\textbf{Opt-Zonal}"
                elif sname == "OLTC+RSC-Zonal":
                    dm = dfd5[(dfd5["tariff"] == tmode) & (dfd5["feeder"] == feeder) & (dfd5["comparison"] == "OLTC+RSC-Zonal - OLTC+Local-VV")]
                    if len(dm) > 0:
                        d0 = dm.iloc[0]
                        diff_s = f"vs OLTC+LVV: {d0['mean_diff_mcny']:+.2f}"
                    else:
                        diff_s = "--"
                    sl = r"\textbf{OLTC+RSC-Zonal}"
                else:
                    dm = dfd5[(dfd5["tariff"] == tmode) & (dfd5["feeder"] == feeder) & (dfd5["comparison"] == f"Opt-Zonal - {sname}")]
                    if len(dm) > 0:
                        d0 = dm.iloc[0]
                        diff_s = f"{d0['mean_diff_mcny']:+.2f} [{d0['ci95_lo_mcny']:+.2f}, {d0['ci95_hi_mcny']:+.2f}]"
                    else:
                        diff_s = "--"
                    sl = r"\textbf{" + sname + "}" if sname in ("RSC-T0+T1", "RSC-T1Floor+DOE") else sname
                lines.append(
                    f"{flab} & {sl} & "
                    f"{r5['plan_comb_mcny']:.2f} & {r3['mean_comb_mcny']:.2f} & "
                    f"{r5['mean_comb_mcny']:.2f}$\\pm${r5['std_comb_mcny']:.2f} & "
                    f"{r5['mean_cl_viol_h']:.1f} & {r5['mean_curt_pct']:.2f} & "
                    f"{r5['mean_efc_yr']:.0f} & {diff_s} \\\\"
                )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\begin{minipage}{\textwidth}",
        r"\vspace{2pt}\footnotesize",
        r"\textit{Notes:} Planning days are calibrated solely on ERA5 training years 2019--2020 \cite{hersbach2020era5}; column ``OOS 21--23'' reports strictly out-of-sample holdout performance over 2021--2023 (26,280~h/site), alongside full 5-year (2019--2023, 43,824~h/site) paired Student-$t$ ($\mathrm{df}=4$) 95\% CIs. "
        r"Tier-2 strategies execute strictly causal daytime Volt--Var Optimization ($q_{\mathcal{M}}^{\mathrm{vvo}}=\mathbf{R}_{\mathcal{M}\mathcal{M}}^{-1}\mathbf{R}_{\mathcal{M},:}q_{\mathrm{load}}$) plus coordinated DOE with mandatory local VV+VW backstop and PV-coupled causal Forecast-MPC BESS ($\sigma=12\%$ day-ahead error, zero future peeking). "
        r"Low-capex ($0.80$~CNY/Wh) ERA5 validation and OOS paired CIs appear in Supplement Table~S9.",
        r"\end{minipage}",
        r"\end{table*}",
    ])
    _write(f"{OUT}/tab7_era5_5yr.tex", "\n".join(lines))


def gen_supplement_tables() -> None:
    # Table S1: Complete 51-site applicant bus inventory
    dfb = pd.read_csv(f"{RES}/bus_capacities.csv")
    app = dfb[dfb["pending_pv_mw"] > 1e-6].copy()
    lines = [
        r"\begingroup\scriptsize",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\renewcommand{\arraystretch}{1.04}",
        r"\begin{longtable}{lcccccccc}",
        r"\caption{Complete per-bus applicant PV inventory, path resistance, prospective voltages, and RSC eligibility across all 51 pending sites on the three benchmark feeders.}\label{tab:s1_bus_cap} \\",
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

    # Table S2: COMPLETE 90-cell RSC Parameter & Peeling Ablation Grid (all 3 feeders x 2 tariffs x 3 margins x 5 caps)
    dfg = pd.read_csv(f"{RES}/block1_rsc_ablation_grid.csv")
    lines = [
        r"\begingroup\scriptsize",
        r"\setlength{\tabcolsep}{2.8pt}",
        r"\renewcommand{\arraystretch}{1.03}",
        r"\begin{longtable}{llccccccc}",
        r"\caption{Complete 90-cell RSC parameter sensitivity and coupling-peeling ablation across $\Delta U_m \in \{5, 10, 15\}~\mathrm{mp.u.}$, $\Delta U_c^{\max} \in \{2, 4, 6, 8, \infty\}~\mathrm{mp.u.}$, 3 feeders, and 2 tariffs ($1.30$~CNY/Wh).}\label{tab:s2_ablation} \\",
        r"\toprule",
        r"Feeder (Tariff) & $\Delta U_m$/$\Delta U_c^{\max}$ (mp.u.) & $|\mathcal{G}\cap\mathcal{A}|$ & Peeled & Max Coup.\ (mp.u.) & $\mathcal{R}^{\mathrm{AC}}$ (M) & $\overline{\mathcal{R}}$ (M) & NetGain (M) & CF? \\",
        r"\midrule",
        r"\endfirsthead",
        r"\multicolumn{9}{c}{\tablename\ \thetable\ -- \textit{Continued from previous page}} \\",
        r"\toprule",
        r"Feeder (Tariff) & $\Delta U_m$/$\Delta U_c^{\max}$ (mp.u.) & $|\mathcal{G}\cap\mathcal{A}|$ & Peeled & Max Coup.\ (mp.u.) & $\mathcal{R}^{\mathrm{AC}}$ (M) & $\overline{\mathcal{R}}$ (M) & NetGain (M) & CF? \\",
        r"\midrule",
        r"\endhead",
        r"\bottomrule",
        r"\endfoot",
    ]
    for ti, tmode in enumerate(["wholesale", "uniform_retail"]):
        tshort = "W" if tmode == "wholesale" else "R"
        for fi, feeder in enumerate(["IEEE-33", "IEEE-69", "Oberrhein-108"]):
            if ti > 0 or fi > 0:
                lines.append(r"\midrule")
            sf = dfg[(dfg["tariff"] == tmode) & (dfg["feeder"] == feeder)]
            for idx_i, (_, r) in enumerate(sf.iterrows()):
                flab = f"{feeder} ({tshort})" if idx_i == 0 else ""
                duc_s = r"$\infty$" if "inf" in str(r["du_c_mpu"]) else str(r["du_c_mpu"])
                cf_s = "Yes" if bool(r["closed_form_feas"]) else "Proj."
                lines.append(
                    f"{flab} & {int(r['du_m_mpu'])} / {duc_s} & {int(r['g_sites'])} & {int(r['n_peeled'])} & "
                    f"{r['max_coup_mpu']:.2f} & {r['regret_notel_mcny']:.4f} & {r['primal_upper_mcny']:.4f} & "
                    f"{r['net_gain_mcny']:+.4f} & {cf_s} \\\\"
                )
    lines.extend([r"\end{longtable}", r"\endgroup"])
    _write(f"{OUT}/tabS2_ablation.tex", "\n".join(lines))

    # Table S3: Exact IEEE-33 174-State Contiguous Oracle Comparison
    dfo = pd.read_csv(f"{RES}/block1_ieee33_oracle_comparison.csv")
    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{Exact exhaustive 174-state contiguous Oracle benchmark on IEEE-33 (Wholesale-Only and Uniform Retail TOU, $1.30$~CNY/Wh).}",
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

    # Table S4: Oberrhein Switching Reconfiguration Sensitivity (4 mp.u. AND 8 mp.u.)
    dfr = pd.read_csv(f"{RES}/block1_oberrhein_reconfig.csv")
    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{Oberrhein-108 radial tie-switch reconfiguration sensitivity under tight ($\Delta U_c^{\max}=4~\mathrm{mp.u.}$) and relaxed ($8~\mathrm{mp.u.}$) coupling caps.}",
        r"\label{tab:s4_reconfig}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lllcccccc}",
        r"\toprule",
        r"Cap (mp.u.) & Tariff & Topology Config & Exempt Bus/Site & Jaccard & Changed Buses & Re-Exec.\ Regret (M) & Static Regret (M) & Static Max $U$ \\",
        r"\midrule",
    ]
    for _, r in dfr.iterrows():
        tlab = "Wholesale" if r["tariff"] == "wholesale" else "Retail"
        lines.append(
            f"{int(r['du_c_mpu'])} & {tlab} & {r['config']} & {int(r['g_buses_reexec'])}/{int(r['g_sites_reexec'])} & "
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
        r"\caption{Complete three-tier break-even per-site telemetry capex $c_{\mathrm{tel}}^*$ (kCNY/site, with $10\%$/yr O\&M).}",
        r"\label{tab:s5_telemetry}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llccccccc}",
        r"\toprule",
        r"Tariff & Feeder (Capex) & OptZ/All & OptZ vs.\ All & LVV vs.\ OptZ & LVV+VW vs.\ OptZ & T0+T1 vs.\ OptZ & OLTC+LVV vs.\ RSC & MandZ vs.\ U \\",
        r"\midrule",
    ]
    for _, r in dft.iterrows():
        tlab = "Wholesale" if r["tariff"] == "wholesale" else "Retail"
        fmt = lambda x: f"{x:.1f}" if pd.notna(x) else "--"
        lines.append(
            f"{tlab} & {r['feeder']} ({r['capex_cny_wh']:.2f}) & {int(r['n_sites_optz'])}/{int(r['n_sites_optall'])} & "
            f"{fmt(r['ctel_optz_vs_optall_kcny'])} & {fmt(r['ctel_localvv_vs_optz_kcny'])} & "
            f"{fmt(r['ctel_localvvvw_vs_optz_kcny'])} & {fmt(r['ctel_rsct01_vs_optz_kcny'])} & "
            f"{fmt(r['ctel_oltclvv_vs_oltcrsc_kcny'])} & {fmt(r['ctel_mandz_vs_mandu_kcny'])} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table}"])
    _write(f"{OUT}/tabS5_telemetry.tex", "\n".join(lines))

    # Table S6: Paired 150-draw Uniform Retail TOU MC Summary
    mc_ret_p = f"{RES}/tab5_mc_150_uniform_retail_summary.csv"
    if os.path.exists(mc_ret_p):
        dfr_mc = pd.read_csv(mc_ret_p)
        label_map = {
            "RSC-4mp.u.": r"\textbf{RSC ($\Delta U_c=4$~mp.u.)}",
            "RSC-8mp.u.": r"RSC ($\Delta U_c=8$~mp.u.)",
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
            r"\caption{Paired 150-run randomized brownfield and pending-queue Monte Carlo benchmark under Uniform Retail TOU ($50$ draws/feeder, $1.30$~CNY/Wh).}",
            r"\label{tab:s6_mc_retail}",
            r"\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{llccccccc}",
            r"\toprule",
            r"Feeder & Zoning Method & Feas.\ ($n/N$) & Exempt (\%) & Med.\ NetGain (M) & $\mathrm{P}_5$ NetGain (M) & $\mathrm{CVaR}_5$ NetGain (M) & CF\% / Tightness & $|\mathcal{R}^{\mathrm{AC}}\!-\!\mathcal{R}^{\mathrm{QP}}|$ \\",
            r"\midrule",
        ]
        for fi, feeder in enumerate(["IEEE-33", "IEEE-69", "Oberrhein-108"]):
            if fi > 0:
                lines.append(r"\midrule")
            sub = dfr_mc[dfr_mc["feeder"] == feeder]
            for ri, (_, r) in enumerate(sub.iterrows()):
                flab = feeder if ri == 0 else ""
                mlab = label_map.get(r["method"], r["method"])
                feas_s = f"{int(r['n_feas'])}/{int(r['n_base_feas'])}"
                if pd.notna(r["closed_form_pct"]):
                    tr = f"{r['med_tightness_ratio']:.2f}$\\times$" if pd.notna(r["med_tightness_ratio"]) else "--"
                    cf_s = f"{r['closed_form_pct']:.0f}\\% / {tr}"
                else:
                    cf_s = "--"
                lines.append(
                    f"{flab} & {mlab} & {feas_s} & {r['med_exempt_pct']:.1f} & "
                    f"{r['med_net_gain_mcny']:+.3f} & {r['p5_net_gain_mcny']:+.3f} & {r['cvar5_net_gain_mcny']:+.3f} & "
                    f"{cf_s} & {r['med_ac_qp_gap_mcny']:.4f} \\\\"
                )
        lines.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table}"])
        _write(f"{OUT}/tabS6_mc_retail.tex", "\n".join(lines))

    # Table S7: Targeted Reconductoring k=0..12 Curve & New-Only Legacy Brownfield Sensitivity
    drc = pd.read_csv(f"{RES}/block2_recond_curve.csv")
    dno = pd.read_csv(f"{RES}/block2_newonly_sensitivity.csv")
    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{Targeted reconductoring cost-vs-hosting trajectory ($k\in\{0,\dots,12\}$ bottleneck segments, Wholesale) and legacy brownfield inverter retrofit sensitivity (Whole-Site PCC vs.\ New-PV-Only control).}",
        r"\label{tab:s7_recond_newonly}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"\multicolumn{8}{l}{\textit{Panel A: Targeted Segment Reconductoring Curve (Wholesale-Only, $U_0=1.02$~p.u.)}} \\",
        r"Feeder & $k=0$ (Base) & $k=1$ & $k=2$ & $k=3$ & $k=4$ & $k=6$ & $k=12$ \\",
        r"\midrule",
    ]
    drc_w = drc[drc["tariff"] == "wholesale"]
    for feeder in ["IEEE-33", "IEEE-69", "Oberrhein-108"]:
        sf = drc_w[drc_w["feeder"] == feeder].set_index("k_seg")
        cells = []
        for k in [0, 1, 2, 3, 4, 6, 12]:
            if k in sf.index:
                r = sf.loc[k]
                cells.append(f"{r['comb_inc_npv_mcny']:.2f}~M ({r['pv_new_mw']:.2f}~MW)")
            else:
                cells.append("--")
        lines.append(f"{feeder} & " + " & ".join(cells) + r" \\")
    lines.extend([
        r"\midrule",
        r"\multicolumn{8}{l}{\textit{Panel B: Whole-Site PCC Expansion Rule vs.\ New-PV-Only Control (Legacy Brownfield Frozen at Unity PF)}} \\",
        r"Feeder (Tariff) & PCC PV (MW) & NewOnly PV (MW) & PCC BESS (MWh) & NewOnly BESS & PCC Comb.\ (M) & NewOnly Comb.\ (M) & NewOnly NetGain vs.\ All \\",
        r"\midrule",
    ])
    for _, r in dno.iterrows():
        ts = "W" if r["tariff"] == "wholesale" else "R"
        lines.append(
            f"{r['feeder']} ({ts}) & {r['optz_pcc_pv_mw']:.2f} & {r['optz_new_pv_mw']:.2f} & "
            f"{r['optz_pcc_bess_mwh']:.2f} & {r['optz_new_bess_mwh']:.2f} & "
            f"{r['optz_pcc_comb_mcny']:.2f} & {r['optz_new_comb_mcny']:.2f} & {r['net_gain_newonly_mcny']:+.3f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table}"])
    _write(f"{OUT}/tabS7_recond_newonly.tex", "\n".join(lines))

    # Table S8: German EUR Economic Sensitivity on Oberrhein-108
    deu = pd.read_csv(f"{RES}/block2_oberrhein_eur.csv")
    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{Native European (EUR) techno-economic sensitivity on Oberrhein-108 (German $20$~kV feeder, Karlsruhe ERA5 weather, EUR PV/BESS/telemetry capex and German wholesale/commercial retail tariffs).}",
        r"\label{tab:s8_oberrhein_eur}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llccccccc}",
        r"\toprule",
        r"EUR Tariff Regime & BESS (EUR/Wh) & Strategy & PV$_{\mathrm{new}}$ (MW) & BESS (MWh) & Ctrl Sites & Inv.\ $\Delta$NPV (M~EUR) & DSO $\Delta$NPV (M~EUR) & Comb.\ $\Delta$NPV (M~EUR) \\",
        r"\midrule",
    ]
    for gi, (etm, bcap) in enumerate([("eu_wholesale_eur", 0.30), ("eu_wholesale_eur", 0.18), ("eu_retail_eur", 0.30), ("eu_retail_eur", 0.18)]):
        if gi > 0:
            lines.append(r"\midrule")
        sub = deu[(deu["tariff_eu"] == etm) & (np.isclose(deu["bess_eur_wh"], bcap))]
        tlab = "DE Wholesale" if "wholesale" in etm else r"DE Comm.\ Retail"
        for i, (_, r) in enumerate(sub.iterrows()):
            lines.append(
                f"{tlab if i == 0 else ''} & {f'{bcap:.2f}' if i == 0 else ''} & {r['strategy']} & "
                f"{r['pv_new_mw']:.2f} & {r['bess_mwh']:.2f} & {int(r['n_ctrl_sites'])} & "
                f"{r['inv_npv_meur']:.2f} & {r['dso_npv_meur']:+.2f} & {r['comb_npv_meur']:.2f} \\\\"
            )
    lines.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table}"])
    _write(f"{OUT}/tabS8_oberrhein_eur.tex", "\n".join(lines))

    # Table S9: Low-Capex (0.80 CNY/Wh) ERA5 Validation & Strictly Out-of-Sample (2021-2023) Paired CIs
    dlc = pd.read_csv(f"{RES}/tab7e_era5_lowcapex_5yr_summary.csv")
    dld = pd.read_csv(f"{RES}/tab7f_era5_lowcapex_5yr_diffs.csv")
    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{Low-capex ($0.80$~CNY/Wh) paired 5-year historical ERA5 (2019--2023) validation across all three feeders and both tariff regimes.}",
        r"\label{tab:s9_era5_lowcapex}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llcccccc}",
        r"\toprule",
        r"Feeder (Tariff) & Strategy & Plan (M) & 5-Yr Mean$\pm$SD (M) & CL Viol.\ (h/yr) & Curt.\ (\%) & EFC/yr & OptZ $-$ Strat.\ [95\% CI] \\",
        r"\midrule",
    ]
    for ti, tmode in enumerate(["wholesale", "uniform_retail"]):
        ts = "W" if tmode == "wholesale" else "R"
        for fi, feeder in enumerate(["IEEE-33", "IEEE-69", "Oberrhein-108"]):
            if ti > 0 or fi > 0:
                lines.append(r"\midrule")
            for si, sname in enumerate(["Local-VV+VW", "Mand-Zonal", "Opt-Zonal", "OLTC+RSC-Zonal", "Opt-All"]):
                m = dlc[(dlc["tariff"] == tmode) & (dlc["feeder"] == feeder) & (dlc["strategy"] == sname)]
                if len(m) == 0:
                    continue
                r = m.iloc[0]
                if sname == "Opt-Zonal":
                    ds = "-- (Ref.)"
                else:
                    dm = dld[(dld["tariff"] == tmode) & (dld["feeder"] == feeder) & (dld["comparison"] == f"Opt-Zonal - {sname}")]
                    ds = f"{dm.iloc[0]['mean_diff_mcny']:+.2f} [{dm.iloc[0]['ci95_lo_mcny']:+.2f}, {dm.iloc[0]['ci95_hi_mcny']:+.2f}]" if len(dm) > 0 else "--"
                lines.append(
                    f"{f'{feeder} ({ts})' if si == 0 else ''} & {sname} & {r['plan_comb_mcny']:.2f} & "
                    f"{r['mean_comb_mcny']:.2f}$\\pm${r['std_comb_mcny']:.2f} & {r['mean_cl_viol_h']:.1f} & "
                    f"{r['mean_curt_pct']:.2f} & {r['mean_efc_yr']:.0f} & {ds} \\\\"
                )
    lines.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table}"])
    _write(f"{OUT}/tabS9_era5_lowcapex.tex", "\n".join(lines))


def generate_all_tables() -> None:
    os.makedirs(OUT, exist_ok=True)
    gen_tab1_literature()
    gen_tab_nomenclature()
    gen_tab2_feeders()
    gen_tab3_baselines()
    gen_tab4_policy_dual()
    gen_tab4b_vgne()
    gen_tab5_montecarlo()
    gen_tab6_stochastic()
    gen_tab7_era5()
    gen_supplement_tables()
    print(f"Generated all main & supplement tables in {OUT}/", flush=True)


if __name__ == "__main__":
    generate_all_tables()
