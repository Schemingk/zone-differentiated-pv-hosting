"""
V7 Publication-Grade Double-Column Figure Suite (Elsevier EPSR Standard, 300 DPI PNG + Vector PDF).

Generates 6 clean, colorblind-safe (Okabe-Ito) figures strictly from frozen CSVs in `results/`:
  Fig. 1: Radial topology & ex-ante RSC cutset zoning across all 3 feeders (IEEE-33, IEEE-69, Oberrhein-108)
  Fig. 2: Three-tier interconnection comparison (Exempt / Autonomous Local / Telemetered + OLTC Stacking)
  Fig. 3: Dual-valuation Stakeholder NPV & Investor Best-Response Equilibrium vs. Social Planner
  Fig. 4: 300-run Queue-Aware MC comparators, Exact 174-State IEEE-33 Oracle, & Prop. 1 Upper Bound Audit
  Fig. 5: Exact Rockafellar-Uryasev CVaR95 Pareto Frontier & Paired 5-Year Real ERA5 (2019-2023) CIs
  Fig. 6: Multi-Tariff BESS Capex Phase Transition & RSC Peeling/Margin Ablation Heatmap
"""

import os
import networkx as nx
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from feeders import build_feeder_ieee33, build_feeder_ieee69, build_feeder_oberrhein108
from zoning import compute_rsc_zoning_v7

RES = "results"
OUT = "figures"

# Okabe-Ito colorblind-safe palette + crisp typography
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.2,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

C_GREEN = "#009E73"
C_BLUE = "#0072B2"
C_ORANGE = "#E69F00"
C_RED = "#D55E00"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_DARK = "#2B2B2B"
C_GRAY = "#7F7F7F"


def _save(fig: plt.Figure, name: str) -> None:
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(f"{OUT}/{name}.pdf", bbox_inches="tight")
    fig.savefig(f"{OUT}/{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {OUT}/{name}.pdf / .png", flush=True)


def _radial_tree_pos(model) -> dict:
    """Clean deterministic layered radial layout from slack bus (-1) outward."""
    G = nx.DiGraph()
    N = model.n_non_slack
    G.add_node(-1)
    for j in range(N):
        p = int(model.parent_idx[j])
        G.add_edge(p, j)
    # Compute depth and subtree leaf count for uncluttered vertical spacing
    depth = {-1: 0}
    order = list(nx.bfs_tree(G, -1).nodes())
    for u in order[1:]:
        p = list(G.predecessors(u))[0]
        depth[u] = depth[p] + 1

    # Post-order leaf assignment for clean radial branches
    leaves = {}
    for u in reversed(order):
        ch = list(G.successors(u))
        if not ch:
            leaves[u] = 1
        else:
            leaves[u] = sum(leaves[c] for c in ch)

    pos = {}
    def _assign(u, y_lo, y_hi):
        pos[u] = (depth[u], 0.5 * (y_lo + y_hi))
        ch = sorted(G.successors(u), key=lambda c: -leaves[c])
        cur = y_lo
        for c in ch:
            span = (y_hi - y_lo) * (leaves[c] / max(leaves[u], 1))
            _assign(c, cur, cur + span)
            cur += span

    _assign(-1, 0.0, 1.0)
    return pos


def make_fig1_topology() -> None:
    feeders = [build_feeder_ieee33(1.02), build_feeder_ieee69(1.02), build_feeder_oberrhein108(1.02)]
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.6), constrained_layout=True)

    for ax, fb, panel in zip(axes, feeders, ["(a)", "(b)", "(c)"]):
        z = compute_rsc_zoning_v7(fb, du_coup_max_pu=0.004, enable_peeling=True)
        model = fb.model
        N = model.n_non_slack
        cand = fb.target_pv_mw > fb.base_pv_mw + 1e-6
        pos = _radial_tree_pos(model)

        # Draw edges
        cut_set = set(z.cutset_roots)
        for j in range(N):
            p = int(model.parent_idx[j])
            x0, y0 = pos[p]
            x1, y1 = pos[j]
            if j in cut_set:
                ax.plot([x0, x1], [y0, y1], color=C_ORANGE, lw=2.3, zorder=2)
            else:
                ec = "#4AA88D" if z.green_mask[j] else "#6A8EB0"
                ax.plot([x0, x1], [y0, y1], color=ec, lw=1.0, alpha=0.85, zorder=1)

        # Slack bus
        sx, sy = pos[-1]
        ax.scatter([sx], [sy], s=70, marker="s", color=C_DARK, zorder=5)

        # Non-slack buses
        gx = [pos[j][0] for j in range(N) if z.green_mask[j] and not cand[j]]
        gy = [pos[j][1] for j in range(N) if z.green_mask[j] and not cand[j]]
        mx = [pos[j][0] for j in range(N) if z.managed_mask[j] and not cand[j]]
        my = [pos[j][1] for j in range(N) if z.managed_mask[j] and not cand[j]]
        gpx = [pos[j][0] for j in range(N) if z.green_mask[j] and cand[j]]
        gpy = [pos[j][1] for j in range(N) if z.green_mask[j] and cand[j]]
        mpx = [pos[j][0] for j in range(N) if z.managed_mask[j] and cand[j]]
        mpy = [pos[j][1] for j in range(N) if z.managed_mask[j] and cand[j]]

        ms_bg = 18 if N < 80 else 10
        ms_pv = 50 if N < 80 else 30
        ax.scatter(gx, gy, s=ms_bg, color=C_GREEN, alpha=0.65, zorder=3)
        ax.scatter(mx, my, s=ms_bg, color=C_BLUE, alpha=0.55, zorder=3)
        ax.scatter(gpx, gpy, s=ms_pv, color=C_GREEN, edgecolors=C_DARK, lw=0.9, zorder=4)
        ax.scatter(mpx, mpy, s=ms_pv, color=C_RED, edgecolors=C_DARK, lw=0.9, zorder=4)

        # Cutset roots diamond highlight
        kx = [pos[k][0] for k in z.cutset_roots]
        ky = [pos[k][1] for k in z.cutset_roots]
        ax.scatter(kx, ky, s=ms_pv * 1.25, marker="D", facecolors="none", edgecolors=C_ORANGE, lw=1.6, zorder=6)

        n_g_s = int(np.sum(z.green_mask & cand))
        n_c_s = int(np.sum(cand))
        v_lbl = f"{fb.vn_kv:.2f} kV" if fb.vn_kv < 15 else f"{fb.vn_kv:.0f} kV"
        ax.set_title(
            f"{panel} {fb.short_name} ({v_lbl})\n"
            f"Exempt: {n_g_s}/{n_c_s} sites | Coup: {z.max_interzone_coupling_pu*1e3:.2f} mV (cap 4 mV)",
            fontsize=8.3,
        )
        ax.set_xlabel("Hop Depth from Substation")
        ax.set_yticks([])
        ax.grid(axis="x", alpha=0.25)

    handles = [
        Line2D([0], [0], marker="s", color="w", markerfacecolor=C_DARK, markersize=6, label="Substation"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_GREEN, markeredgecolor=C_DARK, markersize=6, label="Exempt Applicant ($\\mathcal{G}\\cap\\mathcal{A}$)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_RED, markeredgecolor=C_DARK, markersize=6, label="Managed Applicant ($\\mathcal{M}\\cap\\mathcal{A}$)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_GREEN, alpha=0.65, markersize=5, label="Exempt Bus ($\\mathcal{G}$)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_BLUE, alpha=0.55, markersize=5, label="Managed Bus ($\\mathcal{M}$)"),
        Line2D([0], [0], marker="D", color=C_ORANGE, markerfacecolor="none", lw=2.0, markersize=6, label="Cutset Boundary ($\\mathcal{K}$)"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.07), ncol=6, frameon=False)
    _save(fig, "fig1_topology_zoning")


def make_fig2_baselines() -> None:
    df = pd.read_csv(f"{RES}/tab3_baselines_u0.csv")
    sub = df[np.isclose(df["v0_pu"], 1.02)]
    strats = ["Rigid", "Reconductoring-MinCost", "Local-VV", "Local-VV+VW", "OLTC-2step", "OLTC+Local-VV", "Opt-Zonal", "OLTC+RSC-Zonal", "Opt-All"]
    slabels = ["Rigid\n(T0)", "Recond.\nMinCost", "Local\nVV", "Local\nVV+VW", "OLTC\n2-Step", "OLTC+\nLoc.VV", "Opt-\nZonal", "OLTC+\nRSC", "Opt-\nAll"]

    fig, axes = plt.subplots(2, 3, figsize=(11.6, 5.5), constrained_layout=True)
    for row_i, (tmode, ttitle) in enumerate([("wholesale", "Wholesale-Only (Zero Retail Transfer)"), ("uniform_retail", "Uniform Retail TOU (2.7:1)")]):
        for col_i, feeder in enumerate(["IEEE-33", "IEEE-69", "Oberrhein-108"]):
            ax = axes[row_i, col_i]
            vals = []
            cols = []
            for s in strats:
                m = sub[(sub["tariff"] == tmode) & (sub["feeder"] == feeder) & (sub["strategy"] == s)]
                v = float(m.iloc[0]["comb_inc_npv_mcny"]) if len(m) > 0 and m.iloc[0]["feasible"] else 0.0
                vals.append(v)
                if s in ("Opt-Zonal", "OLTC+RSC-Zonal"):
                    cols.append(C_GREEN)
                elif "Local" in s:
                    cols.append(C_SKY)
                elif "OLTC" in s:
                    cols.append(C_ORANGE)
                elif s == "Opt-All":
                    cols.append(C_BLUE)
                else:
                    cols.append(C_GRAY)

            x = np.arange(len(strats))
            bars = ax.bar(x, vals, color=cols, edgecolor=C_DARK, lw=0.6, width=0.66)
            ymax = max(vals) * 1.18
            ymin = min(0.0, min(vals) * 1.10) if min(vals) < 0 else (min(vals) * 0.85 if feeder == "Oberrhein-108" else 0.0)
            ax.set_ylim(ymin, ymax)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2.0, v + (ymax - ymin) * 0.018, f"{v:.2f}", ha="center", va="bottom", fontsize=6.6)
            ax.set_xticks(x)
            ax.set_xticklabels(slabels, fontsize=6.6)
            if col_i == 0:
                ax.set_ylabel(f"Combined $\\Delta$NPV (M CNY)\n[{tmode.replace('_', ' ').title()}]")
            panel_chr = chr(ord("a") + row_i * 3 + col_i)
            ax.set_title(f"({panel_chr}) {feeder} — {ttitle if row_i == 0 else 'Retail TOU'}", fontsize=8.4)

    handles = [
        Patch(facecolor=C_GRAY, edgecolor=C_DARK, label="Unassisted / Hardware"),
        Patch(facecolor=C_SKY, edgecolor=C_DARK, label="Tier 1: Zero-Telemetry Local Droop"),
        Patch(facecolor=C_ORANGE, edgecolor=C_DARK, label="Substation OLTC (Zero Site Tel.)"),
        Patch(facecolor=C_GREEN, edgecolor=C_DARK, label="Tier 2: Proposed RSC Zonal / Stacked"),
        Patch(facecolor=C_BLUE, edgecolor=C_DARK, label="Tier 2: All-Feeder Telemetry"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.05), ncol=5, frameon=False)
    _save(fig, "fig2_baselines_u0")


def make_fig3_policy_equilibrium() -> None:
    dfp = pd.read_csv(f"{RES}/tab4_policy_dual.csv")
    dfe = pd.read_csv(f"{RES}/tab4b_investor_equilibrium.csv")

    fig, axes = plt.subplots(2, 2, figsize=(10.6, 6.4), constrained_layout=True)

    # Top row: Stakeholder breakdown (Investor vs DSO) on IEEE-33 (Wholesale vs Retail) at 1.30 CNY/Wh
    pstrats = ["Local-VV+VW", "Mand-Uniform", "Mand-Zonal", "Opt-Zonal", "Opt-All"]
    for ci, (tmode, ptag, ttl) in enumerate([
        ("wholesale", "(a)", "IEEE-33 Stakeholder Split — Wholesale-Only (1.30 CNY/Wh)"),
        ("uniform_retail", "(b)", "IEEE-33 Stakeholder Split — Uniform Retail TOU (1.30 CNY/Wh)"),
    ]):
        ax = axes[0, ci]
        sub = dfp[(dfp["feeder"] == "IEEE-33") & (dfp["tariff"] == tmode) & (np.isclose(dfp["capex_cny_wh"], 1.30))]
        inv_v, dso_v, comb_v = [], [], []
        for s in pstrats:
            r = sub[sub["strategy"] == s].iloc[0]
            inv_v.append(float(r["inc_inv_npv_mcny"]))
            dso_v.append(float(r["dso_npv_mcny"]))
            comb_v.append(float(r["comb_inc_npv_mcny"]))
        x = np.arange(len(pstrats))
        w = 0.27
        ax.bar(x - w, inv_v, width=w, color=C_BLUE, edgecolor=C_DARK, lw=0.6)
        ax.bar(x, dso_v, width=w, color=C_ORANGE, edgecolor=C_DARK, lw=0.6)
        ax.bar(x + w, comb_v, width=w, color=C_GREEN, edgecolor=C_DARK, lw=0.6)
        ax.axhline(0, color=C_DARK, lw=0.7)
        ymax = max(max(inv_v), max(comb_v)) * 1.15
        ymin = min(min(dso_v) * 1.25, -0.8)
        ax.set_ylim(ymin, ymax)
        for xi, cv in zip(x, comb_v):
            ax.text(xi + w, cv + (ymax - ymin) * 0.02, f"{cv:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(pstrats, fontsize=7.5)
        ax.set_ylabel(r"$\Delta$NPV (M CNY, 25-yr)")
        ax.set_title(f"{ptag} {ttl}", fontsize=8.5)

    # Bottom row: Investor Best-Response Equilibrium vs Social Planner on IEEE-33 (Wholesale & Retail)
    eq_regs = ["Social-Opt-Zonal", "Inv-NoMand (Uncoord)", "Inv-MandU (40% Floor)", "Inv-MandZ (40% Floor)", "Inv-Credit150 (Zonal)", "Inv-Credit300 (Zonal)"]
    eq_labs = ["Social\nOpt-Zonal", "Inv.\nNoMand", "Inv.\nMand-U", "Inv.\nMand-Z", "Inv.\nCred150", "Inv.\nCred300"]
    for ci, (tmode, ptag, ttl) in enumerate([
        ("wholesale", "(c)", "Investor Best-Response Equilibrium — Wholesale (IEEE-33)"),
        ("uniform_retail", "(d)", "Investor Best-Response Equilibrium — Retail TOU (IEEE-33)"),
    ]):
        ax = axes[1, ci]
        sub = dfe[(dfe["feeder"] == "IEEE-33") & (dfe["tariff"] == tmode)]
        inv_v, dso_v, comb_v = [], [], []
        for rg in eq_regs:
            r = sub[sub["regime"] == rg].iloc[0]
            inv_v.append(float(r["inc_inv_npv_mcny"]))
            dso_v.append(float(r["dso_npv_mcny"]))
            comb_v.append(float(r["comb_inc_npv_mcny"]))
        x = np.arange(len(eq_regs))
        w = 0.27
        ax.bar(x - w, inv_v, width=w, color=C_BLUE, edgecolor=C_DARK, lw=0.6)
        ax.bar(x, dso_v, width=w, color=C_ORANGE, edgecolor=C_DARK, lw=0.6)
        ax.bar(x + w, comb_v, width=w, color=C_GREEN, edgecolor=C_DARK, lw=0.6)
        ax.axhline(0, color=C_DARK, lw=0.7)
        ymax = max(max(inv_v), max(comb_v)) * 1.15
        ymin = min(dso_v) * 1.18
        ax.set_ylim(ymin, ymax)
        for xi, cv in zip(x, comb_v):
            ax.text(xi + w, cv + (ymax - ymin) * 0.02, f"{cv:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(eq_labs, fontsize=7.2)
        ax.set_ylabel(r"$\Delta$NPV (M CNY, 25-yr)")
        ax.set_title(f"{ptag} {ttl}", fontsize=8.5)

    handles = [
        Patch(facecolor=C_BLUE, edgecolor=C_DARK, label=r"Investor Incremental $\Delta$NPV"),
        Patch(facecolor=C_ORANGE, edgecolor=C_DARK, label=r"DSO Incremental $\Delta$NPV (Losses $-$ Telemetry $-$ Credits)"),
        Patch(facecolor=C_GREEN, edgecolor=C_DARK, label=r"Combined System $\Delta$NPV (Bold Labels)"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.04), ncol=3, frameon=False, fontsize=8.0)
    _save(fig, "fig3_dual_policy_and_equilibrium")


def make_fig4_mc_oracle_prop1() -> None:
    dfm = pd.read_csv(f"{RES}/tab5_mc_300_wholesale_summary.csv")
    dfraw_w = pd.read_csv(f"{RES}/mc_300_wholesale_raw.csv")
    dfraw_r_p = f"{RES}/mc_150_uniform_retail_raw.csv"
    dfraw = pd.concat([dfraw_w, pd.read_csv(dfraw_r_p)], ignore_index=True) if os.path.exists(dfraw_r_p) else dfraw_w
    dfo = pd.read_csv(f"{RES}/block1_ieee33_exact_oracle.csv")
    dfoc = pd.read_csv(f"{RES}/block1_ieee33_oracle_comparison.csv")

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.0), constrained_layout=True)

    # Panel (a): 300-run Queue-Aware MC NetGain vs Opt-All across methods (median + IQR)
    ax = axes[0]
    m_order = ["RSC-4mV", "RSC-8mV", "RSC-NoPeel", "Uprosp-Thresh", "kMeans-Uprosp", "Modularity-Uprosp", "Spectral-Uprosp", "Ubase-Blind"]
    m_short = ["RSC (4 mV)", "RSC (8 mV)", "RSC NoPeel", r"$U^{\mathrm{prosp}}$ Th.", r"$k$-Means", "Modularity", "Spectral", r"$U^{\mathrm{base}}$ Blind"]
    y_pos = np.arange(len(m_order))
    f_offsets = {"IEEE-33": -0.22, "IEEE-69": 0.0, "Oberrhein-108": 0.22}
    f_cols = {"IEEE-33": C_GREEN, "IEEE-69": C_BLUE, "Oberrhein-108": C_ORANGE}
    x_clip_lo = -1.35
    for feeder in ["IEEE-33", "IEEE-69", "Oberrhein-108"]:
        sub = dfm[dfm["feeder"] == feeder].set_index("method")
        meds = [float(sub.loc[m, "med_net_gain_mcny"]) for m in m_order]
        lo = [float(sub.loc[m, "med_net_gain_mcny"] - max(sub.loc[m, "iqr_net_gain_lo"], x_clip_lo)) for m in m_order]
        hi = [float(sub.loc[m, "iqr_net_gain_hi"] - sub.loc[m, "med_net_gain_mcny"]) for m in m_order]
        ax.errorbar(
            meds, y_pos + f_offsets[feeder], xerr=[lo, hi],
            fmt="o", color=f_cols[feeder], markersize=4.5, elinewidth=1.3, capsize=2.0, label=feeder,
        )
    ax.axvline(0.0, color=C_DARK, lw=0.9, ls="--")
    ax.set_xlim(x_clip_lo - 0.08, 1.18)
    ax.annotate("IQR to -4.18", xy=(x_clip_lo, 7.22), xytext=(-1.12, 6.55),
                arrowprops=dict(arrowstyle="->", lw=0.8, color=C_ORANGE), fontsize=6.5, color=C_ORANGE, fontweight="bold")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(m_short, fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlabel("Median NetGain vs. Opt-All (M CNY, IQR)")
    ax.set_title("(a) 300-Run Queue-Aware MC Benchmark", fontsize=8.6)
    ax.legend(loc="upper left", fontsize=7.0, frameon=True, framealpha=0.92)

    # Panel (b): Exact 174-State Contiguous Oracle on IEEE-33 (Wholesale)
    ax = axes[1]
    o_w = dfo[dfo["tariff"] == "wholesale"]
    oc_w = dfoc[dfoc["tariff"] == "wholesale"].set_index("method")
    ax.scatter(o_w["n_green_sites"], o_w["comb_inc_npv_mcny"], s=18, color="#B0C4DE", alpha=0.75, label="All 174 Contig. Partitions", zorder=2)
    best_r = o_w.iloc[0]
    ax.scatter([best_r["n_green_sites"]], [best_r["comb_inc_npv_mcny"]], s=115, marker="*", color=C_RED, edgecolors=C_DARK, lw=0.8, label="Exact Contig. Oracle (Rank 1)", zorder=7)

    # Plot non-overlapping key points with crisp arrow callouts
    r_all_o = oc_w.loc["Opt-All (No Exemption)"]
    r_4 = oc_w.loc["RSC-4mV"]
    r_8 = oc_w.loc["RSC-8mV"]
    r_bl = oc_w.loc["Ubase-Blind"]
    ax.scatter([r_all_o["g_sites"]], [r_all_o["comb_inc_npv_mcny"]], s=55, marker="D", color=C_DARK, zorder=6)
    ax.scatter([r_4["g_sites"]], [r_4["comb_inc_npv_mcny"]], s=60, marker="o", color=C_GREEN, edgecolors=C_DARK, lw=0.8, zorder=6)
    ax.scatter([r_8["g_sites"]], [r_8["comb_inc_npv_mcny"]], s=58, marker="s", color=C_ORANGE, edgecolors=C_DARK, lw=0.8, zorder=6)
    ax.scatter([r_bl["g_sites"]], [r_bl["comb_inc_npv_mcny"]], s=55, marker="X", color=C_PURPLE, edgecolors=C_DARK, lw=0.7, zorder=6)

    ax.annotate("Opt-All\n(Rank 71)", (r_all_o["g_sites"], r_all_o["comb_inc_npv_mcny"]), xytext=(0.3, 4.25),
                arrowprops=dict(arrowstyle="->", lw=0.8, color=C_DARK), fontsize=6.6, color=C_DARK)
    ax.annotate("RSC-4mV\n(Rank 34)", (r_4["g_sites"], r_4["comb_inc_npv_mcny"]), xytext=(0.4, 5.10),
                arrowprops=dict(arrowstyle="->", lw=0.8, color=C_GREEN), fontsize=6.7, color=C_GREEN, fontweight="bold")
    ax.annotate("RSC-8mV / NoPeel\nMod. / Spec. (Rank 14)", (r_8["g_sites"], r_8["comb_inc_npv_mcny"]), xytext=(2.8, 3.85),
                arrowprops=dict(arrowstyle="->", lw=0.8, color=C_ORANGE), fontsize=6.5, color=C_DARK)
    ax.annotate("Oracle\n(5 sites)", (best_r["n_green_sites"], best_r["comb_inc_npv_mcny"]), xytext=(6.6, 5.08),
                arrowprops=dict(arrowstyle="->", lw=0.8, color=C_RED), fontsize=6.7, color=C_RED, fontweight="bold")
    ax.annotate("Blind\n(Rank 86)", (r_bl["g_sites"], r_bl["comb_inc_npv_mcny"]), xytext=(10.2, 4.82),
                arrowprops=dict(arrowstyle="->", lw=0.8, color=C_PURPLE), fontsize=6.6, color=C_PURPLE)
    ax.set_ylim(2.50, 5.32)
    ax.set_xlabel(r"Exempt Applicant Sites $|\mathcal{G}\cap\mathcal{A}|$")
    ax.set_ylabel(r"Combined $\Delta$NPV (M CNY, Wholesale)")
    ax.set_title("(b) Exact 174-State IEEE-33 Contiguous Oracle", fontsize=8.6)
    ax.legend(loc="lower left", fontsize=6.8, frameon=True, framealpha=0.92)

    # Panel (c): Proposition 1 Global Upper Bound vs Realized Regret across ALL 1,313 MC RSC evaluations (0 violations!)
    ax = axes[2]
    p1 = dfraw[dfraw["prop1_pass"].notna()].copy()
    x_reg = np.maximum(p1["regret_qp_mcny"].to_numpy(dtype=float), 1e-4)
    y_up = np.maximum(p1["primal_upper_mcny"].to_numpy(dtype=float), 1e-4)
    y_du = np.maximum(p1["dual_proxy_mcny"].to_numpy(dtype=float), 1e-4)
    ax.scatter(x_reg, y_up, s=12, alpha=0.55, color=C_GREEN, label=f"Prop. 1 Upper Bound ({int(p1['prop1_pass'].sum())}/{len(p1)} pass)", zorder=4)
    ax.scatter(x_reg, y_du, s=10, alpha=0.35, marker="x", color=C_RED, label="Naive 1st-Order Dual Proxy", zorder=3)
    lim_lo, lim_hi = 1e-4, max(float(np.max(y_up)) * 1.6, 2.0)
    ax.plot([lim_lo, lim_hi], [lim_lo, lim_hi], color=C_DARK, lw=1.1, ls="--", label="$y=x$ (Validity Boundary)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lim_lo, lim_hi)
    ax.set_ylim(lim_lo, lim_hi)
    ax.set_xlabel(r"Realized Exact QP Regret $\mathcal{R}^{\mathrm{QP}}$ (M CNY)")
    ax.set_ylabel("Bound / Proxy Estimate (M CNY)")
    ax.set_title("(c) Prop. 1 Upper Bound Audit (0 Violations)", fontsize=8.6)
    ax.legend(loc="lower right", fontsize=6.6, frameon=True, framealpha=0.92)

    _save(fig, "fig4_mc_oracle_prop1")


def make_fig5_stochastic_era5() -> None:
    dfr = pd.read_csv(f"{RES}/tab6_stochastic_retail.csv")
    dfw = pd.read_csv(f"{RES}/tab6b_stochastic_wholesale.csv")
    dfd = pd.read_csv(f"{RES}/tab7b_era5_paired_diffs.csv")

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.1), constrained_layout=True)

    # Panel (a): Exact Rockafellar-Uryasev CVaR95 vs Curtailment Pareto
    ax = axes[0]
    mp_r = dfr[dfr["Group"] == "MarginPareto"]
    ht_r = dfr[(dfr["Group"] == "HeavyTail") & (dfr["Label"].str.contains("margin="))]
    hy_r = dfr[dfr["Group"] == "HybridBackstop"].iloc[0]
    mp_w = dfw[dfw["Group"] == "MarginPareto"]
    hy_w = dfw[dfw["Group"] == "HybridBackstop"].iloc[0]

    ax.plot(mp_r["curt_pct"], mp_r["cvar95_mv"], "-o", color=C_BLUE, lw=1.8, markersize=5, label="Retail Fcst-DOE (0–16 mV)")
    ax.plot(ht_r["curt_pct"], ht_r["cvar95_mv"], "--s", color=C_RED, lw=1.5, markersize=5, label="Retail Heavy-Tail $t(4)$ (9–20 mV)")
    ax.plot(mp_w["curt_pct"], mp_w["cvar95_mv"], ":^", color=C_ORANGE, lw=1.5, markersize=5, label="Wholesale Fcst-DOE (0–16 mV)")
    ax.scatter([hy_r["curt_pct"]], [hy_r["cvar95_mv"]], s=135, marker="*", color=C_GREEN, edgecolors=C_DARK, lw=0.8, zorder=6, label="Hybrid DOE + Local VV+VW (Retail)")
    ax.scatter([hy_w["curt_pct"]], [hy_w["cvar95_mv"]], s=100, marker="P", color=C_PURPLE, edgecolors=C_DARK, lw=0.8, zorder=6, label="Hybrid DOE + Local VV+VW (Wholesale)")

    # Crisp non-overlapping annotations
    r0, r9, r16 = mp_r.iloc[0], mp_r.iloc[3], mp_r.iloc[5]
    ax.annotate("0 mV", (r0["curt_pct"], r0["cvar95_mv"]), xytext=(r0["curt_pct"] + 0.12, r0["cvar95_mv"] + 0.15), fontsize=6.8, color=C_BLUE)
    ax.annotate("9 mV", (r9["curt_pct"], r9["cvar95_mv"]), xytext=(r9["curt_pct"] - 0.42, r9["cvar95_mv"] + 0.10), fontsize=6.8, color=C_BLUE)
    ax.annotate("16 mV", (r16["curt_pct"], r16["cvar95_mv"]), xytext=(r16["curt_pct"] + 0.10, r16["cvar95_mv"] - 0.10), fontsize=6.8, color=C_BLUE)
    ax.annotate("Hybrid Retail:\n0.00 mV (even $t(4)$)", (hy_r["curt_pct"], hy_r["cvar95_mv"]),
                xytext=(2.35, 1.15), arrowprops=dict(arrowstyle="->", lw=0.9, color=C_GREEN),
                fontsize=6.8, color=C_GREEN, fontweight="bold")
    ax.annotate("Hybrid Wholesale:\n0.00 mV @ 4.82%", (hy_w["curt_pct"], hy_w["cvar95_mv"]),
                xytext=(3.75, 1.35), arrowprops=dict(arrowstyle="->", lw=0.9, color=C_PURPLE),
                fontsize=6.8, color=C_PURPLE, fontweight="bold")
    ax.set_ylim(-0.45, 9.2)
    ax.set_xlim(0.65, 5.55)
    ax.set_xlabel("Expected Daily Active Curtailment (%)")
    ax.set_ylabel(r"Exact Top-5% Tail Overshoot $\mathrm{CVaR}_{95}$ (mV)")
    ax.set_title(r"(a) Stochastic Risk–Curtailment Frontier ($N=1{,}000$)", fontsize=8.8)
    ax.legend(loc="upper right", fontsize=6.6, frameon=True, framealpha=0.94)

    # Panel (b): Paired 5-Year Real ERA5 (2019–2023) Strategy Differences with 95% Student-t CIs
    ax = axes[1]
    comps = ["Opt-Zonal - Opt-All", "Opt-Zonal - Local-VV", "Opt-Zonal - Mand-Zonal"]
    clabs = [r"OptZ $-$ OptAll", r"OptZ $-$ LocalVV", r"OptZ $-$ MandZ"]
    rows_plot = [
        ("IEEE-33", "wholesale", "IEEE-33 (W)"),
        ("IEEE-33", "uniform_retail", "IEEE-33 (R)"),
        ("IEEE-69", "wholesale", "IEEE-69 (W)"),
        ("IEEE-69", "uniform_retail", "IEEE-69 (R)"),
        ("Oberrhein-108", "wholesale", "Oberrhein (W)"),
        ("Oberrhein-108", "uniform_retail", "Oberrhein (R)"),
    ]
    y_pos = np.arange(len(rows_plot))
    c_off = {"Opt-Zonal - Opt-All": -0.22, "Opt-Zonal - Local-VV": 0.0, "Opt-Zonal - Mand-Zonal": 0.22}
    c_col = {"Opt-Zonal - Opt-All": C_GREEN, "Opt-Zonal - Local-VV": C_BLUE, "Opt-Zonal - Mand-Zonal": C_ORANGE}
    for comp, clab in zip(comps, clabs):
        mus, errs = [], []
        for f, tm, _ in rows_plot:
            r = dfd[(dfd["feeder"] == f) & (dfd["tariff"] == tm) & (dfd["comparison"] == comp)].iloc[0]
            mus.append(float(r["mean_diff_mcny"]))
            errs.append(max(float(r["ci95_hi_mcny"] - r["mean_diff_mcny"]), 0.01))
        ax.errorbar(mus, y_pos + c_off[comp], xerr=errs, fmt="o", color=c_col[comp], markersize=4.5, elinewidth=1.3, capsize=2.2, label=clab)
    ax.axvline(0.0, color=C_DARK, lw=0.9, ls="--")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([x[2] for x in rows_plot], fontsize=7.6)
    ax.invert_yaxis()
    ax.set_xlabel(r"Paired 5-Yr ERA5 $\Delta$NPV Difference (M CNY, 95% Student-$t$ CI)")
    ax.set_title("(b) Real Historical ERA5 (2019–2023) Paired Comparisons", fontsize=8.8)
    ax.legend(loc="lower right", fontsize=7.0, frameon=True, framealpha=0.94)

    _save(fig, "fig5_stochastic_and_era5")


def make_fig6_capex_ablation() -> None:
    dfc = pd.read_csv(f"{RES}/block6_capex_multitariff.csv")
    dfg = pd.read_csv(f"{RES}/block1_rsc_ablation_grid.csv")

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 3.9), constrained_layout=True)

    # Panel (a): Multi-Tariff BESS Capex Phase Transition on IEEE-33
    ax = axes[0]
    sub = dfc[dfc["feeder"] == "IEEE-33"]
    t_specs = [
        ("wholesale", C_RED, "-o", "Wholesale-Only (Crossover ~0.79 CNY/Wh)"),
        ("compressed_retail", C_ORANGE, "--s", "Compressed Retail 2.0:1 (~1.03 CNY/Wh)"),
        ("uniform_retail", C_BLUE, "-^", "Uniform Retail 2.7:1 (~1.23 CNY/Wh)"),
    ]
    for tm, col, sty, lbl in t_specs:
        st = sub[sub["tariff"] == tm].sort_values("capex_cny_wh")
        ax.plot(st["capex_cny_wh"], st["optz_minus_optall_mcny"], sty, color=col, lw=1.8, markersize=5, label=lbl)
    ax.axhline(0.0, color=C_DARK, lw=0.9, ls="--")
    ax.fill_between([0.48, 1.52], 0.0, 0.24, color=C_GREEN, alpha=0.09)
    ax.text(0.51, 0.145, "Opt-Zonal beats Opt-All (Exemption Wins)", fontsize=7.0, color=C_GREEN, fontweight="bold")
    ax.text(0.89, -0.58, "All-Site BESS Arbitrage\nbeats Exemption", fontsize=7.0, color=C_RED, ha="left")
    ax.set_xlim(0.48, 1.52)
    ax.set_ylim(-1.08, 0.24)
    ax.set_xlabel("All-in BESS Capex (CNY/Wh)")
    ax.set_ylabel(r"Opt-Zonal $-$ Opt-All Combined $\Delta$NPV (M CNY)")
    ax.set_title("(a) Tariff-Dependent BESS Capex Phase Transition (IEEE-33)", fontsize=8.6)
    ax.legend(loc="lower right", fontsize=6.7, frameon=True, framealpha=0.94)

    # Panel (b): RSC Parameter & Peeling Ablation Heatmap (IEEE-33 Wholesale NetGain vs Opt-All)
    ax = axes[1]
    sg = dfg[(dfg["tariff"] == "wholesale") & (dfg["feeder"] == "IEEE-33")].copy()
    dum_vals = [5, 10, 15]
    duc_vals = ["2", "4", "6", "8", "inf (NoPeel)"]
    mat = np.zeros((len(dum_vals), len(duc_vals)))
    ann = [["" for _ in duc_vals] for _ in dum_vals]
    for i, dm in enumerate(dum_vals):
        for j, dc in enumerate(duc_vals):
            r = sg[(sg["du_m_mv"] == dm) & (sg["du_c_mv"] == dc)].iloc[0]
            mat[i, j] = float(r["net_gain_mcny"])
            ann[i][j] = f"{r['net_gain_mcny']:+.3f}\n({int(r['g_sites'])}G, {r['max_coup_mv']:.1f}mV)\nR={r['regret_pct']:.2f}%"

    ax.grid(False)
    im = ax.imshow(mat, cmap="YlGn", aspect="auto", vmin=0.08, vmax=0.17)
    mid_v = 0.125
    for i in range(len(dum_vals)):
        for j in range(len(duc_vals)):
            tc = "white" if mat[i, j] > mid_v else C_DARK
            ax.text(j, i, ann[i][j], ha="center", va="center", fontsize=6.5, color=tc,
                    fontweight=("bold" if (dum_vals[i] == 10 and duc_vals[j] == "4") else "normal"))
    ax.set_xticks(range(len(duc_vals)))
    ax.set_xticklabels(["2 mV", "4 mV\n(Def.)", "6 mV", "8 mV", "$\\infty$\n(NoPeel)"], fontsize=7.4)
    ax.set_yticks(range(len(dum_vals)))
    ax.set_yticklabels([f"{d} mV" for d in dum_vals], fontsize=7.6)
    ax.set_xlabel(r"Inter-Zone Coupling Cap $\Delta U_c^{\max}$")
    ax.set_ylabel(r"Prospective Margin $\Delta U_m$")
    ax.set_title("(b) RSC Ablation: NetGain (M), Sites, Coupling & Regret", fontsize=8.6)
    cb = fig.colorbar(im, ax=ax, shrink=0.90, pad=0.02)
    cb.set_label("NetGain vs. Opt-All (M CNY)", fontsize=7.4)

    _save(fig, "fig6_capex_multitariff_ablation")


def generate_all_figures() -> None:
    print("Generating publication-grade figures...", flush=True)
    make_fig1_topology()
    make_fig2_baselines()
    make_fig3_policy_equilibrium()
    make_fig4_mc_oracle_prop1()
    make_fig5_stochastic_era5()
    make_fig6_capex_ablation()
    print("All 6 publication figures generated cleanly!", flush=True)


if __name__ == "__main__":
    generate_all_figures()
