"""
Publication-Grade Double-Column Figure Suite (Elsevier SEGAN Standard, 300 DPI PNG + Vector PDF).

All voltage margins, coupling caps, and overshoots are strictly in milli-per-unit
(1 mp.u. = 1e-3 p.u.).
Generates 6 colorblind-safe (Okabe-Ito) figures strictly from frozen CSVs in `results/`:
  Fig. 1: Radial topology & multi-hour ex-ante RSC cutset zoning across all 3 feeders
  Fig. 2: Three-tier interconnection comparison (incl. RSC-T0+T1, RSC-T1Floor+DOE, OLTC+RSC)
  Fig. 3: Dual-valuation Stakeholder NPV & Investor Variational GNE (VGNE) vs. Social Planner
  Fig. 4: 300-run MC Tail-Risk vs. Median NetGain, 174-State Oracle, & Prop. 1 Tightness Audit
  Fig. 5: Unclamped CVaR95 (mp.u.) Pareto Frontier & Transparent Paired ERA5 CIs (incl. OptZ - Local-VV+VW)
  Fig. 6: Multi-Tariff BESS Capex Phase Transition & Multi-Feeder MC Coupling-Cap Tail-Risk Pareto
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

from era5_calibration import build_calibrated_feeder
from zoning import compute_rsc_zoning

RES = "results"
OUT = "figures"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.0,
    "axes.labelsize": 8.4,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "legend.fontsize": 7.3,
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
    G = nx.DiGraph()
    N = model.n_non_slack
    G.add_node(-1)
    for j in range(N):
        G.add_edge(int(model.parent_idx[j]), j)
    depth = {-1: 0}
    order = list(nx.bfs_tree(G, -1).nodes())
    for u in order[1:]:
        p = list(G.predecessors(u))[0]
        depth[u] = depth[p] + 1
    leaves = {}
    for u in reversed(order):
        ch = list(G.successors(u))
        leaves[u] = 1 if not ch else sum(leaves[c] for c in ch)
    pos = {}
    def _assign(u, y_lo, y_hi):
        pos[u] = (depth[u], 0.5 * (y_lo + y_hi))
        cur = y_lo
        for c in sorted(G.successors(u), key=lambda k: -leaves[k]):
            span = (y_hi - y_lo) * (leaves[c] / max(leaves[u], 1))
            _assign(c, cur, cur + span)
            cur += span
    _assign(-1, 0.0, 1.0)
    return pos


def make_fig1_topology() -> None:
    feeders = [build_calibrated_feeder(n, 1.02) for n in ("IEEE-33", "IEEE-69", "Oberrhein-108")]
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.6), constrained_layout=True)

    for ax, fb, panel in zip(axes, feeders, ["(a)", "(b)", "(c)"]):
        z = compute_rsc_zoning(fb, du_coup_max_pu=0.004, enable_peeling=True)
        model = fb.model
        N = model.n_non_slack
        cand = fb.target_pv_mw > fb.base_pv_mw + 1e-6
        pos = _radial_tree_pos(model)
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

        sx, sy = pos[-1]
        ax.scatter([sx], [sy], s=70, marker="s", color=C_DARK, zorder=5)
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
        ax.scatter([pos[k][0] for k in z.cutset_roots], [pos[k][1] for k in z.cutset_roots],
                   s=ms_pv * 1.25, marker="D", facecolors="none", edgecolors=C_ORANGE, lw=1.6, zorder=6)

        n_g_s = int(np.sum(z.green_mask & cand))
        n_c_s = int(np.sum(cand))
        v_lbl = f"{fb.vn_kv:.2f} kV" if fb.vn_kv < 15 else f"{fb.vn_kv:.0f} kV"
        ax.set_title(
            f"{panel} {fb.short_name} ({v_lbl})\n"
            f"Exempt: {n_g_s}/{n_c_s} sites | Coup: {z.max_interzone_coupling_pu*1e3:.2f} mp.u. (cap 4)",
            fontsize=8.2,
        )
        ax.set_xlabel("Hop Depth from Substation")
        ax.set_yticks([])
        ax.grid(axis="x", alpha=0.25)

    handles = [
        Line2D([0], [0], marker="s", color="w", markerfacecolor=C_DARK, markersize=6, label="Substation"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_GREEN, markeredgecolor=C_DARK, markersize=6, label=r"Exempt Applicant ($\mathcal{G}\cap\mathcal{A}$)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_RED, markeredgecolor=C_DARK, markersize=6, label=r"Managed Applicant ($\mathcal{M}\cap\mathcal{A}$)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_GREEN, alpha=0.65, markersize=5, label=r"Exempt Bus ($\mathcal{G}$)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_BLUE, alpha=0.55, markersize=5, label=r"Managed Bus ($\mathcal{M}$)"),
        Line2D([0], [0], marker="D", color=C_ORANGE, markerfacecolor="none", lw=2.0, markersize=6, label=r"Cutset Boundary ($\mathcal{K}$)"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.07), ncol=6, frameon=False)
    _save(fig, "fig1_topology_zoning")


def make_fig2_baselines() -> None:
    df = pd.read_csv(f"{RES}/tab3_baselines_u0.csv")
    sub = df[np.isclose(df["v0_pu"], 1.02)]
    strats = ["Rigid", "Reconductoring-MinCost", "Local-VV+VW", "RSC-T0+T1", "OLTC-2step", "OLTC+Local-VV", "Opt-Zonal", "OLTC+RSC-Zonal", "Opt-All"]
    slabels = ["Rigid\n(T0)", "Recond.\nMinCost", "Local\nVV+VW", "RSC\nT0+T1", "OLTC\n2-Step", "OLTC+\nLoc.VV", "Opt-\nZonal", "OLTC+\nRSC", "Opt-\nAll"]

    fig, axes = plt.subplots(2, 3, figsize=(11.6, 5.5), constrained_layout=True)
    for row_i, (tmode, ttitle) in enumerate([("wholesale", "Wholesale-Only"), ("uniform_retail", "Uniform Retail TOU (2.7:1)")]):
        for col_i, feeder in enumerate(["IEEE-33", "IEEE-69", "Oberrhein-108"]):
            ax = axes[row_i, col_i]
            vals, cols = [], []
            for s in strats:
                m = sub[(sub["tariff"] == tmode) & (sub["feeder"] == feeder) & (sub["strategy"] == s)]
                v = float(m.iloc[0]["comb_inc_npv_mcny"]) if len(m) > 0 and m.iloc[0]["feasible"] else 0.0
                vals.append(v)
                if s in ("Opt-Zonal", "OLTC+RSC-Zonal"):
                    cols.append(C_GREEN)
                elif s == "RSC-T0+T1":
                    cols.append(C_PURPLE)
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
            ymin = min(0.0, min(vals) * 1.10) if min(vals) < 0 else (min(vals) * 0.88 if feeder == "Oberrhein-108" else 0.0)
            ax.set_ylim(ymin, ymax)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2.0, v + (ymax - ymin) * 0.018, f"{v:.2f}", ha="center", va="bottom", fontsize=6.5)
            ax.set_xticks(x)
            ax.set_xticklabels(slabels, fontsize=6.5)
            if col_i == 0:
                ax.set_ylabel(f"Combined $\\Delta$NPV (M CNY)\n[{ttitle}]")
            panel_chr = chr(ord("a") + row_i * 3 + col_i)
            ax.set_title(f"({panel_chr}) {feeder} — {ttitle}", fontsize=8.4)

    handles = [
        Patch(facecolor=C_GRAY, edgecolor=C_DARK, label="Unassisted / Hardware"),
        Patch(facecolor=C_SKY, edgecolor=C_DARK, label="Tier 1: Zero-Telemetry Local Droop"),
        Patch(facecolor=C_PURPLE, edgecolor=C_DARK, label="Tier 0+1: RSC Exempt + Local VV+VW"),
        Patch(facecolor=C_ORANGE, edgecolor=C_DARK, label="Substation OLTC"),
        Patch(facecolor=C_GREEN, edgecolor=C_DARK, label="Tier 2: Proposed RSC Zonal / Stacked"),
        Patch(facecolor=C_BLUE, edgecolor=C_DARK, label="Tier 2: All-Feeder Telemetry"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.095), ncol=3, frameon=False)
    _save(fig, "fig2_baselines_u0")


def make_fig3_policy_equilibrium() -> None:
    dfp = pd.read_csv(f"{RES}/tab4_policy_dual.csv")
    dfe = pd.read_csv(f"{RES}/tab4b_vgne_equilibrium.csv")

    fig, axes = plt.subplots(2, 2, figsize=(10.6, 6.4), constrained_layout=True)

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
        ax.set_xticklabels(pstrats, fontsize=7.4)
        ax.set_ylabel(r"$\Delta$NPV (M CNY, 25-yr)")
        ax.set_title(f"{ptag} {ttl}", fontsize=8.4)

    eq_regs = ["Social-Opt-Zonal", "VGNE-NoMand", "VGNE-MandU (40% Floor)", "VGNE-MandZ (40% Floor)", "VGNE-Credit150 (Zonal)", "VGNE-Credit300 (Zonal)"]
    eq_labs = ["Social\nOpt-Zonal", "VGNE\nNoMand", "VGNE\nMand-U", "VGNE\nMand-Z", "VGNE\nCred150", "VGNE\nCred300"]
    for ci, (tmode, ptag, ttl) in enumerate([
        ("wholesale", "(c)", "Investor Variational GNE — Wholesale (IEEE-33)"),
        ("uniform_retail", "(d)", "Investor Variational GNE — Retail TOU (IEEE-33)"),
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
        ymin = min(min(dso_v) * 1.22, -0.8)
        ax.set_ylim(ymin, ymax)
        for xi, cv in zip(x, comb_v):
            ax.text(xi + w, cv + (ymax - ymin) * 0.02, f"{cv:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(eq_labs, fontsize=7.2)
        ax.set_ylabel(r"$\Delta$NPV (M CNY, 25-yr)")
        ax.set_title(f"{ptag} {ttl}", fontsize=8.4)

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

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.1), constrained_layout=True)

    # Panel (a): 300-run MC Post-Telemetry Worst-5% Tail Risk (CVaR5 NetGain) vs Median NetGain!
    ax = axes[0]
    m_order = ["RSC-4mp.u.", "RSC-8mp.u.", "RSC-NoPeel", "Uprosp-Thresh", "kMeans-Uprosp", "Modularity-Uprosp", "Spectral-Uprosp", "Ubase-Blind"]
    m_short = ["RSC (4 mp.u.)", "RSC (8 mp.u.)", "RSC NoPeel", r"$U^{\mathrm{prosp}}$ Th.", r"$k$-Means", "Modularity", "Spectral", r"$U^{\mathrm{base}}$ Blind"]
    y_pos = np.arange(len(m_order))
    f_offsets = {"IEEE-33": -0.22, "IEEE-69": 0.0, "Oberrhein-108": 0.22}
    f_cols = {"IEEE-33": C_GREEN, "IEEE-69": C_BLUE, "Oberrhein-108": C_ORANGE}
    x_clip_lo = -1.65
    for feeder in ["IEEE-33", "IEEE-69", "Oberrhein-108"]:
        sub = dfm[dfm["feeder"] == feeder].set_index("method")
        meds = [float(sub.loc[m, "med_net_gain_mcny"]) for m in m_order]
        cv5 = [max(float(sub.loc[m, "cvar5_net_gain_mcny"]), x_clip_lo) for m in m_order]
        # Draw crisp bar from CVaR5 (tail risk) to Median (typical gain)!
        for yi, (c5, md) in enumerate(zip(cv5, meds)):
            yy = yi + f_offsets[feeder]
            ax.plot([c5, md], [yy, yy], color=f_cols[feeder], lw=1.6, alpha=0.85)
        ax.scatter(meds, y_pos + f_offsets[feeder], s=26, color=f_cols[feeder], edgecolors=C_DARK, lw=0.5, label=f"{feeder} (Med.)", zorder=4)
        ax.scatter(cv5, y_pos + f_offsets[feeder], s=22, marker="x", color=f_cols[feeder], lw=1.3, zorder=5)
    ax.axvline(0.0, color=C_DARK, lw=0.9, ls="--")
    ax.set_xlim(x_clip_lo - 0.08, 0.85)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(m_short, fontsize=7.4)
    ax.invert_yaxis()
    ax.set_xlabel(r"Post-Telemetry NetGain: $\mathrm{CVaR}_5$ ($\times$) to Median ($\bullet$) [M CNY]")
    ax.set_title("(a) 300-Run MC Tail-Risk Insurance", fontsize=8.5)
    ax.legend(loc="upper left", fontsize=6.7, frameon=True, framealpha=0.94)

    # Panel (b): Exact 174-State Contiguous Oracle on IEEE-33 (Wholesale)
    ax = axes[1]
    o_w = dfo[dfo["tariff"] == "wholesale"]
    oc_w = dfoc[dfoc["tariff"] == "wholesale"].set_index("method")
    ax.scatter(o_w["n_green_sites"], o_w["comb_inc_npv_mcny"], s=18, color="#B0C4DE", alpha=0.75, label="All 174 Contig. Partitions", zorder=2)
    best_r = o_w.iloc[0]
    ax.scatter([best_r["n_green_sites"]], [best_r["comb_inc_npv_mcny"]], s=115, marker="*", color=C_RED, edgecolors=C_DARK, lw=0.8, label="Exact Contig. Oracle (Rank 1)", zorder=7)

    r_all_o = oc_w.loc["Opt-All (No Exemption)"]
    r_4 = oc_w.loc["RSC-4mp.u."]
    r_np = oc_w.loc["RSC-NoPeel"]
    r_bl = oc_w.loc["Ubase-Blind"]
    ax.scatter([r_all_o["g_sites"]], [r_all_o["comb_inc_npv_mcny"]], s=55, marker="D", color=C_DARK, zorder=6)
    ax.scatter([r_4["g_sites"]], [r_4["comb_inc_npv_mcny"]], s=62, marker="o", color=C_GREEN, edgecolors=C_DARK, lw=0.8, zorder=7)
    ax.scatter([r_np["g_sites"]], [r_np["comb_inc_npv_mcny"]], s=58, marker="s", color=C_ORANGE, edgecolors=C_DARK, lw=0.8, zorder=6)
    ax.scatter([r_bl["g_sites"]], [r_bl["comb_inc_npv_mcny"]], s=55, marker="X", color=C_PURPLE, edgecolors=C_DARK, lw=0.7, zorder=6)

    y_hi = float(best_r["comb_inc_npv_mcny"])
    y_lo = float(o_w["comb_inc_npv_mcny"].min())
    yrng = max(y_hi - y_lo, 0.5)
    ax.annotate(f"Opt-All\n(Rk {int(r_all_o['rank_among_174'])})", (r_all_o["g_sites"], r_all_o["comb_inc_npv_mcny"]),
                xytext=(0.3, r_all_o["comb_inc_npv_mcny"] - 0.25 * yrng),
                arrowprops=dict(arrowstyle="->", lw=0.8, color=C_DARK), fontsize=6.5, color=C_DARK)
    ax.annotate(f"RSC-4/8 mp.u.\n(Rk {int(r_4['rank_among_174'])})", (r_4["g_sites"], r_4["comb_inc_npv_mcny"]),
                xytext=(max(0.5, r_4["g_sites"] - 1.3), y_hi + 0.05 * yrng),
                arrowprops=dict(arrowstyle="->", lw=0.8, color=C_GREEN), fontsize=6.6, color=C_GREEN, fontweight="bold")
    ax.annotate(f"No-Peel/Uprosp\n(Rk {int(r_np['rank_among_174'])})", (r_np["g_sites"], r_np["comb_inc_npv_mcny"]),
                xytext=(max(1.5, r_np["g_sites"] - 4.2), r_np["comb_inc_npv_mcny"] - 0.16 * yrng),
                arrowprops=dict(arrowstyle="->", lw=0.8, color=C_ORANGE), fontsize=6.3, color=C_DARK)
    ax.annotate(f"Oracle ({int(best_r['n_green_sites'])}G)", (best_r["n_green_sites"], y_hi),
                xytext=(min(10.5, best_r["n_green_sites"] + 1.5), y_hi + 0.05 * yrng),
                arrowprops=dict(arrowstyle="->", lw=0.8, color=C_RED), fontsize=6.6, color=C_RED, fontweight="bold")
    ax.annotate(f"Blind\n(Rk {int(r_bl['rank_among_174'])})", (r_bl["g_sites"], r_bl["comb_inc_npv_mcny"]),
                xytext=(9.0, r_bl["comb_inc_npv_mcny"] + 0.14 * yrng),
                arrowprops=dict(arrowstyle="->", lw=0.8, color=C_PURPLE), fontsize=6.5, color=C_PURPLE)
    ax.set_ylim(y_lo - 0.08 * yrng, y_hi + 0.18 * yrng)
    ax.set_xlim(-0.7, 13.7)
    ax.set_xlabel(r"Exempt Applicant Sites $|\mathcal{G}\cap\mathcal{A}|$")
    ax.set_ylabel(r"Combined $\Delta$NPV (M CNY, Wholesale)")
    ax.set_title("(b) Exact 174-State IEEE-33 Oracle", fontsize=8.5)
    ax.legend(loc="lower left", fontsize=6.6, frameon=True, framealpha=0.92)

    # Panel (c): Proposition 1 Closed-Form Feasibility & Tightness vs Realized QP Regret
    ax = axes[2]
    p1 = dfraw[dfraw["prop1_pass"].notna()].copy()
    cf_m = p1["closed_form_feas"].astype(bool)
    x_cf = np.maximum(p1.loc[cf_m, "regret_qp_mcny"].to_numpy(dtype=float), 1e-4)
    y_cf = np.maximum(p1.loc[cf_m, "primal_upper_mcny"].to_numpy(dtype=float), 1e-4)
    x_pr = np.maximum(p1.loc[~cf_m, "regret_qp_mcny"].to_numpy(dtype=float), 1e-4)
    y_pr = np.maximum(p1.loc[~cf_m, "primal_upper_mcny"].to_numpy(dtype=float), 1e-4)
    x_all = np.maximum(p1["regret_qp_mcny"].to_numpy(dtype=float), 1e-4)
    y_du = np.maximum(p1["dual_proxy_mcny"].to_numpy(dtype=float), 1e-4)

    cf_pct = 100.0 * float(cf_m.mean())
    med_tr = float(p1["tightness_ratio"].dropna().median())
    ax.scatter(x_cf, y_cf, s=13, alpha=0.60, color=C_GREEN, label=f"Step-2 Closed-Form ({cf_pct:.1f}%)", zorder=4)
    ax.scatter(x_pr, y_pr, s=12, alpha=0.55, marker="^", color=C_BLUE, label="Step-3 Projected Fallback", zorder=4)
    ax.scatter(x_all, y_du, s=9, alpha=0.28, marker="x", color=C_RED, label="1st-Order Dual Proxy", zorder=3)
    lim_lo, lim_hi = 1e-4, max(float(np.max(p1["primal_upper_mcny"])) * 1.6, 2.0)
    ax.plot([lim_lo, lim_hi], [lim_lo, lim_hi], color=C_DARK, lw=1.1, ls="--", label="$y=x$ (Exact Equality)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lim_lo, lim_hi)
    ax.set_ylim(lim_lo, lim_hi)
    ax.set_xlabel(r"Realized Exact QP Regret $\mathcal{R}^{\mathrm{QP}}$ (M CNY)")
    ax.set_ylabel("Prop. 1 Bound / Dual Proxy (M CNY)")
    ax.set_title(f"(c) Prop. 1 Tightness (Med. {med_tr:.2f}x)", fontsize=8.5)
    ax.legend(loc="lower right", fontsize=6.4, frameon=True, framealpha=0.92)

    _save(fig, "fig4_mc_oracle_prop1")


def make_fig5_stochastic_era5() -> None:
    dfr = pd.read_csv(f"{RES}/tab6_stochastic_retail.csv")
    dfw = pd.read_csv(f"{RES}/tab6b_stochastic_wholesale.csv")
    dfd = pd.read_csv(f"{RES}/tab7b_era5_paired_diffs.csv")

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), constrained_layout=True)

    # Panel (a): Unclamped CVaR95 (mp.u.) vs Curtailment Pareto
    ax = axes[0]
    mp_r = dfr[dfr["Group"] == "Fcst-DOE-Pareto"]
    ht_r = dfr[(dfr["Group"] == "Stress-HeavyTail") & (dfr["Label"].str.contains("margin="))]
    hy_r = dfr[dfr["Group"] == "Hybrid"].iloc[0]
    mp_w = dfw[dfw["Group"] == "Fcst-DOE-Pareto"]
    hy_w = dfw[dfw["Group"] == "Hybrid"].iloc[0]

    ax.plot(mp_r["curt_pct"], mp_r["cvar95_mpu"], "-o", color=C_BLUE, lw=1.8, markersize=5, label="Retail Unclamped Fcst-DOE (0–16 mp.u.)")
    ax.plot(ht_r["curt_pct"], ht_r["cvar95_mpu"], "--s", color=C_RED, lw=1.5, markersize=5, label="Retail Heavy-Tail $t(4)$ (9–20 mp.u.)")
    ax.plot(mp_w["curt_pct"], mp_w["cvar95_mpu"], ":^", color=C_ORANGE, lw=1.5, markersize=5, label="Wholesale Unclamped Fcst-DOE (0–16 mp.u.)")
    ax.scatter([hy_r["curt_pct"]], [hy_r["cvar95_mpu"]], s=135, marker="*", color=C_GREEN, edgecolors=C_DARK, lw=0.8, zorder=6, label="Hybrid DOE + Local VV+VW (Retail)")
    ax.scatter([hy_w["curt_pct"]], [hy_w["cvar95_mpu"]], s=100, marker="P", color=C_PURPLE, edgecolors=C_DARK, lw=0.8, zorder=6, label="Hybrid DOE + Local VV+VW (Wholesale)")

    r0, r9, r16 = mp_r.iloc[0], mp_r.iloc[2], mp_r.iloc[4]
    ax.annotate("0 mp.u.", (r0["curt_pct"], r0["cvar95_mpu"]), xytext=(r0["curt_pct"] + 0.10, r0["cvar95_mpu"] + 0.15), fontsize=6.6, color=C_BLUE)
    ax.annotate("9 mp.u.", (r9["curt_pct"], r9["cvar95_mpu"]), xytext=(r9["curt_pct"] - 0.52, r9["cvar95_mpu"] - 0.15), fontsize=6.6, color=C_BLUE)
    ax.annotate("16 mp.u.", (r16["curt_pct"], r16["cvar95_mpu"]), xytext=(r16["curt_pct"] - 0.15, r16["cvar95_mpu"] + 0.42), fontsize=6.6, color=C_BLUE)
    ax.annotate(f"Hybrid Retail:\n0.00 mp.u. @ {hy_r['curt_pct']:.2f}%", (hy_r["curt_pct"], hy_r["cvar95_mpu"]),
                xytext=(1.92, 3.15), arrowprops=dict(arrowstyle="->", lw=0.9, color=C_GREEN),
                fontsize=6.7, color=C_GREEN, fontweight="bold")
    ax.annotate(f"Hybrid Wholesale:\n0.00 mp.u. @ {hy_w['curt_pct']:.2f}%", (hy_w["curt_pct"], hy_w["cvar95_mpu"]),
                xytext=(3.55, 2.25), arrowprops=dict(arrowstyle="->", lw=0.9, color=C_PURPLE),
                fontsize=6.7, color=C_PURPLE, fontweight="bold")
    ymax_cv = max(float(mp_r["cvar95_mpu"].max()), float(mp_w["cvar95_mpu"].max())) * 1.15
    ax.set_xlim(0.90, 4.90)
    ax.set_ylim(-0.55, ymax_cv)
    ax.set_xlabel("Expected Daily Active Curtailment (%)")
    ax.set_ylabel(r"Exact Top-5% Tail Overshoot $\mathrm{CVaR}_{95}$ (mp.u.)")
    ax.set_title(r"(a) Unclamped Stochastic Risk–Curtailment Frontier ($N=1{,}000$)", fontsize=8.5)
    ax.legend(loc="upper right", fontsize=6.4, frameon=True, framealpha=0.94)

    # Panel (b): Transparent Paired 5-Yr ERA5 Differences — EXPLICITLY including OptZ - Local-VV+VW!
    ax = axes[1]
    comps = ["Opt-Zonal - Local-VV+VW", "Opt-Zonal - Opt-All", "Opt-Zonal - Mand-Zonal", "OLTC+RSC-Zonal - OLTC+Local-VV"]
    clabs = [r"OptZ $-$ Local-VV+VW", r"OptZ $-$ OptAll", r"OptZ $-$ MandZ", r"OLTC+RSC $-$ OLTC+LVV"]
    rows_plot = [
        ("IEEE-33", "wholesale", "IEEE-33 (W)"),
        ("IEEE-33", "uniform_retail", "IEEE-33 (R)"),
        ("IEEE-69", "wholesale", "IEEE-69 (W)"),
        ("IEEE-69", "uniform_retail", "IEEE-69 (R)"),
        ("Oberrhein-108", "wholesale", "Oberrhein (W)"),
        ("Oberrhein-108", "uniform_retail", "Oberrhein (R)"),
    ]
    y_pos = np.arange(len(rows_plot))
    c_off = {
        "Opt-Zonal - Local-VV+VW": -0.27,
        "Opt-Zonal - Opt-All": -0.09,
        "Opt-Zonal - Mand-Zonal": 0.09,
        "OLTC+RSC-Zonal - OLTC+Local-VV": 0.27,
    }
    c_col = {
        "Opt-Zonal - Local-VV+VW": C_BLUE,
        "Opt-Zonal - Opt-All": C_GREEN,
        "Opt-Zonal - Mand-Zonal": C_ORANGE,
        "OLTC+RSC-Zonal - OLTC+Local-VV": C_PURPLE,
    }
    for comp, clab in zip(comps, clabs):
        mus, errs = [], []
        for f, tm, _ in rows_plot:
            m = dfd[(dfd["feeder"] == f) & (dfd["tariff"] == tm) & (dfd["comparison"] == comp)]
            if len(m) > 0:
                r = m.iloc[0]
                mus.append(float(r["mean_diff_mcny"]))
                errs.append(max(float(r["ci95_hi_mcny"] - r["mean_diff_mcny"]), 0.01))
            else:
                mus.append(np.nan)
                errs.append(0.0)
        ax.errorbar(mus, y_pos + c_off[comp], xerr=errs, fmt="o", color=c_col[comp], markersize=4.2, elinewidth=1.3, capsize=2.0, label=clab)
    ax.axvline(0.0, color=C_DARK, lw=0.9, ls="--")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([x[2] for x in rows_plot], fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlabel(r"Paired 5-Yr ERA5 $\Delta$NPV Difference (M CNY, 95% Student-$t$ CI)")
    ax.set_title("(b) Calibrated ERA5 Paired Comparisons (VVO + Forecast-MPC)", fontsize=8.5)
    ax.legend(loc="lower right", fontsize=6.6, frameon=True, framealpha=0.94)

    _save(fig, "fig5_stochastic_and_era5")


def make_fig6_capex_ablation() -> None:
    dfc = pd.read_csv(f"{RES}/block6_capex_multitariff.csv")
    dfp = pd.read_csv(f"{RES}/block4b_mc_peeling_pareto.csv")

    fig, axes = plt.subplots(1, 2, figsize=(11.3, 4.0), constrained_layout=True)

    # Panel (a): Multi-Tariff BESS Capex Phase Transition on IEEE-33
    ax = axes[0]
    sub = dfc[dfc["feeder"] == "IEEE-33"]
    t_specs = [
        ("wholesale", C_RED, "-o", "Wholesale-Only"),
        ("compressed_retail", C_ORANGE, "--s", "Compressed Retail (2.0:1)"),
        ("uniform_retail", C_BLUE, "-^", "Uniform Retail (2.7:1)"),
    ]
    for tm, col, sty, lbl in t_specs:
        st = sub[sub["tariff"] == tm].sort_values("capex_cny_wh")
        xs = st["capex_cny_wh"].to_numpy(dtype=float)
        ys = st["optz_minus_optall_mcny"].to_numpy(dtype=float)
        # Estimate zero crossing cleanly
        cx_txt = ""
        for k in range(len(xs) - 1):
            if ys[k] <= 0.0 <= ys[k + 1] and (ys[k + 1] - ys[k]) > 1e-6:
                cx = xs[k] + (0.0 - ys[k]) * (xs[k + 1] - xs[k]) / (ys[k + 1] - ys[k])
                cx_txt = f" (~{cx:.2f} CNY/Wh)"
                break
        ax.plot(xs, ys, sty, color=col, lw=1.8, markersize=5, label=lbl + cx_txt)
    ax.axhline(0.0, color=C_DARK, lw=0.9, ls="--")
    ymin_c = float(sub["optz_minus_optall_mcny"].min()) * 1.15
    ymax_c = max(float(sub["optz_minus_optall_mcny"].max()) * 1.35, 0.25)
    ax.fill_between([0.48, 1.52], 0.0, ymax_c, color=C_GREEN, alpha=0.09)
    ax.text(0.51, ymax_c * 0.62, "Opt-Zonal beats Opt-All (Exemption Wins)", fontsize=7.0, color=C_GREEN, fontweight="bold")
    ax.text(0.88, ymin_c * 0.55, "All-Site BESS Arbitrage\nbeats Exemption", fontsize=7.0, color=C_RED, ha="left")
    ax.set_xlim(0.48, 1.52)
    ax.set_ylim(ymin_c, ymax_c)
    ax.set_xlabel("All-in BESS Capex (CNY/Wh)")
    ax.set_ylabel(r"Opt-Zonal $-$ Opt-All Combined $\Delta$NPV (M CNY)")
    ax.set_title("(a) Tariff-Dependent BESS Capex Phase Transition (IEEE-33)", fontsize=8.5)
    ax.legend(loc="lower right", fontsize=6.6, frameon=True, framealpha=0.94)

    # Panel (b): Non-Degenerate Multi-Feeder MC Coupling-Cap Tail-Risk Pareto Curve!
    ax = axes[1]
    f_specs = [
        ("IEEE-33", C_GREEN, "-o"),
        ("IEEE-69", C_BLUE, "-s"),
        ("Oberrhein-108", C_ORANGE, "-^"),
    ]
    for fname, col, sty in f_specs:
        sf = dfp[dfp["feeder"] == fname].copy()
        ax.plot(sf["med_exempt_pct"], sf["cvar5_net_gain_mcny"], sty, color=col, lw=1.8, markersize=5.2, label=fname)
        # Star the default 4 mp.u. sweet-spot and annotate endpoints
        r4 = sf[sf["cap_label"] == "4 mp.u."]
        if len(r4) > 0:
            x4, y4 = float(r4.iloc[0]["med_exempt_pct"]), float(r4.iloc[0]["cvar5_net_gain_mcny"])
            ax.scatter([x4], [y4], s=120, marker="*", color=col, edgecolors=C_DARK, lw=0.8, zorder=7)
            if fname == "IEEE-33":
                ax.annotate("4 mp.u.\n(Default)", (x4, y4), xytext=(x4 - 3.5, y4 - 0.20),
                            arrowprops=dict(arrowstyle="->", lw=0.85, color=col), fontsize=6.6, color=col, fontweight="bold")
        rnp = sf[sf["cap_label"] == "No-Peel"]
        if len(rnp) > 0:
            xn, yn = float(rnp.iloc[0]["med_exempt_pct"]), float(rnp.iloc[0]["cvar5_net_gain_mcny"])
            if fname == "IEEE-33":
                ax.annotate("No-Peel", (xn, yn), xytext=(xn + 1.2, yn + 0.015), fontsize=6.4, color=col)
            elif fname == "IEEE-69":
                ax.annotate("No-Peel", (xn, yn), xytext=(xn + 1.2, yn - 0.010), fontsize=6.4, color=col)
            else:
                ax.annotate("No-Peel", (xn, yn), xytext=(xn - 6.5, yn + 0.035), fontsize=6.4, color=col)
    ax.axhline(0.0, color=C_DARK, lw=0.9, ls="--")
    ax.set_xlim(10.0, 86.5)
    ax.set_ylim(-0.68, 0.035)
    ax.set_xlabel("Median Exempt Applicant Share (%)")
    ax.set_ylabel(r"Worst-5% Tail NetGain $\mathrm{CVaR}_5$ vs. Opt-All (M CNY)")
    ax.set_title(r"(b) MC Coupling-Cap Pareto ($\Delta U_c^{\max} \in \{2,4,6,8,12,\infty\}$ mp.u.)", fontsize=8.5)
    ax.legend(loc="lower left", fontsize=7.0, frameon=True, framealpha=0.94)

    _save(fig, "fig6_capex_multitariff_ablation")


def generate_all_figures() -> None:
    print("Generating publication-grade figures...", flush=True)
    make_fig1_topology()
    make_fig2_baselines()
    make_fig3_policy_equilibrium()
    make_fig4_mc_oracle_prop1()
    make_fig5_stochastic_era5()
    make_fig6_capex_ablation()
    print("All 6 figures generated cleanly!", flush=True)


if __name__ == "__main__":
    generate_all_figures()
