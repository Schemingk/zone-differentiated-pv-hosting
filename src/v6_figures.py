"""
V6 Publication-Grade Figure Generator (6 clean, crisp, double-column Elsevier figures).

Generates both vector PDF and 300-DPI PNG in `figures_v6/`:
  - Fig. 1: Three-feeder topologies & Ex-Ante RSC Sensitivity-Cutset zone maps
  - Fig. 2: First-line DSO baselines & substation setpoint U0 sweep (1.00..1.03 p.u.)
  - Fig. 3: Like-for-like policy regimes (Investor + DSO) & telemetry break-even curves
  - Fig. 4: 300-deployment Monte Carlo regret distributions (RSC vs. k-Means / Ubase) & KKT duality bound
  - Fig. 5: Forecast-based stochastic Risk-Curtailment Pareto frontier & 8,760-h annual validation
  - Fig. 6: Multi-feeder BESS capex phase diagram & OFAT economic sensitivity tornado
"""

import json
import os
import sys
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SRC_DIR)
RES_DIR = os.path.join(ROOT_DIR, "results_v6") if os.path.isdir(os.path.join(ROOT_DIR, "results_v6")) else os.path.join(ROOT_DIR, "results")
FIG_DIR = os.path.join(ROOT_DIR, "figures_v6") if os.path.isdir(os.path.join(ROOT_DIR, "results_v6")) else os.path.join(ROOT_DIR, "figures")
sys.path.insert(0, SRC_DIR)

from v6_feeders import build_feeder_ieee33, build_feeder_ieee69, build_feeder_oberrhein108
from v6_exante_zoning import compute_rsc_zoning

# Clean Elsevier / IEEE publication typography & colorblind-safe Okabe-Ito palette
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.5,
    "axes.titlesize": 9.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.4,
    "axes.linewidth": 0.75,
    "grid.linewidth": 0.45,
    "grid.alpha": 0.35,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
})

C_GREEN  = "#1b9e77"   # Stiff-Exempt Green
C_YELLOW = "#e6ab02"   # Managed Yellow
C_RED    = "#d95f02"   # Severe-Stress Red
C_BLUE   = "#2166ac"   # Primary Blue (RSC / Opt-Zonal)
C_NAVY   = "#08306b"   # Dark Navy (Opt-All)
C_PURPLE = "#7570b3"   # OLTC / Secondary
C_GRAY   = "#636363"   # Baselines
C_TEAL   = "#008080"


def _save(fig, stem: str):
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIG_DIR, f"{stem}.pdf"))
    fig.savefig(os.path.join(FIG_DIR, f"{stem}.png"), dpi=300)
    plt.close(fig)
    print(f"  Saved {stem}.pdf/.png")


def _tree_layout(model) -> dict:
    """Clean deterministic radial-tree layout rooted at slack (depth along x, subtree spread along y)."""
    N = model.n_non_slack
    children = { -1: [] }
    for i in range(N):
        children[i] = []
    for i in range(N):
        children[int(model.parent_idx[i])].append(i)

    # Sort children by subtree size descending so main trunk stays centered/straight
    sub_size = {}
    def _sz(u):
        s = 1 + sum(_sz(c) for c in children[u])
        sub_size[u] = s
        return s
    _sz(-1)
    for u in children:
        children[u].sort(key=lambda c: -sub_size[c])

    # Assign depth (x) and leaf-order y
    pos = {}
    y_counter = [0.0]
    def _dfs(u, depth):
        cs = children[u]
        if not cs:
            y = y_counter[0]
            y_counter[0] += 1.0
            pos[u] = (float(depth), y)
            return y
        ys = [_dfs(c, depth + 1) for c in cs]
        y = 0.5 * (min(ys) + max(ys))
        pos[u] = (float(depth), y)
        return y
    _dfs(-1, 0)
    # Normalize y to [0, 1] and x to [0, 1]
    xs = np.array([p[0] for p in pos.values()])
    ys = np.array([p[1] for p in pos.values()])
    xm = max(xs.max() - xs.min(), 1.0)
    ym = max(ys.max() - ys.min(), 1.0)
    return {k: ((v[0] - xs.min()) / xm, (v[1] - ys.min()) / ym) for k, v in pos.items()}


def make_fig1_three_feeder_zones():
    feeders = [build_feeder_ieee33(), build_feeder_ieee69(), build_feeder_oberrhein108()]
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.55))

    titles = [
        "(a) IEEE 33-Bus (12.66 kV)",
        "(b) IEEE 69-Bus (12.66 kV)",
        "(c) Oberrhein 108-Bus (20 kV)",
    ]
    for ax, fb, title in zip(axes, feeders, titles):
        rsc = compute_rsc_zoning(fb)
        pos = _tree_layout(fb.model)
        N = fb.model.n_non_slack

        # Draw edges
        for j in range(N):
            p = int(fb.model.parent_idx[j])
            x0, y0 = pos[p]; x1, y1 = pos[j]
            col_e = "#c7c7c7" if rsc.green_mask[j] else ("#e0c080" if rsc.yellow_mask[j] else "#e0a080")
            ax.plot([x0, x1], [y0, y1], color=col_e, lw=0.85, zorder=1)

        # Draw slack substation square
        sx, sy = pos[-1]
        ax.scatter([sx], [sy], s=58, marker="s", color="#111111", zorder=5, edgecolors="white", lw=0.6)

        # Draw non-slack nodes colored by RSC zone
        node_sz = 20 if N < 40 else (12 if N < 80 else 9)
        for mask, col in [(rsc.green_mask, C_GREEN), (rsc.yellow_mask, C_YELLOW), (rsc.red_mask, C_RED)]:
            idx = np.where(mask)[0]
            if len(idx) == 0:
                continue
            xs = [pos[i][0] for i in idx]
            ys = [pos[i][1] for i in idx]
            ax.scatter(xs, ys, s=node_sz, color=col, zorder=3, edgecolors="white", lw=0.3)

        # Ring-highlight pending PV applicant sites
        c_idx = np.where(fb.candidate_mask)[0]
        ax.scatter(
            [pos[i][0] for i in c_idx], [pos[i][1] for i in c_idx],
            s=node_sz * 2.4, facecolors="none", edgecolors="#111111", lw=0.75, zorder=4
        )

        n_g = int((rsc.green_mask & fb.candidate_mask).sum())
        n_m = int((rsc.managed_mask & fb.candidate_mask).sum())
        ax.set_title(title, pad=4)
        ax.text(
            0.50, 0.02,
            f"Exempt: {n_g}/{n_g+n_m} sites ({n_g/(n_g+n_m)*100:.0f}%) | Max coupling: {rsc.max_interzone_coupling_pu*1e3:.1f} mV",
            transform=ax.transAxes, fontsize=6.4, va="bottom", ha="center",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#cccccc", alpha=0.95),
        )
        ax.set_xlim(-0.06, 1.06)
        ax.set_ylim(-0.20, 1.07)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#dddddd")

    handles = [
        Line2D([0], [0], marker="s", color="w", markerfacecolor="#111111", markersize=6, label="Substation"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_GREEN, markersize=6, label="RSC Green (Exempt)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_YELLOW, markersize=6, label="RSC Yellow (Ctrl+BESS Elig.)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_RED, markersize=6, label="RSC Red (Reactive Deficit)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="none", markeredgecolor="#111111", markeredgewidth=0.9, markersize=6.5, label="Pending PV Applicant"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.06), columnspacing=1.0, handletextpad=0.4)
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    _save(fig, "fig1_three_feeder_rsc_zones")


def make_fig2_baselines_u0():
    df = pd.read_csv(os.path.join(RES_DIR, "tab3_baselines_u0.csv"))
    feeders = ["IEEE-33", "IEEE-69", "Oberrhein-108"]
    titles = ["(a) IEEE 33-Bus (12.66 kV)", "(b) IEEE 69-Bus (12.66 kV)", "(c) Oberrhein 108-Bus (20 kV)"]

    strats = [
        ("Rigid-NoCtrl",        "Rigid (Unity PF)",    C_GRAY,   "o", "--"),
        ("Fixed-PF95",          "Fixed PF 0.95",       C_YELLOW, "s", "-."),
        ("VoltWatt-Only",       "Volt-Watt Only",      C_RED,    "^", ":"),
        ("OLTC-Opt",            "OLTC Setpoint",       C_PURPLE, "D", "-"),
        ("Flex-Zonal",          "Zonal Control Only",  C_GREEN,  "v", "-"),
        ("Opt-Zonal-ZonalCtrl", "Zonal Ctrl + BESS",   C_BLUE,   "P", "-"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.65), sharex=True)
    for idx_f, (ax, fk, title) in enumerate(zip(axes, feeders, titles)):
        sub = df[df["feeder"] == fk]
        feas_vals = sub[sub["feasible"] & (sub["strategy"] != "Reconductoring")]["comb_inc_npv_mcny"]
        ymin_cur = float(feas_vals.min())
        ymax_cur = float(feas_vals.max())
        yrange = max(ymax_cur - ymin_cur, 1.0)
        y_infeas = ymin_cur - 0.14 * yrange

        for s_key, lbl, col, mk, ls in strats:
            s = sub[(sub["strategy"] == s_key) & (sub["feasible"] == True)].sort_values("u0_pu")
            if len(s) > 0:
                ax.plot(s["u0_pu"], s["comb_inc_npv_mcny"], label=lbl, color=col, marker=mk, ls=ls, lw=1.35, ms=4.2)
            inf = sub[(sub["strategy"] == s_key) & (sub["feasible"] == False)]
            if len(inf) > 0:
                ax.scatter(inf["u0_pu"], [y_infeas] * len(inf), marker="x", color=col, s=34, zorder=6)

        ax.set_ylim(ymin_cur - 0.28 * yrange, ymax_cur + 0.08 * yrange)

        # Clean Reconductoring reference box in open space (away from bottom infeasible markers!)
        rc102 = sub[(sub["strategy"] == "Reconductoring") & (np.isclose(sub["u0_pu"], 1.02))]
        if len(rc102) > 0 and rc102["feasible"].iloc[0]:
            val = rc102["comb_inc_npv_mcny"].iloc[0]
            km = rc102["recond_km"].iloc[0]
            bx, by, ha = (0.04, 0.23, "left") if idx_f < 2 else (0.04, 0.24, "left")
            ax.text(
                bx, by, f"Recond. ({km:.1f} km):\n{val:+.1f} M (off-scale)",
                transform=ax.transAxes, fontsize=6.4, color="#8b0000", ha=ha, va="bottom", zorder=7,
                bbox=dict(boxstyle="round,pad=0.20", facecolor="#fff5f5", edgecolor="#e0b0b0", alpha=0.94),
            )
        ax.set_title(title, pad=4)
        ax.set_xlabel("Fixed Substation Setpoint $U_0$ (p.u.)")
        ax.set_xticks([1.00, 1.01, 1.02, 1.03])
        ax.grid(True)
    axes[0].set_ylabel("Combined Incremental NPV (M CNY)")
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(Line2D([0], [0], marker="x", color="w", markeredgecolor="#444444", markersize=5.5, label="Infeasible"))
    labels.append("Infeasible (at $U_0$)")
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.09), columnspacing=1.0)
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    _save(fig, "fig2_baselines_u0_robustness")


def make_fig3_policy_and_telemetry():
    df_m = pd.read_csv(os.path.join(RES_DIR, "tab4_main_strategies.csv"))
    df_t = pd.read_csv(os.path.join(RES_DIR, "fig3b_telemetry_sweep.csv"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.05), gridspec_kw={"width_ratios": [1.18, 1.0]})

    sub = df_m[df_m["feeder"] == "IEEE-33"]
    strat_order = ["Flex-Zonal", "Mandate-Uniform", "Mandate-Zonal", "Opt-Zonal-ZonalCtrl", "Opt-All"]
    strat_labels = ["Zonal\nCtrl Only", "Uniform\nMandate", "Zonal\nMandate", "Zonal\nOptimal", "Unrestr.\nOptimal"]
    x = np.arange(len(strat_order))
    w = 0.36

    for reg_idx, (reg_key, reg_lbl, dx, col_inv, col_dso) in enumerate([
        ("Binding_1.30",  "Binding (1.30)", -w / 2, "#3b82c4", "#1b9e77"),
        ("LowCapex_0.80", "Arbitrage (0.80)", +w / 2, "#fdae6b", "#d95f02"),
    ]):
        s = sub[sub["regime"] == reg_key].set_index("strategy")
        inv_v = np.array([s.loc[k, "inc_inv_npv_mcny"] for k in strat_order])
        dso_v = np.array([s.loc[k, "dso_npv_mcny"] for k in strat_order])
        comb_v = np.array([s.loc[k, "comb_inc_npv_mcny"] for k in strat_order])

        ax1.bar(x + dx, inv_v, width=w, color=col_inv, edgecolor="white", lw=0.5, label=f"Investor ({reg_lbl.split(' ')[0]})")
        pos_dso = np.maximum(dso_v, 0.0)
        neg_dso = np.minimum(dso_v, 0.0)
        ax1.bar(x + dx, pos_dso, width=w, bottom=inv_v, color=col_dso, edgecolor="white", lw=0.5, label=f"DSO Net ({reg_lbl.split(' ')[0]})")
        if np.any(neg_dso < -1e-4):
            ax1.bar(x + dx, neg_dso, width=w, bottom=0.0, color=col_dso, alpha=0.65, hatch="///", edgecolor="#222222", lw=0.4)
        ax1.scatter(x + dx, comb_v, color="#111111", marker="D", s=15, zorder=5, label="Combined NPV" if reg_idx == 0 else None)

    ax1.axhline(0, color="#333333", lw=0.65)
    ax1.set_xticks(x)
    ax1.set_xticklabels(strat_labels, fontsize=7.3)
    ax1.set_ylim(-0.9, 16.8)
    ax1.set_ylabel("25-yr Incremental NPV (M CNY)")
    ax1.set_title("(a) Stakeholder NPV Breakdown (IEEE-33)")
    ax1.grid(True, axis="y")
    ax1.legend(loc="upper left", ncol=2, frameon=True, fontsize=6.4, handlelength=1.1, columnspacing=0.8)

    styles = [
        ("IEEE-33",       C_BLUE,   "o", "-"),
        ("IEEE-69",       C_RED,    "s", "--"),
        ("Oberrhein-108", C_GREEN,  "^", "-."),
    ]
    ax2.axvspan(20, 40, color="#e8f4f8", alpha=0.85, label="Typical MV RTU+DOE capex")
    ax2.axhline(0.0, color="#222222", lw=0.8, ls=":")
    for fk, col, mk, ls in styles:
        st = df_t[(df_t["Feeder"] == fk) & (df_t["Regime"] == "Binding_1.30")].sort_values("c_tel_kcny")
        ax2.plot(st["c_tel_kcny"], st["OptZ_Diff_ZonalCtrl_minus_AllCtrl_M"], color=col, marker=mk, ls=ls, lw=1.45, ms=4.0, label=f"{fk} (Zonal vs. All Ctrl)")
    ax2.set_xlabel("Per-Site Telemetry & DOE Capex $c_{\\mathrm{tel}}$ (kCNY/site)")
    ax2.set_ylabel("Net Advantage of Green Exemption (M CNY)")
    ax2.set_title("(b) Telemetry Break-Even Cost (3 Feeders)")
    ax2.set_xlim(0, 80)
    ax2.grid(True)
    ax2.legend(loc="upper left", frameon=True, fontsize=6.6)

    fig.tight_layout(w_pad=1.6)
    _save(fig, "fig3_policy_regimes_telemetry_breakeven")


def make_fig4_mc300_regret():
    df_mc = pd.read_csv(os.path.join(RES_DIR, "mc_300_raw.csv"))
    feeders = ["IEEE-33", "IEEE-69", "Oberrhein-108"]
    methods = [("RSC", "RSC\n(Proposed)", C_BLUE), ("KM3", "$k$-Means\n($k{=}3$)", C_YELLOW), ("KM4", "$k$-Means\n($k{=}4$)", C_RED), ("UBase", "$U_{\\mathrm{base}}$\nThresh.", C_GRAY)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 2.95), gridspec_kw={"width_ratios": [1.22, 1.0]})

    positions = []
    data = []
    colors = []
    group_centers = []
    pos_cur = 0.0
    for f_i, fk in enumerate(feeders):
        g = df_mc[df_mc["feeder"] == fk]
        g_pos = []
        for m_key, _, col in methods:
            vals = g[g[f"{m_key}_feasible"]][f"{m_key}_regret_pct"].dropna().to_numpy()
            if len(vals) == 0:
                vals = np.array([np.nan])
            positions.append(pos_cur)
            data.append(vals)
            colors.append(col)
            g_pos.append(pos_cur)
            pos_cur += 0.85
        group_centers.append(np.mean(g_pos))
        pos_cur += 1.0

    bp = ax1.boxplot(
        data, positions=positions, widths=0.58, patch_artist=True, showfliers=False,
        medianprops=dict(color="#111111", lw=1.2),
        whiskerprops=dict(color="#444444", lw=0.8),
        capprops=dict(color="#444444", lw=0.8),
    )
    for patch, col in zip(bp["boxes"], colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.78)
        patch.set_edgecolor("#333333")
        patch.set_linewidth(0.6)

    for p, vals in zip(positions, data):
        if len(vals) > 1:
            ax1.scatter([p], [np.percentile(vals, 90)], marker="d", color="#111111", s=12, zorder=5)

    ax1.set_xticks(group_centers)
    ax1.set_xticklabels(feeders)
    ax1.set_ylim(-0.8, 35.5)
    ax1.set_ylabel("Operational Regret vs. Oracle (%)")
    ax1.set_title("(a) Operational Regret (300 Random Deployments)")
    ax1.grid(True, axis="y")
    leg_h = [mpatches.Patch(facecolor=c, edgecolor="#333333", alpha=0.8, label=lbl.replace("\n", " ")) for _, lbl, c in methods]
    leg_h.append(Line2D([0], [0], marker="d", color="w", markerfacecolor="#111111", markersize=4.5, label="P90 Regret"))
    ax1.legend(handles=leg_h, loc="upper right", frameon=True, fontsize=6.4, ncol=2)

    f_cols = [C_BLUE, C_RED, C_GREEN]
    for f_i, (fk, col) in enumerate(zip(feeders, f_cols)):
        g = df_mc[df_mc["feeder"] == fk].dropna(subset=["mand_zonal_gain_mcny", "RSC_netgain_tel_mcny"])
        rule_pct = g["mand_zonal_gain_mcny"] / g["opt_all_comb_mcny"] * 100.0
        opt_pct = g["RSC_netgain_tel_mcny"] / g["opt_all_comb_mcny"] * 100.0
        ax2.scatter(rule_pct, opt_pct, s=14, alpha=0.55, color=col, edgecolors="none", label=f"{fk} (n={len(g)})")

    ax2.axvline(0.0, color="#333333", lw=0.75, ls="--")
    ax2.axhline(0.0, color="#333333", lw=0.75, ls="--")
    ax2.set_xlabel("Zonal − Uniform Mandate Gain (% of Opt-All NPV)")
    ax2.set_ylabel("Opt-Zonal − Opt-All Net of Tel. (% of Opt-All NPV)")
    ax2.set_title("(b) Net Telemetry-Inclusive Advantage (RSC)")
    ax2.grid(True)
    ax2.legend(loc="lower right", frameon=True, fontsize=6.8)

    fig.tight_layout(w_pad=1.5)
    _save(fig, "fig4_mc300_regret_distributions")


def make_fig5_stochastic_and_8760h():
    df_s = pd.read_csv(os.path.join(RES_DIR, "tab6_stochastic_audit.csv"))
    with open(os.path.join(RES_DIR, "soc_traces_8760.json")) as f:
        soc_traces = json.load(f)
    df_8 = pd.read_csv(os.path.join(RES_DIR, "tab6b_8760h_validation.csv"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 2.95))

    par = df_s[df_s["Group"] == "MarginPareto"].sort_values("curt_pct")
    ax1.plot(par["curt_pct"], par["vvp_pct"], "-o", color=C_BLUE, lw=1.6, ms=4.8, label="Forecast Recourse VVP (%)")
    ann_offsets = {0: (-16, -12), 3: (5, -2), 6: (5, 3), 9: (4, 5), 12: (2, 6), 16: (-18, 6)}
    for _, r in par.iterrows():
        mm = int(r["margin_mv"])
        dx, dy = ann_offsets.get(mm, (4, 4))
        ax1.annotate(f"{mm} mV", (r["curt_pct"], r["vvp_pct"]), textcoords="offset points", xytext=(dx, dy), fontsize=6.4, color=C_BLUE)

    base = df_s[df_s["Group"] == "Baseline"]
    for _, r in base.iterrows():
        if "Open-Loop" in r["Label"]:
            ax1.scatter([r["curt_pct"]], [r["vvp_pct"]], marker="X", s=55, color=C_RED, zorder=6, label="Open-Loop Day-Ahead")
        elif "VV+VW" in r["Label"]:
            ax1.scatter([r["curt_pct"]], [r["vvp_pct"]], marker="^", s=48, color=C_GREEN, zorder=6, label="Local IEEE 1547 VV+VW")
        else:
            ax1.scatter([r["curt_pct"]], [r["vvp_pct"]], marker="s", s=45, color=C_YELLOW, zorder=6, label="Local IEEE 1547 VV Only")

    ax1_r = ax1.twinx()
    ax1_r.plot(par["curt_pct"], par["cvar95_mv"], "--d", color=C_PURPLE, lw=1.25, ms=4.0, label="Forecast Recourse CVaR$_{95}$ (mV)")
    ax1_r.set_ylabel("Overvoltage Exceedance CVaR$_{95}$ (mV)", color=C_PURPLE)
    ax1_r.tick_params(axis="y", colors=C_PURPLE)

    ax1.set_xlim(0.62, 2.08)
    ax1.set_ylim(-2.5, 48.0)
    ax1.set_xlabel("Real-Time Network Curtailment (% of AC Avail.)")
    ax1.set_ylabel("Voltage Violation Probability VVP (%)")
    ax1.set_title("(a) Forecast-Recourse Risk–Curtailment Pareto")
    ax1.grid(True)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, fontsize=6.2)

    tr33 = np.array(soc_traces["IEEE-33"]).reshape(365, 24)
    days = np.arange(1, 366)
    d_max = np.max(tr33, axis=1)
    d_min = np.min(tr33, axis=1)
    sm_max = pd.Series(d_max).rolling(7, center=True, min_periods=1).mean().to_numpy()
    sm_min = pd.Series(d_min).rolling(7, center=True, min_periods=1).mean().to_numpy()
    ax2.fill_between(days, sm_min, sm_max, color=C_BLUE, alpha=0.22, label="Daily SOC Band (7-d avg)")
    ax2.plot(days, sm_max, color=C_BLUE, lw=1.15, label="Daily Peak SOC (%)")
    ax2.plot(days, sm_min, color=C_NAVY, lw=1.0, ls="--", label="Daily Min SOC (%)")
    ax2.axhline(90.0, color=C_RED, lw=0.75, ls=":")
    ax2.axhline(10.0, color=C_RED, lw=0.75, ls=":")

    lines = ["8,760-h Exact AC-PF Audit:"]
    for _, r in df_8.iterrows():
        lines.append(f"{r['Feeder']}: {int(r['viol_hours_8760'])}/8760 viol, EFC={r['efc_8760_yr']:.0f}/yr ({r['rev_diff_pct']:+.1f}%)")
    ax2.text(
        0.03, 0.14, "\n".join(lines), transform=ax2.transAxes, fontsize=6.3,
        bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor="#bbbbbb", alpha=0.95),
    )
    ax2.set_xlabel("Day of Year (8,760-Hour Continuous Simulation)")
    ax2.set_ylabel("Fleet-Average BESS SOC (%)")
    ax2.set_ylim(0, 114)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.set_xlim(1, 365)
    ax2.set_title("(b) 8,760-h Continuous-SOC Verification")
    ax2.grid(True)
    ax2.legend(loc="upper right", ncol=2, frameon=True, fontsize=6.0, columnspacing=0.8)

    fig.tight_layout(w_pad=1.6)
    _save(fig, "fig5_stochastic_pareto_and_8760h")


def make_fig6_capex_and_ofat():
    df_c = pd.read_csv(os.path.join(RES_DIR, "tab7b_capex_sweep_3feeders.csv"))
    df_o = pd.read_csv(os.path.join(RES_DIR, "tab7_ofat_sensitivity.csv"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.0), gridspec_kw={"width_ratios": [1.0, 1.25]})

    # Panel (a): Multi-feeder BESS Capex Phase Diagram: Rule-vs-Rule Gain (%) & Voluntary Green BESS Share
    styles = [("IEEE-33", C_BLUE, "o", "-"), ("IEEE-69", C_RED, "s", "--"), ("Oberrhein-108", C_GREEN, "^", "-.")]
    ax1.axhline(0.0, color="#222222", lw=0.8, ls=":")
    ax1.axvspan(1.05, 1.52, color="#f2f7fc", alpha=0.85)
    ax1.text(1.28, 0.04, "Binding-Mandate\nRegime", transform=ax1.get_xaxis_transform(), ha="center", va="bottom", fontsize=6.8, color=C_NAVY, style="italic")
    ax1.text(0.76, 0.04, "Arbitrage\nRegime", transform=ax1.get_xaxis_transform(), ha="center", va="bottom", fontsize=6.8, color="#8b4513", style="italic")

    for fk, col, mk, ls in styles:
        s = df_c[df_c["Feeder"] == fk].sort_values("Capex_CNY_Wh")
        gain_pct = s["MandZ_minus_MandU_M"] / s["MandU_Comb_M"] * 100.0
        ax1.plot(s["Capex_CNY_Wh"], gain_pct, color=col, marker=mk, ls=ls, lw=1.45, ms=4.2, label=fk)

    ax1.set_xlabel("All-In 2-h BESS Turnkey Capex (CNY/Wh)")
    ax1.set_ylabel("Rule-vs.-Rule Combined NPV Gain (%)")
    ax1.set_title("(a) Policy Phase Transition Across 3 Feeders")
    ax1.set_xlim(0.48, 1.54)
    ax1.set_ylim(-5.8, 9.2)
    ax1.grid(True)
    ax1.legend(loc="upper left", frameon=True, fontsize=6.8, title="Zonal − Unif. Mandate", title_fontsize=6.5)

    # Panel (b): OFAT Sensitivity Horizontal Bar Chart (IEEE-33 & IEEE-69, Binding 1.30 CNY/Wh)
    s33 = df_o[df_o["Feeder"] == "IEEE-33"].copy()
    s69 = df_o[df_o["Feeder"] == "IEEE-69"].copy()
    short_lbl = {
        "Baseline (Uniform Retail, 1.30, DC/AC=1.2, 2h, 6%, 5%)": "Baseline (Uniform, 1.30)",
        "Tariff: Zone-Differentiated Retail":                     "Zone-Diff. Retail Tariff",
        "Valuation: Wholesale-Only (Zero Retail Transfer)":       "Wholesale-Only (1.30)",
        "Valuation: Wholesale-Only at Low Capex (0.80)":          "Wholesale-Only (0.80)",
        "Inverter Sizing: DC/AC = 1.00":                          "DC/AC = 1.00",
        "Inverter Sizing: DC/AC = 1.30":                          "DC/AC = 1.30",
        "BESS Duration: 1 h (1C)":                                "BESS 1 h (1C)",
        "BESS Duration: 4 h (0.25C)":                             "BESS 4 h (0.25C)",
        "Discount Rate (WACC): 4%":                               "WACC = 4%",
        "Discount Rate (WACC): 8%":                               "WACC = 8%",
        "Per-Site Curtailment Cap: 2%":                           "Curtailment Cap 2%",
        "Per-Site Curtailment Cap: 10%":                          "Curtailment Cap 10%",
        "Midday Export Tariff: 0.15 CNY/kWh":                     "Export = 0.15 CNY/kWh",
        "Midday Export Tariff: 0.40 CNY/kWh":                     "Export = 0.40 CNY/kWh",
    }
    keep_keys = [
        "Baseline (Uniform Retail, 1.30, DC/AC=1.2, 2h, 6%, 5%)",
        "Tariff: Zone-Differentiated Retail",
        "Valuation: Wholesale-Only (Zero Retail Transfer)",
        "Inverter Sizing: DC/AC = 1.00",
        "BESS Duration: 1 h (1C)",
        "BESS Duration: 4 h (0.25C)",
        "Discount Rate (WACC): 4%",
        "Discount Rate (WACC): 8%",
        "Per-Site Curtailment Cap: 2%",
        "Midday Export Tariff: 0.40 CNY/kWh",
    ]
    s33 = s33.set_index("Case").loc[keep_keys]
    s69 = s69.set_index("Case").loc[keep_keys]
    y = np.arange(len(keep_keys))[::-1]
    h = 0.36
    ax2.axvline(0.0, color="#222222", lw=0.75)
    ax2.barh(y + h / 2, s33["MandZ_minus_MandU_M"], height=h, color=C_BLUE, label="IEEE-33")
    ax2.barh(y - h / 2, s69["MandZ_minus_MandU_M"], height=h, color=C_RED, alpha=0.82, label="IEEE-69")
    ax2.set_yticks(y)
    ax2.set_yticklabels([short_lbl[k] for k in keep_keys], fontsize=7.0)
    ax2.set_xlim(0.0, 0.56)
    ax2.set_xlabel("Rule-vs.-Rule Combined NPV Gain (M CNY)")
    ax2.set_title("(b) OFAT Sensitivity (Binding 1.30 CNY/Wh)")
    ax2.grid(True, axis="x")
    ax2.legend(loc="center right", bbox_to_anchor=(0.99, 0.44), frameon=True, fontsize=6.8, title="Zonal − Unif. Mandate", title_fontsize=6.6)

    fig.tight_layout(w_pad=1.5)
    _save(fig, "fig6_capex_phase_and_ofat_tornado")


def build_all_v6_figures():
    print("Generating all 6 V6 publication figures...", flush=True)
    make_fig1_three_feeder_zones()
    make_fig2_baselines_u0()
    make_fig3_policy_and_telemetry()
    make_fig4_mc300_regret()
    make_fig5_stochastic_and_8760h()
    make_fig6_capex_and_ofat()
    print("All 6 V6 figures generated successfully!", flush=True)


if __name__ == "__main__":
    build_all_v6_figures()
