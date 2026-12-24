"""
Generate 8 clean, uncrowded, two-panel V5 Elsevier EPSR publication figures (300 DPI PNG +
vector PDF) directly from results_v2/v2_summary.json, results_v2/v4_extras.json, and
results_v2/v2_plot_cache.npz.

V5 upgrades:
  - 12 feasible strategies (including Case 1-GF Greenfield Ref., Case 3-Zone, and Case 7-AllControl;
    Case 1 Brownfield documented as infeasible) using Combined Investor-DSO NPV terminology
  - True signed hosting-unlock bars (including negative values below y=0) + net total markers in Fig 4(b)
  - Both 120-h fit and held-out OOS (Days 0-3 trained) local Volt-Var curves in Fig 5(b)
  - Explicit Cached-Schedule Outage Fallback labeling in Fig 6
  - Discrete single-phase EU-LV with both neutral-capped SymPCS (1.5*I_leg and 2.5*I_leg) in Fig 7
  - Combined Investor-DSO NPV phase diagram and 2D surface in Fig 8
"""

import json
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plotting_style import PALETTE, configure_style
from network_model import build_ieee33_testbed, ZONE_BUSES_1IDX
from economics import zone_retail_tariffs_24h, default_export_tariff

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_DIR = os.path.join(ROOT, "results_v2")
FIG_DIR = os.path.join(ROOT, "figures", "v2")


def _setup_v2_rc():
    configure_style("en")
    plt.rcParams.update({
        "font.size": 10.5,
        "axes.titlesize": 11.5,
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.6,
        "ytick.labelsize": 9.6,
        "legend.fontsize": 9.0,
        "lines.linewidth": 2.0,
    })


def _save(fig, stem: str) -> None:
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIG_DIR, f"{stem}.png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(FIG_DIR, f"{stem}.pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {stem}.{{png,pdf}}")


def plot_fig1_testbed_and_profiles(d: dict) -> None:
    """Fig 1: (a) IEEE 33-bus topology & zones; (b) Diurnal PV, load & TOU tariff profiles."""
    tb = build_ieee33_testbed()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.5), gridspec_kw={"width_ratios": [1.22, 1.0]})

    coords = {1: (0.0, 0.0)}
    for b in range(2, 19):
        coords[b] = (float(b - 1), 0.0)
    for k, b in enumerate(range(19, 23), start=1):
        coords[b] = (1.0 + 0.9 * k, 2.2)
    for k, b in enumerate(range(23, 26), start=1):
        coords[b] = (2.0 + 1.1 * k, -2.0)
    for k, b in enumerate(range(26, 34), start=1):
        coords[b] = (5.0 + 1.15 * k, -3.5)

    ax1.add_patch(mpatches.FancyBboxPatch((0.5, -2.7), 5.3, 5.6, boxstyle="round,pad=0.25",
                                          fc="#E8F8F5", ec=PALETTE["green"], lw=1.2, ls="--", zorder=0))
    ax1.add_patch(mpatches.FancyBboxPatch((4.6, -4.3), 9.6, 5.1, boxstyle="round,pad=0.25",
                                          fc="#FEF9E7", ec=PALETTE["yellow"], lw=1.2, ls="--", zorder=0))
    ax1.add_patch(mpatches.FancyBboxPatch((10.6, -0.9), 6.9, 1.9, boxstyle="round,pad=0.25",
                                          fc="#FDEDEC", ec=PALETTE["red_strong"], lw=1.2, ls="--", zorder=0))

    for _, row in tb.net.line.iterrows():
        if not row["in_service"]:
            continue
        fb, tb_b = int(row["from_bus"]) + 1, int(row["to_bus"]) + 1
        x1, y1 = coords[fb]
        x2, y2 = coords[tb_b]
        ax1.plot([x1, x2], [y1, y2], color="#5D6D7E", lw=1.6, zorder=1)

    z_colors = {}
    for b in ZONE_BUSES_1IDX["Zone1"]: z_colors[b] = PALETTE["green"]
    for b in ZONE_BUSES_1IDX["Zone2"]: z_colors[b] = PALETTE["yellow"]
    for b in ZONE_BUSES_1IDX["Zone3"]: z_colors[b] = PALETTE["red_strong"]
    cand_set = set(tb.candidate_pv_buses_1idx)

    for b, (x, y) in coords.items():
        if b == 1:
            ax1.scatter(x, y, s=130, marker="s", fc=PALETTE["navy"], ec="black", lw=1.2, zorder=4)
            ax1.text(x, y - 0.65, "Sub\n(Bus 1)", ha="center", va="top", fontsize=8.5, fontweight="bold")
        else:
            is_pv = b in cand_set
            ax1.scatter(x, y, s=85 if is_pv else 42, marker="^" if is_pv else "o",
                        fc=z_colors[b], ec="black" if is_pv else "#444", lw=1.0 if is_pv else 0.5, zorder=3)
            if b in (4, 18, 21, 25, 29, 32, 33, 12, 14):
                dy = 0.42 if y >= 0 else -0.52
                ax1.text(x, y + dy, f"{b}", ha="center", va="center", fontsize=8.0, fontweight="bold" if is_pv else "normal")

    ax1.text(3.1, 3.00, "Zone 1: Green (Firm)", color="#117864", fontsize=9.1, fontweight="bold", ha="center")
    ax1.text(9.8, -4.46, "Zone 2: Yellow (Volt-Var + DOE + Opt. BESS)", color="#9A7D0A", fontsize=9.0, fontweight="bold", ha="center")
    ax1.text(14.1, 0.82, "Zone 3: Red (Q + DOE + BESS)", color="#922B21", fontsize=9.1, fontweight="bold", ha="center")

    leg_h = [
        plt.Line2D([0], [0], marker="^", color="w", markerfacecolor="#777", markeredgecolor="k", ms=8, label="Candidate PV bus (13)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#777", markeredgecolor="#444", ms=6, label="Load-only bus"),
    ]
    ax1.legend(handles=leg_h, loc="upper right", frameon=True, framealpha=0.92)
    ax1.set_xlim(-1.0, 18.0)
    ax1.set_ylim(-5.0, 3.55)
    ax1.axis("off")
    ax1.set_title("(a) IEEE 33-bus radial feeder & Green/Yellow/Red zones")

    hrs = np.arange(24)
    pv_sun = tb.pv_profile_pu[96:120]
    pv_sum = tb.pv_profile_pu[24:48]
    zt = zone_retail_tariffs_24h()
    exp_t = default_export_tariff(0.25)

    ax2.plot(hrs, pv_sun, color=PALETTE["red_strong"], lw=2.2, label="PV (Clear-sky peak)")
    ax2.plot(hrs, pv_sum, color=PALETTE["orange"], lw=1.8, ls="--", label="PV (Summer typ.)")
    ax2.plot(hrs, tb.p_load_mw[96:120, tb.zone_idx_map["Zone1"]].sum(axis=1) / tb.p_load_mw[:, tb.zone_idx_map["Zone1"]].sum(axis=1).max(),
             color=PALETTE["green"], lw=1.8, label="Zone 1 Load (p.u.)")
    ax2.plot(hrs, tb.p_load_mw[96:120, tb.zone_idx_map["Zone3"]].sum(axis=1) / tb.p_load_mw[:, tb.zone_idx_map["Zone3"]].sum(axis=1).max(),
             color=PALETTE["blue"], lw=1.8, ls="-.", label="Zone 3 Load (p.u.)")
    ax2.set_xlabel("Hour of Day (h)")
    ax2.set_ylabel("Normalized Power (p.u.)")
    ax2.set_xlim(0, 23)
    ax2.set_ylim(0, 1.15)

    ax2r = ax2.twinx()
    ax2r.spines["top"].set_visible(False)
    ax2r.step(hrs, zt["Zone1"], where="mid", color=PALETTE["navy"], lw=1.6, ls=":", label="Z1 Retail TOU")
    ax2r.step(hrs, exp_t, where="mid", color=PALETTE["purple"], lw=1.8, ls=":", label="Surplus Export (0.25/0.30)")
    ax2r.set_ylabel("Electricity Tariff (CNY/kWh)", color=PALETTE["navy"])
    ax2r.set_ylim(0, 1.25)

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", ncol=2, fontsize=8.2, frameon=True, framealpha=0.92)
    ax2.set_title("(b) Representative diurnal profiles & post-Doc. 136 tariffs")

    fig.tight_layout(w_pad=2.0)
    _save(fig, "fig1_testbed_and_profiles")


def plot_fig2_solver_benchmark(d: dict) -> None:
    """Fig 2: (a) Convergence ablation (LCLDF vs Batched Z-bus BFS, 1e-10 ref); (b) 4-feeder runtime scaling."""
    curves = d["study1_solver"]["conv_curves"]
    brows = d["study1_solver"]["benchmark_rows"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.4))

    f_styles = [
        ("IEEE 33-bus", PALETTE["blue"], "o"),
        ("IEEE 69-bus", PALETTE["red_strong"], "s"),
        ("Kerber 115-bus", PALETTE["green"], "^"),
        ("IEEE EU-LV 906-bus", PALETTE["purple"], "D"),
    ]
    for fname, col, mk in f_styles:
        lc = curves[fname]["lcldf"]
        ks = [x["k"] for x in lc]
        errs = [max(x["max_err"], 1e-12) for x in lc]
        ax1.semilogy(ks, errs, color=col, marker=mk, ms=6.5, lw=2.0, label=f"LCLDF: {fname}")

    for fname, col in [("IEEE 33-bus", PALETTE["blue"]), ("IEEE EU-LV 906-bus", PALETTE["purple"])]:
        zb = curves[fname]["zbus_bfs"]
        ax1.semilogy([x["k"] for x in zb], [max(x["max_err"], 1e-12) for x in zb],
                     color=col, ls="--", marker="x", ms=6, lw=1.4, alpha=0.75, label=f"Batched BFS: {fname}")

    ax1.axhline(1e-5, color="#555", ls=":", lw=1.2)
    ax1.text(7.9, 3.8e-6, "$10^{-5}$ p.u. target", fontsize=8.5, color="#444", ha="right")
    ax1.set_xlabel("Fixed-Point Iteration Count $K$")
    ax1.set_ylabel("Max Voltage Error vs. NR (p.u.)")
    ax1.set_xlim(-0.2, 8.3)
    ax1.set_ylim(2e-12, 6e-2)
    ax1.legend(loc="upper right", ncol=1, fontsize=7.8, frameon=True, framealpha=0.92)
    ax1.set_title("(a) Convergence against $10^{-10}$ p.u. Newton-Raphson")

    feeders = ["IEEE 33-bus", "IEEE 69-bus", "Kerber 115-bus", "IEEE EU-LV 906-bus"]
    short_f = ["IEEE 33\n(M=500)", "IEEE 69\n(M=500)", "Kerber 115\n(M=200)", "EU-LV 906\n(M=100)"]
    methods = [
        ("LCLDF (K=3)", PALETTE["red_strong"]),
        ("Batched Z-bus BFS (K=6)", PALETTE["blue"]),
        ("Looped Complex BFS", PALETTE["yellow"]),
        ("Raw Sparse NR (1e-12)", PALETTE["gray"]),
    ]
    x = np.arange(len(feeders))
    w = 0.19
    for idx, (m_key, col) in enumerate(methods):
        vals = []
        for f in feeders:
            hit = [r["Batch_ms"] for r in brows if r["Feeder"] == f and r["Method"] == m_key]
            vals.append(hit[0] if hit else np.nan)
        lbl = "Raw Sparse NR" if "Raw Sparse NR" in m_key else m_key
        bars = ax2.bar(x + (idx - 1.5) * w, vals, width=w, color=col, edgecolor="black", lw=0.6, label=lbl)
        if idx in (0, 1):
            for b_i, v in zip(bars, vals):
                ax2.text(b_i.get_x() + b_i.get_width() / 2, v * 1.15, f"{v:.1f}", ha="center", va="bottom", fontsize=7.8)

    ax2.set_yscale("log")
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_f)
    ax2.set_ylabel("Batch Wall-Clock Runtime (ms)")
    ax2.set_ylim(0.5, 4e4)
    ax2.legend(loc="upper left", ncol=2, fontsize=8.4, frameon=True, framealpha=0.92)
    ax2.set_title("(b) Matched-tolerance runtime scaling across 4 feeders")

    fig.tight_layout(w_pad=2.2)
    _save(fig, "fig2_solver_convergence_4feeders")


def _short_case_label(cname: str, compact: bool = False) -> str:
    if "Case 1-GF" in cname:
        return "C1-GF" if compact else "C1-GF\nGreenf."
    if "Case 2a-CatB" in cname:
        return "C2a\nCatB"
    if "Case 2a-Tuned" in cname:
        return "C2a\nTuned"
    if "Case 2b" in cname:
        return "C2b" if compact else "C2b\nCoordQ"
    if "Case 3-Zone" in cname:
        return "C3-Z" if compact else "C3-Z\nY+R"
    if "Case 3 (" in cname:
        return "C3" if compact else "C3\nDOE"
    if "Case 4" in cname:
        return "C4" if compact else "C4\nUnifB"
    if "Case 5-Local" in cname:
        return "C5\nLoc" if compact else "C5\nLocal"
    if "Case 5 (" in cname:
        return "C5\nRed" if compact else "C5\nRedB"
    if "Case 7-AllControl" in cname:
        return "C7-All" if compact else "C7-All\nCtrl"
    if "Case 7 (" in cname:
        return "C7\nY+R" if compact else "C7\nY+R B"
    if "Case 6" in cname:
        return "C6\nOpt" if compact else "C6\nUnrest"
    return cname[:10]


def plot_fig3_ieee33_strategies(d: dict, v4: dict) -> None:
    """Fig 3: (a) IEEE 33-bus Hosted PV & BESS across 12 feasible strategies; (b) Combined NPV vs Losses."""
    rows = [r for r in d["study3_ieee33"]["rows"] if r.get("Feasible", True)]
    labels = [_short_case_label(r["Case"], compact=False) for r in rows]
    x = np.arange(len(rows))
    z1 = np.array([r["Z1_PV_MW"] for r in rows])
    z2 = np.array([r["Z2_PV_MW"] for r in rows])
    z3 = np.array([r["Z3_PV_MW"] for r in rows])
    bess = np.array([r["BESS_Total_MWh"] for r in rows])
    snpv = np.array([r["Social_NPV_MCNY"] for r in rows])
    loss = np.array([r["Loss_MWh"] for r in rows])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.8))

    ax1.bar(x, z1, width=0.56, color=PALETTE["green"], ec="black", lw=0.6, label="Zone 1 PV (Green)")
    ax1.bar(x, z2, width=0.56, bottom=z1, color=PALETTE["yellow"], ec="black", lw=0.6, label="Zone 2 PV (Yellow)")
    ax1.bar(x, z3, width=0.56, bottom=z1 + z2, color=PALETTE["red_strong"], ec="black", lw=0.6, label="Zone 3 PV (Red)")
    for xi, tot in zip(x, z1 + z2 + z3):
        ax1.text(xi, tot + 0.14, f"{tot:.2f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.2)
    ax1.set_ylabel("Installed PV Capacity (MW)")
    ax1.set_ylim(0, 9.8)

    ax1r = ax1.twinx()
    ax1r.spines["top"].set_visible(False)
    ax1r.plot(x, bess, color=PALETTE["navy"], marker="D", ms=5.5, lw=2.0, label="Installed BESS (MWh)")
    for xi, bv in zip(x, bess):
        if bv > 0.05:
            dy_b = -0.68 if bv > 4.5 else 0.40
            ax1r.text(xi, bv + dy_b, f"{bv:.2f}", ha="center", va="bottom" if dy_b > 0 else "top",
                      fontsize=7.3, color=PALETTE["navy"],
                      bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.85))
    ax1r.set_ylabel("Installed BESS Energy (MWh)", color=PALETTE["navy"])
    ax1r.set_ylim(0, max(10.2, float(bess.max()) * 1.32))

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", ncol=2, fontsize=7.7, frameon=True, framealpha=0.92)
    ax1.set_title("(a) IEEE 33-bus PV & BESS (12 feasible; C1 brownfield infeas.)")

    cols = [
        PALETTE["gray"], "#E67E22", "#D35400", PALETTE["teal"], PALETTE["blue"], "#2980B9",
        PALETTE["purple"], PALETTE["red_strong"], "#E74C3C", "#1E8449", "#148F77", PALETTE["navy"],
    ]
    mks = ["o", "v", "^", "s", "P", "d", "X", "p", "h", "*", "H", "D"]
    # Order: C1-GF, C2a-CatB, C2a-Tuned, C2b, C3, C3-Z, C4, C5, C5-Loc, C7, C7-All, C6
    offsets = [
        (8, -2), (-46, -15), (-56, -4), (-64, 5), (-50, -14), (8, 3),
        (8, 3), (-52, 5), (-48, 8), (9, -4), (-56, -12), (8, 4),
    ]
    for xi, (r, col, mk, (dx, dy)) in enumerate(zip(rows, cols, mks, offsets)):
        sz = 185 if mk == "*" else 80
        ax2.scatter(loss[xi], snpv[xi], s=sz, color=col, marker=mk, ec="black", lw=0.8, zorder=4)
        short_lbl = labels[xi].replace("\n", " ")
        ax2.annotate(short_lbl, (loss[xi], snpv[xi]), xytext=(dx, dy), textcoords="offset points",
                     fontsize=7.6, fontweight="bold" if xi in (5, 7, 9, 10, 11) else "normal",
                     bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.78))

    ax2.set_xlabel("Annual Network Active Losses (MWh/yr)")
    ax2.set_ylabel("Combined Investor–DSO NPV (M CNY)")
    ax2.set_xlim(min(loss) - 28, max(loss) + 46)
    ax2.set_ylim(min(snpv) - 1.3, max(snpv) + 1.4)
    ax2.set_title("(b) IEEE 33-bus Combined NPV vs. annual losses trade-off")

    fig.tight_layout(w_pad=2.2)
    _save(fig, "fig3_ieee33_strategy_comparison")


def plot_fig4_ieee69_and_marginal_bess(d: dict, v4: dict) -> None:
    """Fig 4: (a) MATPOWER IEEE 69-bus 12-strategy PV & Combined NPV; (b) Signed one-zone BESS counterfactuals."""
    rows69 = [r for r in d["study3_ieee69"]["rows"] if r.get("Feasible", True)]
    mb33 = d["study3_ieee33"]["marginal_bess"]
    mb69 = d["study3_ieee69"]["marginal_bess"]
    labels = [_short_case_label(r["Case"], compact=True) for r in rows69]
    x = np.arange(len(rows69))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.8))

    pv69 = np.array([r["PV_Total_MW"] for r in rows69])
    snpv69 = np.array([r["Social_NPV_MCNY"] for r in rows69])
    bars = ax1.bar(x, pv69, width=0.55, color=PALETTE["teal"], alpha=0.85, ec="black", lw=0.7, label="Installed PV (MW)")
    for idx_b, r in enumerate(rows69):
        if "Case 3-Zone" in r["Case"]:
            bars[idx_b].set_facecolor("#2980B9")
        elif "Case 5 (" in r["Case"]:
            bars[idx_b].set_facecolor(PALETTE["red_strong"])
        elif "Case 7 (" in r["Case"]:
            bars[idx_b].set_facecolor("#1E8449")
        elif "Case 7-AllControl" in r["Case"]:
            bars[idx_b].set_facecolor("#148F77")
        elif "Case 6" in r["Case"]:
            bars[idx_b].set_facecolor(PALETTE["navy"])
    for xi, v in zip(x, pv69):
        ax1.text(xi, v + 0.12, f"{v:.2f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.2)
    ax1.set_ylabel("Installed PV Capacity (MW)")
    ax1.set_ylim(0, 9.5)

    ax1r = ax1.twinx()
    ax1r.spines["top"].set_visible(False)
    ax1r.plot(x, snpv69, color=PALETTE["navy"], marker="s", ms=5.3, lw=2.0, label="Combined NPV (M CNY)")
    ax1r.set_ylabel("Combined Investor–DSO NPV (M CNY)", color=PALETTE["navy"])
    ax1r.set_ylim(min(snpv69) - 2.4, max(snpv69) + 2.6)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.9, frameon=True, framealpha=0.92)
    ax1.set_title("(a) IEEE 69-bus validation: PV & Combined NPV (12 feasible)")

    # Panel (b): TRUE SIGNED components (arbitrage >= 0, grid-hosting positive OR negative) + net total marker
    zones = ["33-bus\nZ1 (Green)", "33-bus\nZ2 (Yellow)", "33-bus\nZ3 (Red)",
             "69-bus\nZ1 (Green)", "69-bus\nZ2 (Yellow)", "69-bus\nZ3 (Red)"]
    all_mb = mb33 + mb69
    tot_arr = np.array([m["Total_F_Saving_kCNY_yr"] for m in all_mb])
    arb_raw = np.array([m["Arbitrage_Share_kCNY_yr"] for m in all_mb])
    host_raw = np.array([m["Hosting_Unlock_kCNY_yr"] for m in all_mb])
    dpv_arr = np.array([m["PV_Unlocked_MW"] for m in all_mb])
    host_pos = np.maximum(host_raw, 0.0)
    host_neg = np.minimum(host_raw, 0.0)
    xm = np.arange(len(zones))

    ax2.bar(xm, arb_raw, width=0.52, color=PALETTE["blue"], ec="black", lw=0.7, label="TOU Arbitrage Share")
    ax2.bar(xm, host_pos, width=0.52, bottom=arb_raw, color=PALETTE["red_strong"], ec="black", lw=0.7,
            label="Grid-Hosting Unlock (>0)")
    ax2.bar(xm, host_neg, width=0.52, bottom=0.0, color="#F5B7B1", ec=PALETTE["red_strong"], lw=0.9,
            hatch="///", label="Grid-Hosting Offset (<0)")
    ax2.scatter(xm, tot_arr, marker="D", s=46, color="black", zorder=6, label="Net Total $\\Delta F$")
    ax2.axhline(0.0, color="black", lw=0.9, zorder=2)
    ax2.axvline(2.5, color="#555", ls="--", lw=1.2)

    top_pos = np.maximum(arb_raw + host_pos, tot_arr)
    for xi, (tot, hval, dpv, tp) in enumerate(zip(tot_arr, host_raw, dpv_arr, top_pos)):
        lbl_top = f"{tot:.0f}\n(+{dpv:.2f} MW)" if dpv > 0.05 else f"{tot:.0f}"
        ax2.text(xi, tp + 8, lbl_top, ha="center", va="bottom", fontsize=7.8, fontweight="bold")
        if hval < -1.0:
            ax2.text(xi, hval - 8, f"{hval:.0f}", ha="center", va="top", fontsize=7.6,
                     fontweight="bold", color="#922B21")

    y_lo = min(-25.0, float(host_neg.min()) * 1.45 - 22.0) if float(host_neg.min()) < -1.0 else 0.0
    y_hi = max(float(top_pos.max()), float(tot_arr.max())) * 1.32
    ax2.set_xticks(xm)
    ax2.set_xticklabels(zones, fontsize=8.2)
    ax2.set_ylabel("Annual Cost Reduction $\\Delta F$ (kCNY/yr)")
    ax2.set_ylim(y_lo, y_hi)
    ax2.legend(loc="upper right", ncol=2, fontsize=7.5, frameon=True, framealpha=0.92)
    ax2.set_title("(b) Signed one-zone BESS counterfactuals (non-additive)")

    fig.tight_layout(w_pad=2.2)
    _save(fig, "fig4_ieee69_and_marginal_bess")


def plot_fig5_dispatch_and_local_fit(d: dict, v4: dict, cache) -> None:
    """Fig 5: (a) Clear-sky 24-h Red-Zone dispatch; (b) 120-h fit & held-out OOS local Volt-Var curves."""
    tb33 = build_ieee33_testbed()
    z2_idx = tb33.zone_idx_map["Zone2"]
    z3_idx = tb33.zone_idx_map["Zone3"]
    sl = slice(96, 120)
    hrs = np.arange(24)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.6))

    p_pv_z3 = cache["c5_33_p_pv"][sl, :][:, z3_idx].sum(axis=1)
    p_ch_z3 = cache["c5_33_p_ch"][sl, :][:, z3_idx].sum(axis=1)
    p_dis_z3 = cache["c5_33_p_dis"][sl, :][:, z3_idx].sum(axis=1)
    soc_pct = cache["c5_33_soc"][sl, :][:, z3_idx].sum(axis=1) / max(cache["c5_33_bess_e"][z3_idx].sum(), 1e-6) * 100.0
    b18_idx = tb33.model.bus_to_idx[17]
    v18_c5 = cache["c5_33_vm"][sl, b18_idx]

    ax1.fill_between(hrs, 0, p_pv_z3, color=PALETTE["yellow"], alpha=0.35, label="Red-Zone PV Dispatch")
    ax1.plot(hrs, p_pv_z3, color="#B7950B", lw=1.8)
    ax1.bar(hrs, -p_ch_z3, width=0.65, color=PALETTE["blue"], alpha=0.80, label="BESS Charge (-MW)")
    ax1.bar(hrs, p_dis_z3, width=0.65, color=PALETTE["green"], alpha=0.80, label="BESS Discharge (+MW)")
    ax1.axhline(0, color="black", lw=0.8)
    ax1.set_xlabel("Hour of Clear-Sky Peak Day (h)")
    ax1.set_ylabel("Red-Zone Active Power (MW)")
    ax1.set_xlim(-0.5, 23.5)
    ax1.set_ylim(-1.1, 2.3)

    ax1r = ax1.twinx()
    ax1r.spines["top"].set_visible(False)
    ax1r.plot(hrs, soc_pct, color=PALETTE["purple"], ls="--", lw=2.0, label="Aggregate SOC (%)")
    ax1r.set_ylabel("Red-Zone Aggregate SOC (%)", color=PALETTE["purple"])
    ax1r.set_ylim(0, 105)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", ncol=2, fontsize=8.0, frameon=True, framealpha=0.92)
    ax1.set_title(f"(a) Red-zone clear-sky dispatch (Bus 18 peak = {v18_c5.max():.4f} p.u.)")

    fit = d["study3_ieee33"]["fit_info_c5_local"]
    oos33 = [r for r in v4["audit_b_local_oos"]["rows"] if "33" in r["Feeder"]][0]
    day_t = np.where(tb33.pv_profile_pu > 0.05)[0]
    y_buses = [i for i in z2_idx if tb33.target_pv_mw[i] > 1e-6]
    r_buses = [i for i in z3_idx if tb33.target_pv_mw[i] > 1e-6]
    if "c5_33_pv_cap" in cache:
        c5_row_caps = cache["c5_33_pv_cap"]
    else:
        c5_row_caps = np.max(cache["c5_33_p_pv"] / np.maximum(tb33.pv_profile_pu[:, None], 1e-6), axis=0)

    def _norm_scatter(buses):
        u_o = cache["c5_33_vm"][np.ix_(day_t, buses)].ravel()
        q_o = cache["c5_33_q_pv"][np.ix_(day_t, buses)].ravel()
        p_o = cache["c5_33_p_pv"][np.ix_(day_t, buses)].ravel()
        s_o = np.broadcast_to(1.10 * c5_row_caps[buses][None, :], (len(day_t), len(buses))).ravel()
        q_a = np.minimum(0.44 * s_o, np.sqrt(np.maximum(s_o ** 2 - p_o ** 2, 0.0)))
        return u_o, np.where(q_a > 1e-5, q_o / q_a, 0.0)

    uy, qny = _norm_scatter(y_buses)
    ur, qnr = _norm_scatter(r_buses)
    ax2.scatter(uy, qny, s=15, alpha=0.38, color=PALETTE["blue"], label="Central QP Yellow $(U, Q/Q_{\\mathrm{avail}})$")
    ax2.scatter(ur, qnr, s=17, alpha=0.38, color=PALETTE["orange"], marker="^", label="Central QP Red $(U, Q/Q_{\\mathrm{avail}})$")

    u_grid = np.linspace(0.99, 1.075, 200)
    q_catb = -np.clip((u_grid - 1.02) / (1.08 - 1.02), 0.0, 1.0)
    q_fity = -np.clip((u_grid - fit["v3_yellow"]) / max(fit["v4_yellow"] - fit["v3_yellow"], 1e-4), 0.0, 1.0)
    q_fitr = -np.clip((u_grid - fit["v3_red"]) / max(fit["v4_red"] - fit["v3_red"], 1e-4), 0.0, 1.0)
    q_oosy = -np.clip((u_grid - oos33["Yellow_V3"]) / max(oos33["Yellow_V4"] - oos33["Yellow_V3"], 1e-4), 0.0, 1.0)
    q_oosr = -np.clip((u_grid - oos33["Red_V3"]) / max(oos33["Red_V4"] - oos33["Red_V3"], 1e-4), 0.0, 1.0)

    ax2.plot(u_grid, q_catb, color=PALETTE["gray"], ls=":", lw=1.6, label="IEEE 1547 Cat B ($V_3$=1.02)")
    ax2.plot(u_grid, q_fity, color=PALETTE["blue"], lw=2.2,
             label=f"120-h Fit Yellow ({fit['v3_yellow']:.3f}, {fit['v4_yellow']:.3f})")
    ax2.plot(u_grid, q_oosy, color=PALETTE["teal"], lw=1.8, ls="-.",
             label=f"OOS Days 0-3 Yellow ({oos33['Yellow_V3']:.3f}, {oos33['Yellow_V4']:.3f})")
    ax2.plot(u_grid, q_fitr, color=PALETTE["red_strong"], lw=2.2, ls="--",
             label=f"120-h Fit Red ({fit['v3_red']:.3f}, {fit['v4_red']:.3f})")
    ax2.plot(u_grid, q_oosr, color=PALETTE["purple"], lw=1.7, ls=":",
             label=f"OOS Days 0-3 Red ({oos33['Red_V3']:.3f}, {oos33['Red_V4']:.3f})")
    ax2.axvline(1.070, color="#C0392B", ls="--", lw=1.0, alpha=0.7)
    ax2.set_xlabel("Local Bus Voltage Magnitude $U$ (p.u.)")
    ax2.set_ylabel("Normalized Reactive Injection $Q / Q_{\\mathrm{avail}}$")
    ax2.set_xlim(0.995, 1.074)
    ax2.set_ylim(-1.10, 0.22)
    ax2.legend(loc="lower left", fontsize=7.2, frameon=True, framealpha=0.92)
    ax2.set_title("(b) 120-h fit vs. held-out OOS local Volt-Var curves")

    fig.tight_layout(w_pad=2.2)
    _save(fig, "fig5_dispatch_and_local_fit")


def plot_fig6_stochastic_24h(d: dict, cache) -> None:
    """Fig 6: (a) 24-h trajectory peak-voltage CDF (OL vs Cached-Schedule Fallback vs CL); (b) Buffer Pareto."""
    srows = d["study4_stochastic"]["rows"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.5))

    def _ecdf(arr):
        s = np.sort(arr)
        y = np.arange(1, len(s) + 1) / len(s) * 100.0
        return s, y

    r004 = [r for r in srows if abs(r["Buffer_pu"] - 0.004) < 1e-6][0]
    for arr, col, ls, lbl in [
        (cache["stoch_ol_000"], PALETTE["red_strong"], "--", "Open-Loop Outage ($\\Delta U$=0.000)"),
        (cache["stoch_ol_004"], PALETTE["orange"], "-", "Open-Loop Outage ($\\Delta U$=0.004)"),
        (cache["stoch_fb_004"], PALETTE["blue"], "-.", f"Cached-Sched. Fallback (0/1k, {r004['Fallback_Curt_pct']:.2f}% curt.)"),
        (cache["stoch_cl_004"], PALETTE["green"], "-", f"Closed-Loop (0/1k, {r004['Extra_Curt_pct']:.3f}% curt.)"),
    ]:
        xs, ys = _ecdf(arr)
        ax1.plot(xs, ys, color=col, ls=ls, lw=2.1, label=lbl)

    ax1.axvline(1.070, color="black", ls=":", lw=1.5, label="GB/T 12325 Limit (1.070 p.u.)")
    ax1.set_xlabel("24-h Trajectory Peak Feeder Voltage (p.u.)")
    ax1.set_ylabel("Cumulative Probability (%)")
    ax1.set_xlim(1.048, 1.086)
    ax1.set_ylim(0, 102)
    ax1.legend(loc="lower right", fontsize=7.8, frameon=True, framealpha=0.92)
    ax1.set_title("(a) Empirical CDF across 1,000 synthetic 24-h AR(1) trajectories")

    bufs = np.array([r["Buffer_pu"] * 1000.0 for r in srows])
    ol_vvp = np.array([r["OL_VVP_pct"] for r in srows])
    fb_vvp = np.array([r["Fallback_VVP_pct"] for r in srows])
    cl_act = np.array([r["CL_Act_Rate_pct"] for r in srows])
    cvar = np.array([r["OL_CVaR95_pu"] * 1000.0 for r in srows])

    ax2.plot(bufs, ol_vvp, color=PALETTE["red_strong"], marker="o", ms=6.5, lw=2.1, label="Open-Loop Outage VVP (%)")
    ax2.plot(bufs, fb_vvp, color=PALETTE["blue"], marker="s", ms=6.5, lw=2.1, label="Cached-Sched. Fallback VVP (%)")
    ax2.plot(bufs, cl_act, color=PALETTE["green"], marker="^", ms=6.5, lw=2.1, ls="--", label="Closed-Loop Activation Rate (%)")
    ax2.set_xlabel("Planning Voltage Buffer $\\Delta U_{\\mathrm{buf}}$ ($\\times 10^{-3}$ p.u.)")
    ax2.set_ylabel("Trajectory Rate (%)")
    ax2.set_ylim(-2, max(max(ol_vvp), max(cl_act)) * 1.18)

    ax2r = ax2.twinx()
    ax2r.spines["top"].set_visible(False)
    ax2r.plot(bufs, cvar, color=PALETTE["purple"], marker="D", ms=6.0, lw=1.9, ls=":", label="OL $\\mathrm{CVaR}_{95}$ ($\\times 10^{-3}$ p.u.)")
    ax2r.set_ylabel("Open-Loop $\\mathrm{CVaR}_{95}$ Excess ($\\times 10^{-3}$ p.u.)", color=PALETTE["purple"])
    ax2r.set_ylim(0, max(cvar) * 1.25)

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.9, frameon=True, framealpha=0.92)
    ax2.set_title("(b) Buffer trade-off: outage risk, activation, & $\\mathrm{CVaR}_{95}$")

    fig.tight_layout(w_pad=2.2)
    _save(fig, "fig6_multihour_stochastic_audit")


def plot_fig7_lv_3ph_and_phasors(d: dict) -> None:
    """Fig 7: (a) 416 V Dyn1 LV (discrete 1-ph PV) Max VUF vs skew; (b) Critical Bus 886 phasors (+20%)."""
    lrows = d["study5_lv_3ph"]["rows"]
    snap20 = d["study5_lv_3ph"]["phasor_snapshots"]["skew_20"]
    skews = np.array([r["PV_Skew_pct"] for r in lrows])

    fig = plt.figure(figsize=(12.4, 4.9))
    ax1 = fig.add_subplot(1, 2, 1)
    ax2 = fig.add_subplot(1, 2, 2, projection="polar")

    modes = [
        ("phase_blind", "Phase-Blind Balanced", PALETTE["gray"], "o", "--"),
        ("naive_phA", "Matched P-Only (Q=0)", PALETTE["orange"], "v", "-."),
        ("sym_pcs_15", "Sym. 4-Wire PCS ($I_n\\leq 1.5 I_{\\mathrm{leg}}$)", PALETTE["purple"], "D", "-."),
        ("sym_pcs_vuf", "Sym. 4-Wire PCS ($I_n\\leq 2.5 I_{\\mathrm{leg}}$)", PALETTE["blue"], "s", "-"),
        ("matched_vuf", "Phase-Matched BESS (VUF-SOCP)", PALETTE["green"], "^", "-"),
    ]
    for key, lbl, col, mk, ls in modes:
        vufs = [r[f"{key}_VUF_max"] for r in lrows]
        ax1.plot(skews, vufs, color=col, marker=mk, ms=6.0, ls=ls, lw=2.0, label=lbl)

    ax1.axhline(2.0, color=PALETTE["red_strong"], ls=":", lw=1.6, label="IEC 61000-2-2 Limit (2.0%)")
    ax1.fill_between(skews, 0, 2.0, color="#E8F8F5", alpha=0.35, zorder=0)
    ax1.set_xlabel("Phase-A Rooftop PV Skew Above 33.3% (%)")
    ax1.set_ylabel("Feeder-Wide Maximum VUF (%)")
    ax1.set_xticks(skews)
    ax1.set_xticklabels([f"+{s}%" for s in skews])
    ax1.set_ylim(0, max(r["phase_blind_VUF_max"] for r in lrows) * 1.15)
    ax1.legend(loc="upper left", fontsize=7.9, frameon=True, framealpha=0.92)
    ax1.set_title("(a) 907-bus 416 V Dyn1 LV (discrete 1-ph): Max VUF vs. skew")

    theta_circ = np.linspace(0, 2 * np.pi, 200)
    ax2.plot(theta_circ, np.full_like(theta_circ, 1.00), color="#999", ls=":", lw=1.0, label="1.00 p.u. nominal")
    ax2.plot(theta_circ, np.full_like(theta_circ, 1.07), color=PALETTE["red_strong"], ls="--", lw=1.3, label="1.07 p.u. target")

    p_specs = [
        ("phase_blind", f"Phase-Blind (Bus 886 VUF={snap20['phase_blind']['vuf_pct']:.2f}%)", PALETTE["gray"], "--", "o"),
        ("naive_phA", f"Matched P-Only (Bus 886={snap20['naive_phA']['vuf_pct']:.2f}%)", PALETTE["orange"], "-.", "v"),
        ("matched_vuf", f"Phase-Matched VUF-SOCP (Bus 886={snap20['matched_vuf']['vuf_pct']:.2f}%)", PALETTE["green"], "-", "^"),
    ]
    for key, lbl, col, ls, mk in p_specs:
        s = snap20[key]
        angs = np.deg2rad([s["va_a_deg"], s["va_b_deg"], s["va_c_deg"], s["va_a_deg"]])
        mags = [s["vm_a"], s["vm_b"], s["vm_c"], s["vm_a"]]
        ax2.plot(angs, mags, color=col, ls=ls, marker=mk, ms=6.5, lw=2.0, label=lbl)
        if key in ("phase_blind", "matched_vuf"):
            for ang, mag in zip(angs[:3], mags[:3]):
                ax2.plot([ang, ang], [0.92, mag], color=col, lw=1.2, alpha=0.55)

    s_ref = snap20["phase_blind"]
    ax2.text(np.deg2rad(s_ref["va_a_deg"] - 8), 1.158, "Phase A", fontsize=9.2, fontweight="bold", ha="center", color="#222")
    ax2.text(np.deg2rad(s_ref["va_b_deg"]), 1.158, "Phase B", fontsize=9.2, fontweight="bold", ha="center", color="#222")
    ax2.text(np.deg2rad(s_ref["va_c_deg"]), 1.158, "Phase C", fontsize=9.2, fontweight="bold", ha="center", color="#222")

    ax2.set_ylim(0.92, 1.185)
    ax2.set_yticks([0.95, 1.00, 1.07, 1.14])
    ax2.set_yticklabels(["0.95", "1.00", "1.07", "1.14"], fontsize=8.2)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, -0.32), ncol=2, fontsize=7.8, frameon=True)
    ax2.set_title("(b) Critical Bus 886 phasors & local VUF at +20% skew (Dyn1)", pad=14)

    fig.tight_layout(w_pad=2.5)
    _save(fig, "fig7_lv_threephase_vuf_and_phasors")


def plot_fig8_npv_phase_and_regimes(d: dict) -> None:
    """Fig 8: (a) Combined Investor-DSO NPV across C3/C4/C5/C7/C6 vs BESS capex; (b) Case 7 2D NPV surface."""
    prows = d["study6_economics"]["phase_diagram"]
    grows = d["study6_economics"]["npv_grid"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.7))

    bcs = np.array([r["BESS_Capex_CNY_Wh"] for r in prows])
    s6 = [r["C6_Social_NPV_MCNY"] for r in prows]
    s7 = [r["C7_Social_NPV_MCNY"] for r in prows]
    s5 = [r["C5_Social_NPV_MCNY"] for r in prows]
    s4 = [r["C4_Social_NPV_MCNY"] for r in prows]
    s3 = [r["C3_Social_NPV_MCNY"] for r in prows]

    ax1.plot(bcs, s6, color=PALETTE["navy"], marker="D", ms=6.0, lw=2.2, label="Case 6: Unrestricted Global Opt.")
    ax1.plot(bcs, s7, color="#1E8449", marker="*", ms=9.5, lw=2.3, label="Case 7: Yellow+Red BESS (Green Free)")
    ax1.plot(bcs, s5, color=PALETTE["red_strong"], marker="o", ms=6.0, lw=2.0, ls="-.", label="Case 5: Red-Only BESS (Minimal)")
    ax1.plot(bcs, s4, color=PALETTE["purple"], marker="X", ms=6.0, lw=1.9, ls="--", label="Case 4: Uniform 20%/2h Mandate")
    ax1.plot(bcs, s3, color=PALETTE["teal"], marker="s", ms=5.0, lw=1.6, ls=":", label="Case 3: Zero-BESS DOE")

    ymin = min(min(s4), min(s3)) - 1.0
    ymax = max(s6) + 1.4
    note_y = ymin + 0.44 * (ymax - ymin)
    ax1.annotate(
        "Case 7 exceeds C4 across\n0.65–1.50 CNY/Wh (Archetype A);\nC4 < C3 at 1.50 CNY/Wh"
        if s4[-1] < s3[-1] else
        "Case 7 exceeds C4 across\n0.65–1.50 CNY/Wh (Archetype A)",
        xy=(1.50, s4[-1]), xytext=(1.04, note_y),
        fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.28", fc="#EAFAF1", ec="#1E8449", alpha=0.95),
        arrowprops=dict(arrowstyle="->", color="#1E8449", lw=1.2, connectionstyle="arc3,rad=0.14"),
    )

    ax1.set_xlabel("Turnkey 2-h BESS Capex (CNY/Wh)")
    ax1.set_ylabel("Combined Investor–DSO NPV (M CNY)")
    ax1.set_xlim(0.61, 1.54)
    ax1.set_ylim(ymin, ymax)
    ax1.legend(loc="upper right", fontsize=7.9, frameon=True, framealpha=0.92)
    ax1.set_title("(a) Archetype A storage spectrum: Combined NPV vs. BESS capex")

    bc_vals = sorted(set(r["BESS_CNY_Wh"] for r in grows))
    ep_vals = sorted(set(r["Export_CNY_kWh"] for r in grows))
    mat = np.zeros((len(bc_vals), len(ep_vals)))
    for r in grows:
        i = bc_vals.index(r["BESS_CNY_Wh"])
        j = ep_vals.index(r["Export_CNY_kWh"])
        mat[i, j] = r["C7_Social_NPV_MCNY"]

    im = ax2.imshow(mat, cmap="YlGnBu", aspect="auto", origin="lower")
    for i in range(len(bc_vals)):
        for j in range(len(ep_vals)):
            v = mat[i, j]
            txt_col = "white" if v > (mat.min() + 0.60 * (mat.max() - mat.min())) else "black"
            ax2.text(j, i, f"{v:.2f}", ha="center", va="center", color=txt_col, fontsize=8.8, fontweight="bold")

    ax2.set_xticks(range(len(ep_vals)))
    ax2.set_xticklabels([f"{e:.2f}" for e in ep_vals])
    ax2.set_yticks(range(len(bc_vals)))
    ax2.set_yticklabels([f"{b:.2f}" for b in bc_vals])
    ax2.set_xlabel("Midday Surplus Export Tariff (CNY/kWh)")
    ax2.set_ylabel("Turnkey 2-h BESS Capex (CNY/Wh)")
    cbar = fig.colorbar(im, ax=ax2, pad=0.02)
    cbar.set_label("Case 7 Combined NPV (M CNY)")
    ax2.set_title("(b) Case 7 (Yellow+Red) Combined NPV surface (M CNY)")

    fig.tight_layout(w_pad=2.2)
    _save(fig, "fig8_npv_phase_diagram_and_regimes")


def main():
    _setup_v2_rc()
    with open(os.path.join(RES_DIR, "v2_summary.json"), "r", encoding="utf-8") as f:
        d = json.load(f)
    with open(os.path.join(RES_DIR, "v4_extras.json"), "r", encoding="utf-8") as f:
        v4 = json.load(f)
    cache = np.load(os.path.join(RES_DIR, "v2_plot_cache.npz"))

    print("Generating all 8 clean, two-panel V5 publication figures...")
    plot_fig1_testbed_and_profiles(d)
    plot_fig2_solver_benchmark(d)
    plot_fig3_ieee33_strategies(d, v4)
    plot_fig4_ieee69_and_marginal_bess(d, v4)
    plot_fig5_dispatch_and_local_fit(d, v4, cache)
    plot_fig6_stochastic_24h(d, cache)
    plot_fig7_lv_3ph_and_phasors(d)
    plot_fig8_npv_phase_and_regimes(d)
    print(f"All 8 V5 figures generated cleanly in {FIG_DIR}")


if __name__ == "__main__":
    main()
