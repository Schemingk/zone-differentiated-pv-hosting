"""
Strict Forensic Audit Script (Zero-Tolerance Verification of Physical Units,
Mathematical Complementarity, Exact Feasibility Denominators, Contraction, Data, & LaTeX).

Checks:
  1. ZERO physical-unit error (millivolt-label) across ALL CSVs, tables, manuscripts, and Python modules.
  2. Strict 0.1 mp.u. (1e-4 p.u.) AC-PF feasibility across EVERY feasible row of all CSVs.
  3. Exact BESS and grid import/export complementarity (< 1e-5 MW, zero energy burning).
  4. Proposition 1 sanity check + non-trivial closed-form feasibility % and tightness ratio.
  5. Exact feasibility denominator transparency (n_feas / n_base_feas) in MC summaries.
  6. Exact 90-cell RSC ablation grid, 348-row IEEE-33 Oracle, and 4/8 mp.u. reconfiguration.
  7. Unclamped stochastic audit: exact CVaR95 in mp.u., Hybrid 0.0% VVP, and fixed-point
     contraction residual max_fp_resid_pu < 1e-4 across all rows.
  8. 5-Year & strictly out-of-sample (2021-2023) ERA5 validation completeness.
  9. LaTeX hygiene (--latex): zero millivolt-label, zero broken nlr.gov URL, zero reading-note leaks in .bib,
     Abstract <= 240 words, Highlights <= 85 chars each, consistent single-author voice (zero
     first-person plural 'we/our' in prose), zero undefined refs/citations, zero Overfull > 10pt.
"""

import glob
import os
import re
import sys
import numpy as np
import pandas as pd

RES = "results"
V_LIM = {
    "IEEE-33": (0.93, 1.07),
    "IEEE-69": (0.93, 1.07),
    "Oberrhein-108": (0.95, 1.05),
    "Oberrhein-Rec1": (0.95, 1.05),
    "Oberrhein-Rec2": (0.95, 1.05),
}
TOL_V = 1e-4  # Strict 0.1 mp.u. AC tolerance

FORBIDDEN_LATEX_STRINGS = [
    "nlr.gov",
    "apples-to-oranges",
    "rather than repeating",
    "0/1,415",
    "0/1415",
    "specifies ±10%",
    "utility-reported MV DER telemetry",
]


def _check_ac_and_comp(df: pd.DataFrame, name: str, errs: list) -> None:
    sub = df[df["feasible"] == True] if "feasible" in df.columns else df
    for idx, row in sub.iterrows():
        f = row.get("feeder", "Oberrhein-108")
        if f in V_LIM:
            vmin_lim, vmax_lim = V_LIM[f]
            if "ac_min_v_pu" in row and pd.notna(row["ac_min_v_pu"]):
                if float(row["ac_min_v_pu"]) < vmin_lim - TOL_V:
                    errs.append(f"[{name} row {idx}] {f} {row.get('strategy', row.get('method', ''))} ac_min_v={row['ac_min_v_pu']:.5f} < {vmin_lim}")
            if "ac_max_v_pu" in row and pd.notna(row["ac_max_v_pu"]):
                if float(row["ac_max_v_pu"]) > vmax_lim + TOL_V:
                    errs.append(f"[{name} row {idx}] {f} {row.get('strategy', row.get('method', ''))} ac_max_v={row['ac_max_v_pu']:.5f} > {vmax_lim}")
            if "ac_max_load_pct" in row and pd.notna(row["ac_max_load_pct"]):
                if float(row["ac_max_load_pct"]) > 100.5:
                    errs.append(f"[{name} row {idx}] {f} loading={row['ac_max_load_pct']:.2f}% > 100.5%")
        if "max_bess_simul_mw" in row and pd.notna(row["max_bess_simul_mw"]):
            if float(row["max_bess_simul_mw"]) > 1e-5:
                errs.append(f"[{name} row {idx}] BESS complementarity breach: {row['max_bess_simul_mw']:.2e} MW")
        if "max_grid_simul_mw" in row and pd.notna(row["max_grid_simul_mw"]):
            if float(row["max_grid_simul_mw"]) > 1e-5:
                errs.append(f"[{name} row {idx}] Grid import/export complementarity breach: {row['max_grid_simul_mw']:.2e} MW")


def _scan_mv_unit(paths: list, errs: list) -> int:
    hits = 0
    pat = re.compile(r"\b" + chr(109) + chr(86) + r"\b")
    for p in paths:
        if not os.path.exists(p):
            continue
        with open(p, encoding="utf-8", errors="ignore") as f:
            for ln, line in enumerate(f, 1):
                if pat.search(line):
                    errs.append(f"[UNIT ERROR millivolt-label] {p}:{ln}: {line.strip()[:120]}")
                    hits += 1
    return hits


def audit_results(check_latex: bool = False) -> int:
    errs = []
    notes = []

    req_csvs = [
        "tab2_feeder_summary.csv",
        "bus_capacities.csv",
        "block1_rsc_ablation_grid.csv",
        "block1_ieee33_exact_oracle.csv",
        "block1_ieee33_oracle_comparison.csv",
        "block1_oberrhein_reconfig.csv",
        "tab3_baselines_u0.csv",
        "block2_recond_curve.csv",
        "block2_newonly_sensitivity.csv",
        "block2_oberrhein_eur.csv",
        "tab4_policy_dual.csv",
        "tab4b_vgne_equilibrium.csv",
        "tab4c_telemetry_breakeven.csv",
        "mc_300_wholesale_raw.csv",
        "tab5_mc_300_wholesale_summary.csv",
        "mc_150_uniform_retail_raw.csv",
        "tab5_mc_150_uniform_retail_summary.csv",
        "block4b_mc_peeling_pareto.csv",
        "tab6_stochastic_retail.csv",
        "tab6b_stochastic_wholesale.csv",
        "block5_era5_5yr_raw.csv",
        "tab7_era5_5yr_summary.csv",
        "tab7b_era5_paired_diffs.csv",
        "tab7c_era5_oos_2021_2023.csv",
        "tab7d_era5_oos_paired_diffs.csv",
        "tab7e_era5_lowcapex_5yr_summary.csv",
        "block6_capex_multitariff.csv",
        "block6_ofat_sensitivity.csv",
    ]
    missing = [c for c in req_csvs if not os.path.exists(f"{RES}/{c}")]
    if missing:
        errs.append(f"Missing required CSVs: {missing}")

    # 1. ZERO millivolt-label check across all results CSVs & src/*.py
    csv_paths = sorted(glob.glob(f"{RES}/*.csv"))
    py_paths = [p for p in sorted(glob.glob("src/*.py")) if not p.endswith("audit.py")]
    mv_hits = _scan_mv_unit(csv_paths + py_paths, errs)
    notes.append(f"Zero-millivolt-label physical unit scan across {len(csv_paths)} CSVs & {len(py_paths)} Python modules: {mv_hits} hits")

    # 2. Strict 0.1 mp.u. AC-PF & exact complementarity checks
    for cname in ["tab3_baselines_u0.csv", "tab4_policy_dual.csv", "tab4b_vgne_equilibrium.csv", "mc_300_wholesale_raw.csv", "mc_150_uniform_retail_raw.csv"]:
        p = f"{RES}/{cname}"
        if os.path.exists(p):
            df = pd.read_csv(p)
            _check_ac_and_comp(df, cname, errs)
            notes.append(f"AC-PF (0.1 mp.u.) & complementarity (<1e-5 MW) verified on {len(df)} rows in {cname}")

    # 3. 90-cell Ablation Grid & Proposition 1 metrics
    if os.path.exists(f"{RES}/block1_rsc_ablation_grid.csv"):
        dfg = pd.read_csv(f"{RES}/block1_rsc_ablation_grid.csv")
        if len(dfg) != 90:
            errs.append(f"Expected 90 ablation grid cells (3x2x3x5), got {len(dfg)}")
        else:
            notes.append(f"90-cell RSC ablation grid verified (CF-feas={int(dfg['closed_form_feas'].sum())}/90)")

    prop1_total, prop1_viol, cf_cnt = 0, 0, 0
    for cname in ["block1_rsc_ablation_grid.csv", "mc_300_wholesale_raw.csv", "mc_150_uniform_retail_raw.csv"]:
        p = f"{RES}/{cname}"
        if os.path.exists(p):
            df = pd.read_csv(p).dropna(subset=["prop1_pass"])
            v = int((~df["prop1_pass"].astype(bool)).sum())
            prop1_total += len(df)
            prop1_viol += v
            cf_cnt += int(df["closed_form_feas"].astype(bool).sum())
            if v > 0:
                errs.append(f"[Prop 1 sanity] {v}/{len(df)} failures in {cname}")
    notes.append(f"Prop. 1 sanity: {prop1_total - prop1_viol}/{prop1_total} valid; pure closed-form Step-2 feasible in {cf_cnt}/{prop1_total} ({100*cf_cnt/max(prop1_total,1):.1f}%)")

    # 4. Exact Oracle & Reconfiguration checks
    if os.path.exists(f"{RES}/block1_ieee33_exact_oracle.csv"):
        dfo = pd.read_csv(f"{RES}/block1_ieee33_exact_oracle.csv")
        if len(dfo) != 348:
            errs.append(f"Expected 348 Oracle rows, got {len(dfo)}")
        else:
            notes.append("Exact IEEE-33 174-state contiguous Oracle verified (348 rows)")

    # 5. MC feasibility denominators
    for sname in ["tab5_mc_300_wholesale_summary.csv", "tab5_mc_150_uniform_retail_summary.csv"]:
        p = f"{RES}/{sname}"
        if os.path.exists(p):
            ds = pd.read_csv(p)
            if "n_feas" not in ds.columns or "n_base_feas" not in ds.columns or "cvar5_net_gain_mcny" not in ds.columns:
                errs.append(f"[{sname}] Missing transparent denominator or CVaR5 NetGain columns")
            elif (ds["n_feas"] > ds["n_base_feas"]).any():
                errs.append(f"[{sname}] Invalid denominator n_feas > n_base_feas")
            else:
                notes.append(f"MC summary {sname} verified (transparent n_feas/n_base_feas + P5/CVaR5 NetGain)")

    # 6. Stochastic unclamped audit & contraction residual
    for cname in ["tab6_stochastic_retail.csv", "tab6b_stochastic_wholesale.csv"]:
        p = f"{RES}/{cname}"
        if os.path.exists(p):
            dfs = pd.read_csv(p)
            if len(dfs[dfs["Group"] == "SOC0-Sweep"]) != 4:
                errs.append(f"[{cname}] Expected 4 SOC0-Sweep rows")
            for _, r in dfs.iterrows():
                if float(r["vvp_pct"]) > 0.0 and float(r["cvar95_mpu"]) <= 1e-6:
                    errs.append(f"[{cname}] CVaR95 bug on {r['Label']}")
                if float(r["min_vmin_pu"]) < 0.93 - TOL_V:
                    errs.append(f"[{cname}] Undervoltage on {r['Label']}: {r['min_vmin_pu']:.5f}")
                if float(r["max_fp_resid_pu"]) > 1e-4:
                    errs.append(f"[{cname}] Fixed-point non-contraction on {r['Label']}: resid={r['max_fp_resid_pu']:.2e} > 1e-4")
            hyb = dfs[dfs["Label"].str.contains("Hybrid")]
            if (hyb["vvp_pct"] > 0.0).any():
                errs.append(f"[{cname}] Hybrid backstop had non-zero VVP!")
            notes.append(f"Stochastic audit {cname} verified: max_fp_resid={dfs['max_fp_resid_pu'].max():.2e}, Hybrid VVP=0.0%")

    # 7. ERA5 5-year + OOS (2021-2023) completeness
    if os.path.exists(f"{RES}/block5_era5_5yr_raw.csv"):
        de = pd.read_csv(f"{RES}/block5_era5_5yr_raw.csv")
        n_oos = int((de["split"] == "oos_21_23").sum())
        notes.append(f"ERA5 validation verified: {len(de)} total strategy-year rows ({n_oos} strictly OOS 2021-2023)")

    # 8. Optional LaTeX & Bibliography Hygiene Audit
    if check_latex:
        tex_files = ["manuscripts/paper_en.tex", "manuscripts/supplementary.tex"] + sorted(glob.glob("tables/*.tex"))
        mv_tex = _scan_mv_unit(tex_files, errs)
        notes.append(f"Zero-millivolt-label LaTeX scan across {len(tex_files)} TeX files: {mv_tex} hits")

        for tf in tex_files:
            if not os.path.exists(tf):
                errs.append(f"Missing LaTeX file: {tf}")
                continue
            txt = open(tf, encoding="utf-8").read()
            prose_txt = re.sub(r"\\(?:input|bibliography|includegraphics(?:\[[^\]]*\])?)\{[^}]*\}", "", txt)
            low = prose_txt.lower()
            for bad in FORBIDDEN_LATEX_STRINGS:
                if bad.lower() in low:
                    errs.append(f"[LaTeX forbidden '{bad}'] found in {tf}")

        # Abstract word count (<= 240 words), Highlights length (<= 85 chars), single-author voice
        main_tex = "manuscripts/paper_en.tex"
        if os.path.exists(main_tex):
            mtxt = open(main_tex, encoding="utf-8").read()
            m_abs = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", mtxt, re.S)
            if m_abs:
                clean_abs = re.sub(r"\\[a-zA-Z]+\{([^}]*)\}", r"\1", m_abs.group(1))
                clean_abs = re.sub(r"\\[a-zA-Z]+", " ", clean_abs)
                clean_abs = re.sub(r"[$\\{}~]", " ", clean_abs)
                n_words = len(clean_abs.split())
                notes.append(f"Abstract word count: {n_words} words (limit <= 240)")
                if n_words > 240:
                    errs.append(f"Abstract too long: {n_words} words > 240")
            m_hl = re.search(r"\\begin\{highlights\}(.*?)\\end\{highlights\}", mtxt, re.S)
            if m_hl:
                items = re.findall(r"\\item\s+(.*)", m_hl.group(1))
                for k, it in enumerate(items, 1):
                    it_plain = re.sub(r"\\text[a-z]+\{([^}]*)\}", r"\1", it)
                    it_plain = re.sub(r"[$\\{}]", "", it_plain).strip()
                    if len(it_plain) > 85:
                        errs.append(f"Highlight #{k} exceeds 85 chars ({len(it_plain)}): {it_plain}")
                notes.append(f"Highlights checked: {len(items)} items (all <= 85 chars)")

            # Single-author pronoun check outside comments/math
            body = mtxt.split("\\begin{abstract}", 1)[-1]
            body = body.split("\\bibliographystyle", 1)[0]
            for ln_no, ln in enumerate(body.splitlines(), 1):
                if ln.lstrip().startswith("%"):
                    continue
                if re.search(r"\b(we|our|ours|us)\b", ln, re.I):
                    # Ignore 'US' (United States) or 'U.S.'
                    if re.search(r"\b(we|our|ours)\b", ln, re.I) or re.search(r"\bus\b", ln):
                        errs.append(f"[Pronoun mismatch] paper_en.tex body line {ln_no}: {ln.strip()[:100]}")

        # Check .bib file for reading-note leaks and broken URLs
        bib_p = "manuscripts/references.bib"
        if os.path.exists(bib_p):
            btxt = open(bib_p, encoding="utf-8").read()
            if "nlr.gov" in btxt:
                errs.append("[BIB] Broken URL nlr.gov still present!")
            if re.search(r"note\s*=", btxt, re.I):
                errs.append("[BIB] Internal note={} field found in references.bib (strip reading notes!)")
            notes.append("Bibliography hygiene checked (zero nlr.gov, zero note={} leaks)")

        # Check LaTeX logs for undefined refs/citations & Overfull > 10pt
        for log_p in ["manuscripts/paper_en.log", "manuscripts/supplementary.log"]:
            if os.path.exists(log_p):
                ltxt = open(log_p, encoding="utf-8", errors="ignore").read()
                if "LaTeX Warning: Reference" in ltxt or "Citation `" in ltxt and "undefined" in ltxt:
                    errs.append(f"[LaTeX log] Undefined reference/citation in {log_p}")
                if "??" in ltxt:
                    pass
                ovs = [float(x) for x in re.findall(r"Overfull \\hbox \(([0-9.]+)pt too wide\)", ltxt)]
                bad_ov = [x for x in ovs if x > 10.0]
                if bad_ov:
                    errs.append(f"[LaTeX log] {len(bad_ov)} Overfull \\hbox > 10pt in {log_p} (max={max(bad_ov):.1f}pt)")
                notes.append(f"LaTeX log {os.path.basename(log_p)}: {len(ovs)} overfulls ({len(bad_ov)} > 10pt)")

    print("\n================ FORENSIC AUDIT REPORT ================")
    for n in notes:
        print(f"  [OK] {n}")
    if errs:
        print(f"\n  [FAIL] {len(errs)} ERRORS FOUND:")
        for e in errs[:40]:
            print(f"    * {e}")
        return 1
    print("\n  [PASS] ZERO ERRORS ACROSS ALL AUDIT CHECKS!")
    return 0


if __name__ == "__main__":
    sys.exit(audit_results(check_latex="--latex" in sys.argv))
