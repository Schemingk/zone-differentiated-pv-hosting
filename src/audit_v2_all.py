"""
Automated V5 Scientific Physics, Numerical Consistency, Manuscript-to-JSON Cross-Check,
and EPSR Editorial Linter.

Verifies every physical, statistical, economic, and editorial requirement through Round 4:
  1. Brownfield existing-PV preservation (C_j >= base_pv_mw on every candidate bus in
     v5_bus_capacities.csv) + Case 1 (Rigid, Brownfield) infeasibility + 12 feasible strategies
     including Case 1-GF, Case 3-Zone, and Case 7-AllControl on both IEEE 33-bus and 69-bus
  2. Per-site annual curtailment <= 5.0% matching Eq. (A.3) on all 18 QP schedules
  3. Complete nonlinear AC constraint residuals across all 24 feasible schedules (12 x 2 feeders)
  4. Full 9-QP 25-year DCF / Combined Investor-DSO NPV reconciliation (< 1e-6 MCNY closure)
     plus wear-as-cash-expense sensitivity
  5. k-means contiguity repair (k=2..6), regret vs C4/C6, repaired k=3 & k=4 threshold sweeps,
     and 4 ex-ante bus-level comparators
  6. Full-horizon 24-h & 72-h nonlinear AC stochastic verification across all 5 constraint families
     (OverV, UnderV, Thermal, SubRev, InvS), pre/post-recourse inverter nameplate clamping,
     matched ratio-of-sums bootstrap CIs, paired FB/CL ratio CIs, and partial/fleet SOC saturation
  7. Discrete single-phase 416 V Dyn1 EU-LV (PhA=21, PhB=19, PhC=15) converged to max|du| < 1e-4
     and lin-AC residual < 1e-4 across all skews 0%..+40%, explicit neutral caps (150% / 250%),
     and physical-network invariance under 10% phase-ID error
  8. Manuscript editorial checks + programmatic JSON-to-LaTeX numerical consistency verification
"""

import csv
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_JSON = os.path.join(ROOT, "results_v2", "v2_summary.json")
V4_JSON = os.path.join(ROOT, "results_v2", "v4_extras.json")
BUS_CSV = os.path.join(ROOT, "results_v2", "v5_bus_capacities.csv")
TEX_PATH = os.path.join(ROOT, "manuscripts", "paper_en.tex")
BIB_PATH = os.path.join(ROOT, "manuscripts", "references.bib")


def audit_data() -> None:
    print("=== [1/2] Auditing V5 Physics, Residuals & Numerical Consistency ===")
    with open(RES_JSON, "r", encoding="utf-8") as f:
        d = json.load(f)
    with open(V4_JSON, "r", encoding="utf-8") as f:
        v4 = json.load(f)

    # 1. Core 13 rows (1 infeasible brownfield Case 1 + 12 feasible) on both feeders
    for key, label in [("study3_ieee33", "IEEE 33-bus"), ("study3_ieee69", "IEEE 69-bus")]:
        rows = d[key]["rows"]
        by_name = {r["Case"]: r for r in rows}
        assert len(rows) == 13, f"{label}: expected 13 rows (1 infeas + 12 feas), got {len(rows)}"

        c1_bf = by_name["Case 1 (Rigid, Brownfield)"]
        assert c1_bf.get("Feasible") is False, f"{label}: Case 1 Brownfield should be infeasible"
        assert c1_bf["Max_V_pu"] > 1.070, f"{label}: Case 1 Brownfield peak voltage should exceed 1.070"

        feas_rows = [r for r in rows if r.get("Feasible", True)]
        assert len(feas_rows) == 12, f"{label}: expected 12 feasible strategies, got {len(feas_rows)}"
        for r in feas_rows:
            assert r["Max_V_pu"] <= 1.0705, f"{label} {r['Case']} overvoltage: {r['Max_V_pu']}"
            assert r["Max_Load_pct"] <= 100.0, f"{label} {r['Case']} overload: {r['Max_Load_pct']}"
            assert r["Max_Grid_Simult"] < 1e-8, f"{label} {r['Case']} grid simultaneity"
            assert r["Max_Bess_Simult"] < 1e-8, f"{label} {r['Case']} BESS simultaneity"
            if "Local" not in r["Case"] and "Case 2a" not in r["Case"]:
                assert r["Max_Site_Curt_pct"] <= 5.01, f"{label} {r['Case']} per-site curt > 5%: {r['Max_Site_Curt_pct']}"

        f6 = by_name["Case 6 (Unrestricted Opt)"]["Obj_F_MCNY_yr"]
        f7a = by_name["Case 7-AllControl (Y+R BESS)"]["Obj_F_MCNY_yr"]
        f7 = by_name["Case 7 (Yellow+Red BESS)"]["Obj_F_MCNY_yr"]
        f5 = by_name["Case 5 (Red-Only BESS)"]["Obj_F_MCNY_yr"]
        f3z = by_name["Case 3-Zone (Yel+Red DOE)"]["Obj_F_MCNY_yr"]
        f3 = by_name["Case 3 (Uniform DOE)"]["Obj_F_MCNY_yr"]
        assert f6 <= f7a + 1e-3 <= f7 + 1e-3 <= f5 + 2e-3 <= f3z + 2e-3
        assert f3 <= f3z + 1e-3
        print(
            f"  [PASS {label}] 12 feasible + Case 1 BF infeas: "
            f"F6({f6:.4f})<=F7All({f7a:.4f})<=F7({f7:.4f})<=F5({f5:.4f})<=F3Z({f3z:.4f})"
        )

    # 1b. Brownfield existing-PV preservation check on per-bus capacity export
    assert os.path.exists(BUS_CSV), f"Missing {BUS_CSV}"
    with open(BUS_CSV, "r", encoding="utf-8") as f:
        bus_rows = list(csv.DictReader(f))
    assert len(bus_rows) > 0
    n_bf_checked = 0
    for br in bus_rows:
        if "Greenfield" in br["Case"]:
            continue
        inst = float(br["Installed_PV_MW"])
        base = float(br["Base_PV_MW"])
        tgt = float(br["Target_PV_MW"])
        assert inst >= base - 1e-5, f"Brownfield violation: {br['Feeder']} {br['Case']} Bus {br['Bus_1idx']} ({inst} < {base})"
        assert inst <= tgt + 1e-5, f"Target PV violation: {br['Feeder']} {br['Case']} Bus {br['Bus_1idx']} ({inst} > {tgt})"
        n_bf_checked += 1
    print(f"  [PASS Brownfield] Verified C_j >= C_j^existing on all {n_bf_checked} bus-strategy entries in v5_bus_capacities.csv")

    # 2. Complete AC constraint residuals (24 feasible schedules: 12 x 2 feeders)
    ac_res = v4["audit_a_case3zone_residuals"]["ac_residuals"]
    assert len(ac_res) == 24, f"Expected 24 AC residual rows, got {len(ac_res)}"
    n_qp = 0
    for r in ac_res:
        assert r["AC_Max_V_pu"] <= 1.07001, f"{r['Feeder']} {r['Case']} Vmax={r['AC_Max_V_pu']}"
        assert r["AC_Min_V_pu"] >= 0.92999, f"{r['Feeder']} {r['Case']} Vmin={r['AC_Min_V_pu']}"
        assert r["AC_Max_Branch_Load_pct"] <= 100.001
        assert r["Sub_Rev_Ratio_pct"] <= 80.0
        assert r["Max_Inv_S_Ratio"] <= 1.0005
        if r["Model_Type"] == "LinDistFlow QP":
            n_qp += 1
            assert r["Max_Signed_AC_minus_QP_pu"] < 0.0, f"Non-conservative QP voltage on {r['Case']}"
            assert r["Max_Site_Curt_pct"] <= 5.01, f"Per-site curt > 5% on {r['Case']}"
    assert n_qp == 18, f"Expected 18 QP residual rows, got {n_qp}"
    print(f"  [PASS AC Residuals] All 24 feasible schedules verified (18 QPs conservative AC-QP < 0, per-site curt <= 5.0%)")

    # 3. Full 9-QP 25-year DCF / Combined Investor-DSO NPV Reconciliation closure < 1e-6 MCNY
    cf_rows = v4["audit_c_cashflow_reconciliation"]["rows"]
    assert len(cf_rows) == 9, f"Expected 9 reconciled QP rows, got {len(cf_rows)}"
    max_cerr = max(r["Closure_Error_MCNY"] for r in cf_rows)
    for r in cf_rows:
        assert r["Closure_Error_MCNY"] < 1e-6, f"DCF closure error {r['Closure_Error_MCNY']} on {r['Case']}"
        assert "Combined_NPV_Incl_Wear_MCNY" in r
    print(f"  [PASS Cash-Flow DCF] All 9 IEEE 33-bus QP strategies reconciled (max closure = {max_cerr:.2e} MCNY) + wear-as-expense")

    # 4. k-means spatial-contiguity repair, repaired threshold sweeps, & bus comparators
    km_rep = [r for r in v4["audit_d_kmeans_contiguity"]["rows"] if "Repaired" in r["Variant"]]
    assert len(km_rep) == 5
    for r in km_rep:
        assert r["Disconn_Zones"] == 0 and r["C7_AC_Vmax_pu"] <= 1.07001
        assert "Diff_vs_C4_MCNY" in r and "Regret_vs_C6_MCNY" in r
    k3_rep = [r for r in km_rep if r["k"] == 3][0]
    assert k3_rep["Cand_Grade_Changes_of_13"] == 0
    rt_rows = v4["audit_d_kmeans_contiguity"]["repaired_threshold_rows"]
    bc_rows = v4["audit_d_kmeans_contiguity"]["bus_comparators"]
    assert len(rt_rows) == 6, f"Expected 6 repaired threshold rows, got {len(rt_rows)}"
    assert len(bc_rows) == 4, f"Expected 4 bus comparator rows, got {len(bc_rows)}"
    print("  [PASS Zoning Audits] 0 disconnected zones across repaired k=2..6, k=3 exact 0/13 match, 6 repaired-threshold + 4 bus-comparator rows")

    # 5. Stochastic baseline CIs + 7 full-horizon stress tests (all 5 AC constraint families)
    st_rows = v4["audit_e_stochastic_ci_stress"]["stress_tests"]
    assert len(st_rows) == 7
    for s in st_rows:
        assert s["CL_Viol_k"] == 0 and s["CL_CI95_hi"] < 0.40 and s["CL_Max_pu"] <= 1.07001
        assert s["CL_UnderV_Viol_k"] == 0 and s["CL_Therm_Viol_k"] == 0 and s["CL_SubRev_Viol_k"] == 0 and s["CL_InvS_Viol_k"] == 0
        assert s["FB_UnderV_Viol_k"] == 0 and s["FB_Therm_Viol_k"] == 0 and s["FB_SubRev_Viol_k"] == 0 and s["FB_InvS_Viol_k"] == 0
        assert s["CL_Curt_CI95_lo"] <= s["CL_Curt_pct"] + 0.002
        assert s["CL_Curt_pct"] <= s["CL_Curt_CI95_hi"] + 0.002
        assert s["FB_Curt_CI95_lo"] <= s["FB_Curt_pct"] + 0.01
        assert s["FB_Curt_pct"] <= s["FB_Curt_CI95_hi"] + 0.01
        assert "CL_Recourse_Hours_All_BESS_Full_pct" in s and "HW_Clip_pct" in s and "FB_CL_Ratio" in s
    print("  [PASS Stochastic Audits] Full 24h/72h AC verification across all 5 constraint families + matched ratio-of-sums & paired FB/CL CIs")

    # 6. Discrete 1-ph 416 V Dyn1 LV convergence, neutral caps & true phase-ID invariance
    lv_main = d["study5_lv_3ph"]["rows"]
    assert len(lv_main) == 5
    for r in lv_main:
        assert r["sym15_max_du"] < 1e-4, f"LV Sym15 du={r['sym15_max_du']} at +{r['PV_Skew_pct']}%"
        assert r["sym_max_du"] < 1e-4, f"LV Sym25 du={r['sym_max_du']} at +{r['PV_Skew_pct']}%"
        assert r["matched_max_du"] < 1e-4, f"LV Matched du={r['matched_max_du']} at +{r['PV_Skew_pct']}%"
        assert r["sym15_In_pct"] <= 150.5, f"LV Sym15 In={r['sym15_In_pct']}% > 150%"
        assert r["sym_In_pct"] <= 250.5, f"LV Sym25 In={r['sym_In_pct']}% > 250%"

    lv_sens = v4["audit_f_lv_sensitivity"]["rows"]
    assert len(lv_sens) == 12
    base_by_skew = {r["Skew_pct"]: r for r in lv_sens if "Base" in r["Case"]}
    for r in lv_sens:
        assert r["SymPCS_LinAC_Vres_pu"] < 1e-4
        assert r["Matched_LinAC_Vres_pu"] < 1e-4
        assert r["Sym15_In_pct_Ileg"] <= 150.5
        assert r["SymPCS_In_pct_Ileg"] <= 250.5
        if "Phase-ID" in r["Case"]:
            b = base_by_skew[r["Skew_pct"]]
            assert abs(r["Blind_Vmax"] - b["Blind_Vmax"]) < 1e-9, "Phase-ID error altered physical Blind_Vmax!"
            assert abs(r["Blind_VUF"] - b["Blind_VUF"]) < 1e-9, "Phase-ID error altered physical Blind_VUF!"
    print("  [PASS 416V Dyn1 LV] Discrete 1-ph PV, all 5 skews converged (<1e-4), 150%/250% neutral caps enforced, true unchanged-network phase-ID error verified")


def audit_manuscript() -> None:
    print("\n=== [2/2] Auditing V5 EPSR LaTeX Manuscript, Editorial Limits & JSON-to-Text Sync ===")
    if not os.path.exists(TEX_PATH):
        print("  [SKIP] paper_en.tex not found.")
        return
    with open(TEX_PATH, "r", encoding="utf-8") as f:
        tex = f.read()
    with open(BIB_PATH, "r", encoding="utf-8") as f:
        bib = f.read()
    with open(RES_JSON, "r", encoding="utf-8") as f:
        d = json.load(f)
    with open(V4_JSON, "r", encoding="utf-8") as f:
        v4 = json.load(f)

    # Zero CJK & zero markdown '**' leaks
    assert not re.search(r"[\u4e00-\u9fff]", tex), "CJK character found in paper_en.tex!"
    assert not re.search(r"[\u4e00-\u9fff]", bib), "CJK character found in references.bib!"
    assert "**" not in tex, "Unconverted markdown '**' found in paper_en.tex!"

    # Verify live GitHub URL present & no "available upon request"
    assert "https://github.com/Schemingk/zone-differentiated-pv-hosting" in tex, "Missing live GitHub URL!"
    assert "available upon request" not in tex.lower(), "Found banned 'available upon request'!"
    assert "upon request" not in tex.lower(), "Found banned 'upon request'!"

    # Verify Round 2/3/4 banned terms & stale terminology are absent
    body_low = tex.lower()
    banned_patterns = [
        (r"\bdyn11\b", "dyn11"),
        (r"\bzero-export\b", "zero-export"),
        (r"\bmemory bandwidth\b", "memory bandwidth"),
        (r"\brigorously\b", "rigorously"),
        (r"\bend-to-end\b", "end-to-end"),
        (r"\bproves\b", "proves"),
        (r"\bofficial\b", "official"),
        (r"\bgenuine\b", "genuine"),
        (r"\bgenuinely\b", "genuinely"),
        (r"\bpareto-dominat", "pareto-dominat*"),
        (r"\bpareto dominance\b", "pareto dominance"),
        (r"\bpareto improvement\b", "pareto improvement"),
        (r"\bclear division of responsibilities\b", "clear division of responsibilities"),
        (r"\bnever impose\b", "never impose"),
        (r"\bphysical re-phasing boundary\b", "physical re-phasing boundary"),
        (r"remains necessary", "remains necessary (LV re-phasing overclaim)"),
        (r"\binternational generalizability\b", "international generalizability"),
        (r"0\.0%\s+violation", "0.0% violation"),
        (r"\bfully auditable\b", "fully auditable (promotional)"),
        (r"strictly convex quadratic", "strictly convex quadratic (use convex quadratic)"),
        (r"loss-inclusive (25-year )?social npv", "Social NPV (renamed to Combined Investor-DSO NPV)"),
        (r"\bsocial npv\b", "Social NPV (renamed to Combined Investor-DSO NPV)"),
        (r"four specific findings", "Four specific findings (only three follow)"),
        (r">\s*30\\%.*voltage|>\s*30%.*voltage", ">30% hits voltage limit (occurs at +30%)"),
    ]
    for pat, label in banned_patterns:
        assert not re.search(pat, body_low), f"Banned overclaim/stale phrase '{label}' found in paper_en.tex!"

    # Promotional frequency guardrails
    n_strictly = len(re.findall(r"\bstrictly\b", body_low))
    n_transp = len(re.findall(r"\btransparent(ly)?\b", body_low))
    print(f"  Tone frequency check: 'strictly'={n_strictly} (<=4), 'transparent*'={n_transp} (<=3)")
    assert n_strictly <= 4, f"Too many occurrences of 'strictly' ({n_strictly})"
    assert n_transp <= 3, f"Too many occurrences of 'transparent*' ({n_transp})"

    # Abstract <= 250 words (target <= 220 words for crisp readability)
    abs_m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.S)
    assert abs_m, "Missing abstract!"
    abs_clean = re.sub(r"\\[a-zA-Z]+\{([^}]*)\}", r"\1", abs_m.group(1))
    abs_clean = re.sub(r"\\[a-zA-Z]+", " ", abs_clean)
    abs_clean = re.sub(r"[${}~]", " ", abs_clean)
    words = [w for w in abs_clean.split() if any(ch.isalnum() for ch in w)]
    print(f"  Abstract word count: {len(words)} / 250 max")
    assert len(words) <= 250, f"EPSR abstract exceeds 250 words ({len(words)})!"

    # Highlights <= 85 chars each
    hl_m = re.search(r"\\begin\{highlights\}(.*?)\\end\{highlights\}", tex, re.S)
    assert hl_m, "Missing highlights!"
    items = [x.strip() for x in re.findall(r"\\item\s+(.*)", hl_m.group(1))]
    assert len(items) == 5, f"Expected 5 highlights, got {len(items)}"
    for idx, it in enumerate(items, 1):
        plain = re.sub(r"\$|\\le|\\ge|\\times|~|\\ ", "", it).replace(r"\%", "%").replace(r"\&", "&").replace("--", "-")
        print(f"  Highlight {idx} ({len(plain)} chars): {plain}")
        assert len(plain) <= 85, f"Highlight {idx} exceeds 85 chars: {len(plain)}"

    assert "[fengrong.gu@e.ntu.edu.sg]" not in tex
    assert "Gemini" in tex and "Antigravity" in tex
    assert "Ozay" in bib, "Missing co-author Ozay in moring2024epsr!"

    # 100% BibTeX citation closure
    bib_keys = set(re.findall(r"@\w+\{([^,]+),", bib))
    cite_keys = set()
    for grp in re.findall(r"\\cite\{([^}]+)\}", tex):
        for k in grp.split(","):
            cite_keys.add(k.strip())
    missing = cite_keys - bib_keys
    assert not missing, f"Undefined citations: {missing}"
    unused = bib_keys - cite_keys
    print(f"  Citations: {len(cite_keys)} cited / {len(bib_keys)} in bib (unused={len(unused)})")
    assert len(unused) == 0, f"Unused bib entries: {unused}"

    # Verify all \input tables and \includegraphics files exist
    man_dir = os.path.dirname(TEX_PATH)
    for rel in re.findall(r"\\input\{([^}]+)\}", tex):
        assert os.path.exists(os.path.normpath(os.path.join(man_dir, rel))), f"Missing \\input file: {rel}"
    for rel in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex):
        assert os.path.exists(os.path.normpath(os.path.join(man_dir, rel))), f"Missing figure: {rel}"

    # Programmatic JSON-to-LaTeX headline numerical verification (prevents transcription drift!)
    r33 = {r["Case"]: r for r in d["study3_ieee33"]["rows"]}
    r69 = {r["Case"]: r for r in d["study3_ieee69"]["rows"]}
    c7_33 = r33["Case 7 (Yellow+Red BESS)"]
    c7_69 = r69["Case 7 (Yellow+Red BESS)"]
    c4_33 = r33["Case 4 (Uniform BESS)"]
    c6_33 = r33["Case 6 (Unrestricted Opt)"]
    c7a_33 = r33["Case 7-AllControl (Y+R BESS)"]
    st_base = v4["audit_e_stochastic_ci_stress"]["stress_tests"][0]
    lv20 = [r for r in d["study5_lv_3ph"]["rows"] if r["PV_Skew_pct"] == 20][0]
    lv30 = [r for r in d["study5_lv_3ph"]["rows"] if r["PV_Skew_pct"] == 30][0]

    must_contain = [
        (f"{c7_33['Social_NPV_MCNY']:.2f}", "33-bus C7 Combined NPV"),
        (f"{c7_69['Social_NPV_MCNY']:.2f}", "69-bus C7 Combined NPV"),
        (f"{c7_33['Social_NPV_MCNY'] - c4_33['Social_NPV_MCNY']:.2f}", "33-bus C7-C4 NPV diff"),
        (f"{c7a_33['Social_NPV_MCNY']:.2f}", "33-bus C7-AllControl Combined NPV"),
        (f"{c6_33['Social_NPV_MCNY']:.2f}", "33-bus C6 Combined NPV"),
        (f"{st_base['CL_Curt_pct']:.3f}", "Baseline CL curtailment"),
        (f"{lv20['matched_vuf_VUF_max']:.2f}", "LV +20% Matched VUF"),
        (f"{lv30['matched_vuf_Vmax_all']:.3f}", "LV +30% Matched Vmax"),
    ]
    for token, desc in must_contain:
        assert token in tex, f"JSON-to-TeX mismatch: expected {desc} = '{token}' in paper_en.tex!"
    print(f"  [PASS JSON-to-TeX] Verified {len(must_contain)} headline numbers match frozen V5 JSON exactly!")

    print("  [PASS MANUSCRIPT] V5 editorial, tone, abstract, highlights, GitHub URL, citations & assets verified 100%!")


if __name__ == "__main__":
    audit_data()
    if "--full" in sys.argv:
        audit_manuscript()
