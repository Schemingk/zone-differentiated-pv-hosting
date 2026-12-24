"""Print a concise, verified key-metrics summary from results_v2/v2_summary.json (V3)."""
import json, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
with open(os.path.join(ROOT, "results_v2", "v2_summary.json"), "r", encoding="utf-8") as f:
    d = json.load(f)

print(f"Total V3 runtime: {d['total_runtime_sec']:.1f} s\n")

print("--- STUDY 1: 4-Feeder Solver & Analytical HC ---")
for r in d["study1_solver"]["benchmark_rows"]:
    if r["Method"] in ("LCLDF (K=3)", "Batched Z-bus BFS (K=6)", "Looped Complex BFS", "Raw Sparse NR (1e-12)"):
        print(f"  {r['Feeder']:18s} | {r['Method']:24s} | maxE={r['Max_Err_pu']:.2e} | batch={r['Batch_ms']:.2f}ms | M1={r['Single_M1_ms']:.3f}ms")
for r in d["study1_solver"]["hc_rows"]:
    print(f"  HC {r['Feeder']:14s}: Lin={r['Analytical_HC_MW']:.3f}, NR={r['Exact_NR_HC_MW']:.3f}, err={r['Rel_Error_pct']:+.2f}%, bus={r['Bottleneck_Bus']}, t={r['Time_ms']:.2f}ms")

print("\n--- STUDY 2: DL/T 2041-2025 (Cl. 6.3/8.5/8.6) vs Feeder-Zone Screening ---")
for k in ("ieee33_base", "ieee69_base"):
    eq = d["study2_screening"][k]["dlt2041_equipment"]
    print(
        f"  {k}: P_mid={eq['P_midday_MW']:.2f}, S_d={eq['S_d_MW']:.2f}, S_con={eq['S_con_MW']:.2f}, "
        f"C_d1={eq['C_d1_MW']:.2f} ({eq['DLT2041_Grade_Sreg0']}) | "
        f"S_reg={eq['S_reg_filed_MW']:.2f}, C_d2={eq['C_d2_filed_MW']:+.2f} ({eq['DLT2041_Grade_Filed']}) | "
        f"rev={eq['Sub_Rev_Load_pct']:.1f}%, Vmax={eq['Feeder_Vmax_pu']:.4f}"
    )
    for z, zd in d["study2_screening"][k]["zones"].items():
        print(f"    {z}: PV={zd['PV_MW']:.2f}, Umax={zd['U_max_pu']:.4f}, Load={zd['Load_max_pct']:.1f}% -> {zd['Zone_Grade']}")

print("\n--- STUDY 3: IEEE 33-bus & IEEE 69-bus (10 Strategies, Incl. Case 7 & True Local) ---")
for key, lbl in [("study3_ieee33", "33-bus"), ("study3_ieee69", "69-bus")]:
    print(f"  [{lbl}] Base Zero-PV Loss: {d[key]['base_loss_mwh']:.1f} MWh/yr | Fitted local Q(V): {d[key]['fit_info_c5_local']}")
    print(f"  [{lbl}] Operational compliance Vmax C5={d[key]['operational_compliance_c5_vmax']} | C7={d[key]['operational_compliance_c7_vmax']}")
    for r in d[key]["rows"]:
        print(
            f"    {r['Case']:26s} | PV={r['PV_Total_MW']:.2f} ({r['Z1_PV_MW']:.2f}/{r['Z2_PV_MW']:.2f}/{r['Z3_PV_MW']:.2f}) | "
            f"BESS={r['BESS_Total_MWh']:.2f} ({r['Z1_BESS_MWh']:.2f}/{r['Z2_BESS_MWh']:.2f}/{r['Z3_BESS_MWh']:.2f}) | "
            f"F={r['Obj_F_MCNY_yr']:.3f} | InvNPV={r['NPV_MCNY']:.2f} (dC3={r['dNPV_vs_C3_MCNY']:+.2f}) | "
            f"SocNPV={r['Social_NPV_MCNY']:.2f} (dC3={r['dSocial_NPV_vs_C3_MCNY']:+.2f}, {r['Incr_Social_NPV_Share_vs_C6_pct']:5.1f}%C6) | "
            f"IRR={r['IRR_pct']:.2f}% | Loss={r['Loss_MWh']:.1f} | Vmax={r['Max_V_pu']:.4f} | Curt={r['Curt_pct']:.2f}% | "
            f"Vars={r['QP_Vars']}/Cons={r['QP_Constraints']}/{r['Solve_ms']:.0f}ms"
        )
    for mb in d[key]["marginal_bess"]:
        print(f"    Marginal {mb['Zone']}: E={mb['BESS_MWh']:.2f}, dPV={mb['PV_Unlocked_MW']:+.3f}, dF={mb['Total_F_Saving_kCNY_yr']:.1f} (Arb={mb['Arbitrage_Share_kCNY_yr']:.1f}, Host={mb['Hosting_Unlock_kCNY_yr']:+.1f})")

print("\n--- STUDY 4: 1,000x24h Multi-Hour Stochastic Audit ---")
for r in d["study4_stochastic"]["rows"]:
    print(
        f"  Buf={r['Buffer_pu']:.3f} | PV={r['PV_MW']:.2f} | OL: VVP={r['OL_VVP_pct']:.1f}%, P99={r['OL_P99_pu']:.4f}, Max={r['OL_Max_pu']:.4f}, CVaR95={r['OL_CVaR95_pu']:.4f} | "
        f"FB: VVP={r['Fallback_VVP_pct']:.1f}%, Max={r['Fallback_Max_pu']:.4f}, dBESS={r['Fallback_Extra_BESS_kWh_day']:.1f}kWh/d, SOCSat={r['Fallback_SOC_Sat_pct']:.1f}%, Curt={r['Fallback_Curt_pct']:.3f}% | "
        f"CL: Act={r['CL_Act_Rate_pct']:.1f}%, VVP={r['CL_VVP_pct']:.1f}%, Max={r['CL_Max_pu']:.4f}, Load={r['CL_Max_Load_pct']:.1f}%, dBESS={r['Extra_BESS_kWh_day']:.1f}kWh/d, SOCSat={r['SOC_Sat_Traj_pct']:.1f}%, Curt={r['Extra_Curt_pct']:.3f}%"
    )

print("\n--- STUDY 5: 416 V Dyn1 IEEE European LV (907-bus) 3-Phase & VUF ---")
print("  Meta:", d["study5_lv_3ph"]["feeder_meta"])
for r in d["study5_lv_3ph"]["rows"]:
    print(
        f"  +{r['PV_Skew_pct']:2d}%: Blind=({r['phase_blind_Va_max']:.3f}/{r['phase_blind_Vb_max']:.3f}/{r['phase_blind_Vc_max']:.3f}, VUF={r['phase_blind_VUF_max']:.2f}%) | "
        f"POnly=({r['naive_phA_Va_max']:.3f}/{r['naive_phA_Vb_max']:.3f}/{r['naive_phA_Vc_max']:.3f}, VUF={r['naive_phA_VUF_max']:.2f}%) | "
        f"Sym=({r['sym_pcs_vuf_Va_max']:.3f}/{r['sym_pcs_vuf_Vb_max']:.3f}/{r['sym_pcs_vuf_Vc_max']:.3f}, VUF={r['sym_pcs_vuf_VUF_max']:.2f}%, it={r.get('sym_iters','?')}) | "
        f"Match=({r['matched_vuf_Va_max']:.3f}/{r['matched_vuf_Vb_max']:.3f}/{r['matched_vuf_Vc_max']:.3f}, VUF={r['matched_vuf_VUF_max']:.2f}%, it={r.get('matched_iters','?')})"
    )

print("\n--- STUDY 6: Phase Diagram (C3/C4/C5/C7/C6), Sweeps & Regimes ---")
for r in d["study6_economics"]["phase_diagram"]:
    print(
        f"  bc={r['BESS_Capex_CNY_Wh']:.2f}: SocNPV C3={r['C3_Social_NPV_MCNY']:.2f}, C4={r['C4_Social_NPV_MCNY']:.2f}, "
        f"C5={r['C5_Social_NPV_MCNY']:.2f} ({r['C5_Incr_Social_Share_pct']:.0f}% dC6), "
        f"C7={r['C7_Social_NPV_MCNY']:.2f} ({r['C7_Incr_Social_Share_pct']:.0f}% dC6), C6={r['C6_Social_NPV_MCNY']:.2f} | "
        f"F C4={r['C4_F_MCNY']:.3f}, C5={r['C5_F_MCNY']:.3f}, C7={r['C7_F_MCNY']:.3f}, C6={r['C6_F_MCNY']:.3f} | "
        f"BESS C5={r['C5_BESS_MWh']:.2f}, C7={r['C7_BESS_MWh']:.2f}, C6={r['C6_BESS_MWh']:.2f}"
    )
for r in d["study6_economics"]["parametric_sweeps"]:
    print(f"  Sweep {r['Sweep']:20s} {r['Setting']:26s}: PV={r['PV_MW']:.2f}, BESS={r['BESS_MWh']:.2f}, F={r['F_MCNY']:.3f}, InvNPV={r['NPV_MCNY']:.2f}, SocNPV={r['Social_NPV_MCNY']:.2f}")
for r in d["study6_economics"]["international_regimes"]:
    print(
        f"  {r['Regime']:34s} | {r['Strategy']:25s} | PV={r['PV_MW']:.2f}, BESS={r['BESS_MWh']:.2f}, "
        f"F=${r['Obj_F_MUSD_yr']:.3f}M, InvNPV=${r['NPV_MUSD']:.2f}M, SocNPV=${r['Social_NPV_MUSD']:.2f}M "
        f"(dC3={r['dSocial_NPV_vs_C3_MUSD']:+.2f}, {r['Incr_Share_vs_C6_pct']:5.1f}%C6), IRR={r['IRR_pct']:.2f}%"
    )
