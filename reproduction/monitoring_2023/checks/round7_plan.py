#!/usr/bin/env python3
"""Generate the Round 7 list-style scheduler manifest (JSON)."""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
MON = HERE.parent
REPO = MON.parents[1]
MATRIX = "reproduction/monitoring_2023/checks/round7_matrix.py"
MIGRATE = "reproduction/monitoring_2023/checks/round7_migrate.py"
MONITOR = "reproduction/monitoring_2023/checks/round7_monitor.py"
FULL_CUTOFFS = "10,20,25,35,40,55"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=REPO / "runs" / "round7" / "jobs.json")
    ap.add_argument("--phase", choices=["all", "main", "branches", "monitor"], default="all")
    args = ap.parse_args()
    jobs = []

    def add(jid, priority, category, script, args_list, out_sub, check_file="summary.json",
            require_final=True, dependencies=None, timeout_s=1800, resume=True,
            require_files=None):
        jobs.append({
            "id": jid, "priority": priority, "category": category,
            "script": script, "args": [str(a) for a in args_list],
            "out": str(Path("runs/round7") / out_sub),
            "check_file": check_file, "require_final": bool(require_final),
            "dependencies": dependencies or [], "timeout_s": int(timeout_s),
            "resume": bool(resume),
            "require_files": require_files or [],
        })

    def matrix(jid, priority, category, sub, *cli, plot=True, timeout_s=1800):
        args_list = ["--label", jid, "--category", category, "--cutoffs", FULL_CUTOFFS,
                     "--iterations", 10]
        if plot:
            args_list.append("--plot")
        args_list.extend(str(x) for x in cli)
        add(jid, priority, category, MATRIX, args_list, f"matrix/{jid}",
            timeout_s=timeout_s)

    # ---------------- Priority 1: core A/B/C8/D8/E8/G8/F ----------------
    matrix("A_M0_c43", 1, "paper_uniform", None, "--preset", "M0")
    matrix("B_M0_c075", 1, "paper_uniform", None, "--preset", "M0",
           "--inv-coeff", "0.75")
    matrix("C_s8_c43", 1, "truth_assisted", None, "--preset", "smooth", "--sigma", 8)
    matrix("D_s8_c075", 1, "truth_assisted", None, "--preset", "smooth", "--sigma", 8,
           "--inv-coeff", "0.75")
    matrix("E_s8_c43", 1, "truth_assisted", None, "--preset", "smooth_sw_uniform",
           "--sigma", 8)
    matrix("G_s8_c43", 1, "truth_assisted", None, "--preset", "uniform_phicc_smooth_sw",
           "--sigma", 8)
    matrix("F_trend_c43", 1, "hand_set_trend", None, "--preset", "trend")

    # ---------------- Priority 2: C/D/E/G all remaining sigmas ----------------
    for sigma in (2, 4, 6, 10, 15, 20):
        tag = str(sigma).replace(".", "p")
        matrix(f"C_s{tag}_c43", 2, "truth_assisted", None,
               "--preset", "smooth", "--sigma", sigma)
        matrix(f"D_s{tag}_c075", 2, "truth_assisted", None,
               "--preset", "smooth", "--sigma", sigma, "--inv-coeff", "0.75")
        matrix(f"E_s{tag}_c43", 2, "truth_assisted", None,
               "--preset", "smooth_sw_uniform", "--sigma", sigma)
        matrix(f"G_s{tag}_c43", 2, "truth_assisted", None,
               "--preset", "uniform_phicc_smooth_sw", "--sigma", sigma)

    # ---------------- Priority 3: H/I/F variants + 0.75 side table ----------------
    matrix("H_s8_c43", 3, "truth_assisted", None,
           "--preset", "smooth_phi_only", "--sigma", 8)
    matrix("I_s8_c43", 3, "truth_assisted", None,
           "--preset", "smooth_cc_only", "--sigma", 8)
    matrix("F_half_c43", 3, "hand_set_trend", None,
           "--preset", "trend", "--trend-scale", 0.5)
    matrix("F_1p5_c43", 3, "hand_set_trend", None,
           "--preset", "trend", "--trend-scale", 1.5)
    matrix("F_phicc_c43", 3, "hand_set_trend", None,
           "--preset", "trend", "--trend-phicc-only")
    matrix("B_self075_obs075", 3, "paper_uniform_side_selfconsistent", None,
           "--preset", "M0", "--inv-coeff", "0.75", "--obs-coeff", "0.75")
    matrix("B_rev43_obs075", 3, "paper_uniform_side_reverse_mismatch", None,
           "--preset", "M0", "--inv-coeff", "4/3", "--obs-coeff", "0.75")
    matrix("D_s8_self075_obs075", 3, "truth_assisted_side_selfconsistent", None,
           "--preset", "smooth", "--sigma", 8, "--inv-coeff", "0.75", "--obs-coeff", "0.75")
    matrix("D_s8_rev43_obs075", 3, "truth_assisted_side_reverse_mismatch", None,
           "--preset", "smooth", "--sigma", 8, "--inv-coeff", "4/3", "--obs-coeff", "0.75")

    # ---------------- Priority 4: alpha/constant Sw and solver blocks ----------------
    for alpha, tag in ((0.1, "0p1"), (0.25, "0p25"), (0.5, "0p5"), (0.75, "0p75")):
        matrix(f"alpha_sw_{tag}", 4, "truth_assisted_branch", None,
               "--preset", "alpha_sw", "--sigma", 8, "--alpha", alpha)
    for val, tag in ((0.35, "0p35"), (0.50, "0p50"), (0.65, "0p65"), ("mean", "mean")):
        matrix(f"const_sw_{tag}", 4, "truth_assisted_branch", None,
               "--preset", "const_sw", "--sigma", 8, "--const-sw", val)
    matrix("E_s8_freeze_phicc", 4, "truth_assisted_branch", None,
           "--preset", "smooth_sw_uniform", "--sigma", 8, "--mode", "freeze_phicc",
           "--iterations", 10)
    matrix("E_s8_sw_then_joint", 4, "truth_assisted_branch", None,
           "--preset", "smooth_sw_uniform", "--sigma", 8, "--mode", "blocks",
           "--blocks", json.dumps([["sw", 5], ["all", 5]]))
    matrix("E_s8_alternate", 4, "truth_assisted_branch", None,
           "--preset", "smooth_sw_uniform", "--sigma", 8, "--mode", "blocks",
           "--blocks", json.dumps([["phi_cc", 3], ["sw", 2], ["phi_cc", 2], ["sw", 3]]))
    matrix("E_s8_phicc_then_sw", 4, "truth_assisted_branch", None,
           "--preset", "smooth_sw_uniform", "--sigma", 8, "--mode", "blocks",
           "--blocks", json.dumps([["phi_cc", 5], ["sw", 5]]))
    matrix("C_s8_freeze_phicc", 4, "truth_assisted_branch", None,
           "--preset", "smooth", "--sigma", 8, "--mode", "freeze_phicc",
           "--iterations", 10)
    matrix("C_s8_alternate", 4, "truth_assisted_branch", None,
           "--preset", "smooth", "--sigma", 8, "--mode", "blocks",
           "--blocks", json.dumps([["phi_cc", 3], ["sw", 2], ["phi_cc", 2], ["sw", 3]]))
    matrix("T_phicc_freeze_sw0", 4, "truth_assisted_background_diagnostic", None,
           "--preset", "truth_phicc_sw0", "--mode", "freeze_phicc", "--iterations", 10)

    # ---------------- Priority 5: destruction and initialization methods ----------------
    for sigma in (8, 15):
        stag = f"s{sigma}"
        for sh, tag in ((3, "p3"), (6, "p6"), (10, "p10"),
                        (-3, "m3"), (-6, "m6"), (-10, "m10")):
            matrix(f"C_{stag}_shift_{tag}", 5, "truth_assisted_destruction", None,
                   "--preset", "shift", "--sigma", sigma, "--shift", sh)
        if sigma == 8:
            for amp, tag in ((0.5, "0p5"), (1.5, "1p5")):
                matrix(f"C_s8_amp_{tag}", 5, "truth_assisted_destruction", None,
                       "--preset", "amp_scale", "--sigma", 8, "--amp-scale", amp)
            for extra, tag in ((4, "4"), (8, "8")):
                matrix(f"C_s8_widen_{tag}", 5, "truth_assisted_destruction", None,
                       "--preset", "widen", "--sigma", 8, "--extra-sigma", extra)
            for amp, tag in ((0.05, "0p05"), (0.10, "0p10")):
                matrix(f"C_s8_lofreq_{tag}", 5, "truth_assisted_destruction", None,
                       "--preset", "lo_freq", "--sigma", 8, "--pert-amp", amp)
    for sigma in (6, 10, 15):
        matrix(f"C_s{sigma}_near", 5, "truth_assisted_init_method", None,
               "--preset", "smooth", "--sigma", sigma, "--smooth-mode", "nearest")
        for mode, mtag in (("reflect", "ref"), ("nearest", "near")):
            matrix(f"DVfit_s{sigma}_{mtag}", 5, "truth_assisted_init_method", None,
                   "--preset", "dv_smooth_fit", "--sigma", sigma, "--smooth-mode", mode)

    # ---------------- Priority 5/6: uniform-M0 migrations & validation ----------------
    a30 = "runs/round6-main/A30_1x10_lbfgs_eqcost/pcs_baseline/final.npz"

    def migrate(jid, priority, category, sub, *cli, dep=None, timeout_s=1800):
        args_list = ["--label", jid, "--category", category,
                     "--cutoffs", FULL_CUTOFFS, "--iterations", 10, "--plot"]
        args_list.extend(str(x) for x in cli)
        add(jid, priority, category, MIGRATE, args_list, f"migrations/{jid}",
            dependencies=dep or [], timeout_s=timeout_s)

    migrate("M_lowdim_release", 5, "paper_uniform_migration", None,
            "--checkpoint", a30)
    migrate("M_smooth_bg_s2", 5, "paper_uniform_migration", None,
            "--checkpoint", a30, "--checkpoint-smooth-sigma", 2)
    migrate("M_smooth_bg_s6", 5, "paper_uniform_migration", None,
            "--checkpoint", a30, "--checkpoint-smooth-sigma", 6)
    migrate("M_inherit_phicc_reset_sw", 5, "paper_uniform_migration", None,
            "--checkpoint", a30, "--reset-sw")
    matrix("M_alt_blocks_uniform", 5, "paper_uniform_migration", None,
           "--preset", "M0", "--mode", "blocks",
           "--blocks", json.dumps([["phi_cc", 3], ["sw", 2], ["phi_cc", 2], ["sw", 3]]))
    matrix("M_group_equal3_uniform", 5, "paper_uniform_migration", None,
           "--preset", "M0", "--trace-weight-mode", "equal3")
    matrix("M_group_surface_wells_uniform", 6, "paper_uniform_migration", None,
           "--preset", "M0", "--trace-weight-mode", "surface_wells")
    migrate("M_gn_lowdim_to_2d", 6, "paper_uniform_migration", None,
            "--lowdim-stage", "--lowdim-solver", "gn", "--lowdim-grid", "1x10",
            "--lowdim-iterations", 3, "--lowdim-fdom", 30, "--lowdim-cutoff", 10,
            timeout_s=2400)
    migrate("M_extra_lowfreq_5hz_to_30hz", 6, "extra_lowfreq", None,
            "--lowdim-stage", "--lowdim-solver", "lbfgs", "--lowdim-grid", "1x10",
            "--lowdim-iterations", 100, "--lowdim-fdom", 5, "--lowdim-cutoff", 10,
            timeout_s=3000)
    matrix("VAL_holdout3_M0", 6, "paper_uniform_validation", None,
           "--preset", "M0", "--holdout-shots", "3", "--plot", timeout_s=1800)

    # ---------------- Priority 6/7: time-lapse monitor examples ----------------
    for base, dep in (("A", "A_M0_c43"), ("C_s8", "C_s8_c43"), ("E_s8", "E_s8_c43")):
        ckpt = f"runs/round7/matrix/{dep}/pcs_baseline/final.npz"
        cat = "time_lapse_uniform_A" if base == "A" else "time_lapse_truth_assisted"
        add(f"MON_{base}", 6, cat, MONITOR,
            ["--baseline-checkpoint", ckpt, "--baseline-label", base,
             "--category", cat, "--cutoffs", FULL_CUTOFFS, "--iterations", 10],
            f"monitor/{base}", check_file="summary.json", require_final=False,
            dependencies=[dep], timeout_s=3000, require_files=["monitor_summary.json"])

    if args.phase == "main":
        jobs = [j for j in jobs if j["priority"] <= 3]
    elif args.phase == "branches":
        jobs = [j for j in jobs if 4 <= j["priority"] <= 6 and
                not j["id"].startswith("MON_")]
    elif args.phase == "monitor":
        jobs = [j for j in jobs if j["id"].startswith("MON_")]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(jobs, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")
    from collections import Counter
    print(f"wrote {args.out} jobs={len(jobs)} priorities={dict(sorted(Counter(j['priority'] for j in jobs).items()))}")


if __name__ == "__main__":
    main()
