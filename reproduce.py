"""Reproduce the tables and reported numbers of the paper.

Usage (from the repository root):
    python reproduce.py                 # analyses and tables from the cached results (minutes)
    python reproduce.py --rerun         # also re-run any missing simulation (days on two cores)
    python reproduce.py --rerun --stages rev monthly   # selected stages; later steps that need
                                                       # other stages are skipped with a message

Before anything runs, the input data and (without --rerun) the cached results are
checked against MANIFEST.sha256, and the script stops with a list of the missing
files if the artifact is incomplete. After a complete run, the regenerated LaTeX
tables in paper/ are compared with the checksums of the tables used in the article.

Cached results live in outputs/ (one JSON per run in outputs/runs/ and one CSV per
stage); a simulation is skipped when its result file exists, so --rerun only computes
what is missing. Delete outputs/runs/ and outputs/*_results.csv to recompute everything.
"""
from __future__ import annotations
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
SIM_STAGES = ["rev", "monthly", "rev2", "event", "fixedcap", "tiebreak", "tiebreak_monthly", "tiebreak_event",
              "sens", "map", "cr2", "smpcN",
              # additional stages
              "windguard_monthly", "windguard", "windguard_bounds", "milp", "smpc36", "chrono", "chrono_monthly",
              "sens_sec", "monthly_aware", "smpc_monthly", "milp_monthly", "complete_months",
              "bounds_ext", "ci_other", "bounds_ci", "fixedcap_monthly", "fixedcap_aware", "smpc_conv", "milp_cum3",
              "fixedcap_tiebreak", "penalty_monthly", "milp_hint", "bounds_fixed",
              "split_fixed", "smpc_n100", "milp_monthly_me",
              "milp_pf_bin", "milp_cr_alpha", "milp_pf_long", "milp_cr_alpha_hi", "milp_single_sel", "minload_topup", "ef_sens", "ef_sens_lci", "event_monthly"]


# Downstream steps and the stages whose results they need.  With a partial --stages run,
# a step whose inputs are missing is skipped with a message instead of failing.
STEPS = [("forecast_eval.py", []),
         ("analyze_v16.py", ["rev"]),
         ("analyze_v18.py", ["rev", "monthly"]),
         ("tables_main.py", ["rev", "monthly", "event", "tiebreak", "tiebreak_monthly", "tiebreak_event"]),
         ("tables_v18.py", ["rev", "monthly"]),
         ("analyze_mr.py", ["rev", "monthly"]),
         ("analyze_mr2.py", ["rev", "monthly"]),
         ("tables_indicators.py", ["rev", "monthly"]),
         ("analyze_tariff.py", ["rev", "monthly", "tiebreak", "tiebreak_monthly", "monthly_aware", "rb_ext",
                                "eul", "eul_monthly", "eul_tiebreak", "eul_tiebreak_monthly", "eul_aware"]),
         ("tables_supp.py", ["rev", "monthly"])]


def run(args):
    print(">>", " ".join(args), flush=True)
    subprocess.run([sys.executable, *args], cwd=SRC, check=True)


def preflight(rerun: bool, partial: bool):
    sys.path.insert(0, str(ROOT / "scripts"))
    from check_artifact import check
    print("Checking the artifact against MANIFEST.sha256")
    if not check(["data"]):
        sys.exit("\nThe input data are missing or altered, so nothing can be reproduced. "
                 "See data/README.md for the sources, file names, columns and checksums.")
    if not rerun and not check(["results"]) and not partial:
        sys.exit("\nThe cached results are missing or altered. Unpack the complete archive "
                 "(outputs/ with runs/ and the stage CSV files), or recompute them with "
                 "'python reproduce.py --rerun' (several days on two cores), or pass --partial "
                 "to regenerate only what the available results allow.")


def compare_tables():
    sys.path.insert(0, str(ROOT / "scripts"))
    from check_artifact import check
    print("\nComparing the regenerated tables with those used in the article")
    return check(["tables"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rerun", action="store_true", help="run (missing) simulations")
    ap.add_argument("--stages", nargs="*", default=SIM_STAGES)
    ap.add_argument("--partial", action="store_true",
                    help="continue with incomplete cached results and skip the steps that need them")
    a = ap.parse_args()
    preflight(a.rerun, a.partial)
    for d in ("outputs/runs", "paper"):
        (ROOT / d).mkdir(parents=True, exist_ok=True)
    if a.rerun:
        run(["run_experiments.py", *a.stages])
        if set(a.stages) >= {"rev", "monthly"}:
            run(["tiebreak_check.py"])
            run(["minload_diag.py"])
    done, skipped = [], []
    for script, needs in STEPS:
        missing = [st for st in needs if not (ROOT / "outputs" / f"{st}_results.csv").exists()]
        if missing:
            skipped.append(f"{script} (needs stages: {', '.join(missing)})"); continue
        try:
            run([script]); done.append(script)
        except subprocess.CalledProcessError:
            skipped.append(f"{script} (failed; see the error message above)")
    print("\ncompleted:", ", ".join(done) or "-")
    if skipped:
        print("skipped:\n  " + "\n  ".join(skipped))
        print("Run the missing stages with:  python reproduce.py --rerun --stages <stage> ...")
        if not a.partial:
            sys.exit(1)
    else:
        print("done: tables in paper/, numbers in outputs/v16_summary.json and outputs/v18_summary.json")
        if not compare_tables():
            sys.exit(1)


if __name__ == "__main__":
    main()
