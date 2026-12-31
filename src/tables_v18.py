"""Additional tables (run after analyze_v18.py)."""
from __future__ import annotations
import json, sys
import numpy as np
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from experiment import ROOT

OUT = ROOT / "outputs"; PAP = ROOT / "paper"; PAP.mkdir(exist_ok=True)
R = json.loads((OUT / "v18_summary.json").read_text())
R16 = json.loads((OUT / "v16_summary.json").read_text())


def _w(name, L):
    (PAP / name).write_text("\n".join(L), newline="\n")


def carbonforms():
    cf = R["carbon_forms"]
    L = [r"\begin{table}[!htbp]", r"\centering",
         r"\caption{Carbon-constraint formulations under cumulative and monthly accounting. The guard formulation is the base case. Gaps are changes of $J$ relative to the guard bound. DSR and grid energy (MWh, energy rather than expenditure) cover the scoring window, days 29--257.}",
         r"\label{tab:carbonforms}", r"\footnotesize", r"\setlength{\tabcolsep}{5pt}",
         r"\begin{adjustbox}{max width=\textwidth}\begin{tabular}{llrrcrrrcrr}", r"\toprule",
         r" & & \multicolumn{2}{c}{Cumulative bound} & & \multicolumn{3}{c}{Monthly bound} & & \multicolumn{2}{c}{Monthly CR-MPC}\\",
         r"\cmidrule(lr){3-4}\cmidrule(lr){6-8}\cmidrule(lr){10-11}",
         r"Formulation & Enforced & Gap (\%) & DSR & & Gap (\%) & DSR & Grid (MWh) & & Cost & DSR\\", r"\midrule"]
    rows = [("Guard (base case)", "hourly, no same-hour wind", "guard"),
            ("Hourly, Eq.~\\eqref{eq:cap}", "hourly", "hourly Eq. (1)"),
            ("Period-end", "period total", "period-end")]
    mc = cf["monthly"]["controllers"]["CR-MPC"]
    for nm, enf, k in rows:
        c = cf["cumulative"]["bounds"][k] if "cumulative" in cf else None
        m = cf["monthly"]["bounds"][k]
        cc = f"{c['J_vs_guard_pct']:+.3f} & {c['DSR']:.3f}" if c else "-- & --"
        on = {"guard": f"{mc['cost_guard']:.2f} & {mc['DSR_guard']:.3f}",
              "hourly Eq. (1)": f"{mc['cost_wind']:.2f} & {mc['DSR_wind']:.3f}"}.get(k, "-- & --")
        L.append(f"{nm} & {enf} & {cc} & & {m['J_vs_guard_pct']:+.2f} & {m['DSR']:.3f} & {m['grid_MWh']:.1f} & & {on}\\\\")
    L += [r"\bottomrule", r"\end{tabular}\end{adjustbox}", r"\end{table}"]
    _w("tab_carbonforms.tex", L)


def dayofmonth_supp():
    d = pd.DataFrame(R["dayofmonth"])
    wk = {0: "days 1--7", 1: "days 8--14", 2: "days 15--21", 3: "days 22--31"}
    L = [r"\begin{table}[!htbp]", r"\centering",
         r"\caption{Monthly accounting: perfect-information bounds of the three carbon formulations by week of the month "
         r"(12 scenarios, scoring window; grid electricity and unmet demand summed over all months, mean over scenarios).}",
         r"\label{tab:S_dom}", r"\small", r"\begin{tabular}{lrrrrrr}", r"\toprule",
         r" & \multicolumn{3}{c}{Grid (MWh)} & \multicolumn{3}{c}{DSR}\\", r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
         r"Week of month & Guard & Hourly & Period-end & Guard & Hourly & Period-end\\", r"\midrule"]
    for w in range(4):
        x = {f: d[(d.form == f) & (d.week == w)].iloc[0] for f in ("guard", "hourly Eq. (1)", "period-end")}
        L.append(f"{wk[w]} & " + " & ".join(f"{x[f].grid_MWh:.1f}" for f in x) + " & " +
                 " & ".join(f"{x[f].DSR:.3f}" for f in x) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    _w("S_tab_dom.tex", L)


def minload():
    """Minimum stable load.  Three modules: 12 scenarios, settings re-selected leave-one-year-out
    with identical grids under both accounting periods.  One stack: 6 scenarios, base-case
    settings transferred (cumulative only)."""
    if "milp" not in R:
        return
    rows = [("RB-React", "RB-React", "RB-React"),
            ("MPC, constant $R$ (LP)", "MPC tuned $R$ (LP)", "MPC $R{=}50$ (LP)"),
            ("CR-MPC (LP)", "CR-MPC (LP)", "CR-MPC (LP)"),
            ("MPC, constant $R$ (MILP)", "MPC tuned $R$ (MILP)", "MPC $R{=}50$ (MILP)"),
            ("CR-MPC (MILP)", "CR-MPC (MILP)", "CR-MPC (MILP)"),
            ("MPC, constant $R$ (MILP, ME)", "ME:strongest constant-reserve MPC", None),
            ("CR-MPC (MILP, ME)", "ME:CR-MPC, variants selected", None),
            ("PF-MPC (LP)", "PF-MPC (LP)", "PF-MPC (LP)"),
            ("PF-MPC (MILP)", "PF-MPC (MILP)", "PF-MPC (MILP)"),
            ("Offline (MILP), incumbent", "Offline (MILP)", "Offline (MILP)")]
    blocks, heads, sub, base = [], [], [], []
    me = {}
    cons = R.get("consolidated", {}).get("minimum load, monthly")
    if cons:                                 # month-end variants (monthly accounting only), from Table 6
        me = {"ME:" + d["label"]: dict(cost=d["cost"], J=d.get("J", float("nan")), gap_dual_pct=d["gapJ"], DSR=d["DSR"])
              for d in cons["summary"]}
    for st, per in (("milp_cum3", "cumulative"), ("milp_monthly", "monthly")):
        if st in R:
            D_ = {d["label"]: d for d in R[st]["summary"]}
            if per == "monthly":
                D_.update(me)
            blocks.append((D_, 1))
            heads.append(r"Three 1.1~MW modules"); sub.append(per + ", 12 scen.")
            base.append(f"{R[st]['base_bound_cost']:.1f}~M~KRW ({per})")
    one = R["milp"].get("n_mod=1, m=0.1")
    if one:
        blocks.append((one["rows"], 0)); heads.append(r"One 3.3~MW stack")
        sub.append("cumulative, 6 scen.")
    nb = len(blocks)
    L = [r"\begin{table}[!htbp]", r"\centering",
         r"\caption{Electrolyzer minimum-load results for three equal 1.1~MW modules ($m=20$\%) and one 3.3~MW stack ($m=10$\%). Cost (scoring-window dispatch cost) and $J$ (whole-run objective of Eq.~\eqref{eq:J}) are in M~KRW. Gap (\%) is the mean of each scenario's $J$ relative to its MILP dual bound. ME rows add the month-end inventory value (monthly accounting only). The single-stack column uses the base-case settings of each fold. The last row is the feasible incumbent of the relaxed whole-run MILP. Re-selected single-stack results are in Supplementary Section~\Sref{sec:S_mindiag}.}",
         r"\label{tab:minload}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
         r"\begin{adjustbox}{max width=\textwidth}\begin{tabular}{l" + "rrrr" * nb + "}", r"\toprule",
         " & " + " & ".join(r"\multicolumn{4}{c}{" + h + "}" for h in heads) + r"\\",
         " & " + " & ".join(r"\multicolumn{4}{c}{\emph{" + x + "}}" for x in sub) + r"\\",
         "".join(f"\\cmidrule(lr){{{2 + 4 * i}-{5 + 4 * i}}}" for i in range(nb)),
         "Controller" + " & Cost & $J$ & Gap & DSR" * nb + r"\\", r"\midrule"]
    for nm, lab_sel, lab_tr in rows:
        cells = []
        for D, sel in blocks:
            x = D.get(lab_sel if sel else lab_tr) if (lab_sel if sel else lab_tr) else None
            if x and not np.isfinite(x.get("J", float("nan"))):
                x = dict(x, J=float("nan"))
            cells.append((f"{x['cost']:.1f} & " + (f"{x['J']:.1f}" if np.isfinite(x['J']) else "--")
                          + f" & {x['gap_dual_pct']:.1f} & {x['DSR']:.3f}") if x else "-- & -- & -- & --")
        L.append(nm + " & " + " & ".join(cells) + r"\\")
        if nm in ("RB-React", "CR-MPC (MILP, ME)", "PF-MPC (MILP)"):
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}\end{adjustbox}", r"\end{table}"]
    _w("tab_minload.tex", L)


def smpc_supp():
    if "smpc36" not in R:
        return
    s = R["smpc36"]; rows = s["rows"]
    nice = {"[10, 0]": "SMPC $N=10$ (stream 1, main)", "[10, 1]": "SMPC $N=10$ (stream 2)",
            "[10, 2]": "SMPC $N=10$ (stream 3)", "25": "SMPC $N=25$"}
    L = [r"\begin{table}[!htbp]", r"\centering",
         r"\caption{Scenario MPC on all 36 scenarios: scenario count and independent scenario-sampling streams. CR-MPC vs "
         r"SMPC: mean paired cost difference with the interval conditional on the three years. Lower block: larger "
         r"scenario counts on subsets, with CR-MPC and constant-reserve MPC (settings selected leave-one-year-out) "
         r"evaluated on exactly the same scenarios; positive values mean SMPC is more expensive (mean paired "
         r"difference relative to the comparator). Solve times were measured with two runs sharing two vCPUs.}", r"\label{tab:S_smpc}",
         r"\small", r"\begin{adjustbox}{max width=\textwidth}\begin{tabular}{lrrrrrr}", r"\toprule",
         r"Controller & Cost (M KRW) & DSR & CR-MPC vs SMPC (\%) & Solve (ms) & p99 (ms) & Run (min)\\", r"\midrule"]
    for k in ("[10, 0]", "[10, 1]", "[10, 2]", "25"):
        if k not in rows: continue
        x = rows[k]; p = x["cr_vs_smpc"]
        L.append(f"{nice[k]} & {x['cost']:.2f} & {x['DSR']:.3f} & {p['mean_rel_pct']:+.2f} [{p['cc_lo']:+.2f}, {p['cc_hi']:+.2f}] & "
                 f"{x['solve_ms']:.1f} & {x['p99_ms']:.1f} & {x['run_min']:.1f}\\\\")
    L.append(r"\midrule")
    L.append(f"CR-MPC & {s['variability']['cr_mean']:.2f} & -- & -- & {s['cr_solve_ms']:.2f} & -- & {s['cr_runtime_min']:.2f}\\\\")
    L += [r"\bottomrule", r"\end{tabular}\end{adjustbox}"]
    if "smpc_conv" in R:
        C = R["smpc_conv"]
        L += [r"\\[6pt]", r"\begin{adjustbox}{max width=\textwidth}\begin{tabular}{llrrrrr}", r"\toprule",
              r"Subset & $N$ & SMPC cost & vs CR-MPC (\%) & vs MPC tuned $R$ (\%) & SMPC cheaper than CR-MPC & Solve (ms)\\",
              r"\midrule"]
        for sub in [k for k in ("12 scenarios", "3 scenarios") if k in C]:
            ks = sorted(C[sub], key=int)
            for i, k in enumerate(ks):
                x = C[sub][k]
                L.append(f"{sub if i == 0 else ''} & {k} & {x['cost']:.2f} & {x['excess_over_CR_pct']:+.2f} & "
                         f"{x['excess_over_MPCR_pct']:+.2f} & {x['wins_vs_CR']}/{x['n']} & {x['solve_ms']:.1f}\\\\")
            x = C[sub][ks[0]]
            L.append(f" & \\multicolumn{{6}}{{l}}{{CR-MPC {x['CR_cost']:.2f}, MPC tuned $R$ {x['MPCR_cost']:.2f} on the same subset}}\\\\")
            L.append(r"\midrule")
        L[-1] = r"\bottomrule"
        L += [r"\end{tabular}\end{adjustbox}"]
    L += [r"\end{table}"]
    _w("S_tab_smpc.tex", L)


def chrono_supp():
    if "chrono" not in R or "cumulative" not in R["chrono"]:
        return
    L = [r"\begin{table}[!htbp]", r"\centering",
         r"\caption{Strictly chronological check of the 2022/23 fold (12 realizations; settings selected on four "
         r"realizations of each earlier year with the reduced grid). Chronological: all wind models and climatologies "
         r"trained on data before 1 November 2022. Standard: forecasts of the main experiment, same scenarios and grid. "
         r"Mean cost (M KRW) and DSR.}", r"\label{tab:S_chrono}", r"\small", r"\begin{tabular}{lrrrrrrrr}", r"\toprule",
         r" & \multicolumn{4}{c}{Cumulative} & \multicolumn{4}{c}{Monthly}\\", r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
         r" & \multicolumn{2}{c}{Chronological} & \multicolumn{2}{c}{Standard} & \multicolumn{2}{c}{Chronological} & "
         r"\multicolumn{2}{c}{Standard}\\", r"Controller & Cost & DSR & Cost & DSR & Cost & DSR & Cost & DSR\\", r"\midrule"]
    C = R["chrono"]
    get = lambda per, key: {d["label"]: d for d in C[per][key]} if per in C else {}
    cc, cs, mc, ms = get("cumulative", "summary"), get("cumulative", "summary_loyo_2022"), get("monthly", "summary"), get("monthly", "summary_loyo_2022")
    for lab in ("RB-React", "RB-TOU", "MPC (R=0)", "MPC (tuned R)", "CR-MPC", "PF-MPC", "Offline (feasible)"):
        f = lambda D: f"{D[lab]['cost']:.2f} & {D[lab]['DSR']:.3f}" if lab in D else "-- & --"
        L.append(f"{lab} & {f(cc)} & {f(cs)} & {f(mc)} & {f(ms)}\\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    _w("S_tab_chrono.tex", L)


def estimands_supp():
    L = [r"\begin{table}[!htbp]", r"\centering",
         r"\caption{Two estimands of a cost difference (36 scenarios): mean and median of scenario-level relative "
         r"differences $100(c_A/c_B-1)$, and relative difference of mean costs $100(\bar c_A/\bar c_B-1)$; absolute mean "
         r"difference in M KRW.}", r"\label{tab:S_est}", r"\small", r"\begin{adjustbox}{max width=\textwidth}\begin{tabular}{llrrrr}", r"\toprule",
         r"Accounting & A vs B & Mean (\%) & Median (\%) & Of means (\%) & $\Delta$ (M KRW)\\", r"\midrule"]
    for st, nm in (("rev", "Cumulative"), ("monthly", "Monthly")):
        for i, e in enumerate(R["estimands"][st]):
            L.append(f"{nm if i == 0 else ''} & {e['A'].replace('CR-MPC (inventory score)', 'Inventory score')} vs {e['B']} & "
                     f"{e['mean_paired_pct']:+.2f} & {e['median_paired_pct']:+.2f} & {e['diff_of_means_pct']:+.2f} & {e['diff_MKRW']:+.2f}\\\\")
        L.append(r"\midrule")
    L[-1] = r"\bottomrule"
    L += [r"\end{tabular}\end{adjustbox}", r"\end{table}"]
    _w("S_tab_est.tex", L)


def sens_full():
    """Supplementary sensitivity table, including specific consumption."""
    sens = dict(R16["sens"]); sens.update(R.get("sens_sec", {}))
    names = {"profile=uniform": "Arrivals uniform 08--20 h", "profile=depot": "Arrivals bus-depot",
             "S_max=500.0": "Tank 500 kg", "S_max=2000.0": "Tank 2000 kg", "tariff_mult=1.3": "Tariff $\\times$1.3",
             "c_unmet=10000.0": "$c_u=10{,}000$", "c_unmet=40000.0": "$c_u=40{,}000$",
             "fill_cv=0.2": "Fill-size CV 0.2", "fill_cv=0.5": "Fill-size CV 0.5", "S_min=150.0": "Heel 150 kg",
             "SEC=50.0": "SEC 50 kWh/kg", "SEC=65.0": "SEC 65 kWh/kg"}
    order = ["profile=uniform", "profile=depot", "fill_cv=0.2", "fill_cv=0.5", "S_max=500.0", "S_max=2000.0",
             "S_min=150.0", "SEC=50.0", "SEC=65.0", "tariff_mult=1.3", "c_unmet=10000.0", "c_unmet=40000.0"]
    L = [r"\begin{sidewaystable}", r"\centering",
         r"\caption{Sensitivity (cap 4~kgCO$_2$e/kgH$_2$, $r=1.0$, cumulative accounting; 12 scenarios per variant, "
         r"leave-one-year-out). Entries: mean gap of $J$ to the feasible bound of the same variant (\%). T: settings "
         r"transferred from the base-case selection of the same fold (nearest setting of the reduced grid); R: settings "
         r"re-selected within the variant. With a different SEC the wind contract is re-sized to keep $r=1.0$.}",
         r"\label{tab:S_sens}", r"\small", r"\setlength{\tabcolsep}{2.5pt}",
         r"\begin{adjustbox}{max width=\textheight}\begin{tabular}{lrrrrrrrrrr}", r"\toprule",
         r" & RB-React & RB-TOU & MPC $R{=}0$ & \multicolumn{2}{c}{MPC tuned $R$} & \multicolumn{2}{c}{CR-MPC} & PF-MPC & "
         r"DSR$_{\mathrm{CR}}$ & DSR$_{\mathrm{bnd}}$\\", r"\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
         r"Variant & R & R & & T & R & T & R & & R & \\", r"\midrule"]
    for v in order:
        if v not in sens: continue
        R_ = {d["label"]: d for d in sens[v]["retuned"]}; T_ = {d["label"]: d for d in sens[v]["transfer"]}
        g = lambda D, l: f"{D[l]['gapJ']:.1f}" if l in D else "--"
        L.append(f"{names.get(v, v)} & {g(R_, 'RB-React')} & {g(R_, 'RB-TOU')} & {g(R_, 'MPC (R=0)')} & "
                 f"{g(T_, 'MPC (tuned R)')} & {g(R_, 'MPC (tuned R)')} & {g(T_, 'CR-MPC')} & {g(R_, 'CR-MPC')} & "
                 f"{g(R_, 'PF-MPC')} & {R_['CR-MPC']['DSR']:.3f} & {R_['Offline (feasible)']['DSR']:.3f}\\\\")
    L += [r"\bottomrule", r"\end{tabular}\end{adjustbox}", r"\end{sidewaystable}"]
    _w("S_tab_sens.tex", L)


def boundsext_supp():
    B = R["bounds_ext"]
    L = [r"\begin{table}[!htbp]", r"\centering",
         r"\caption{Upper bound on service and split inventory (offline, perfect information, 36 scenarios per "
         r"accounting period). Max-service: lexicographic solve that first minimizes unmet demand in the scoring "
         r"window and then minimizes $J$ with unmet demand held within $10^{-6}$ relative plus $10^{-3}$~kg of its "
         r"minimum. Terminal inventory is constrained to at least that of the cost-optimal bound of the same problem "
         r"(ST) or to at least the initial 500~kg (S0). Split: plant and station tanks of equal size, total capacity "
         r"(including hydrogen in transit) equal to the pooled tank, transfer capacity as shown, 6-h delivery delay, no "
         r"hydrogen in transit at the start, and hydrogen in transit at the end counted as final inventory; guard "
         r"rows (formulation iii). Cost: scoring window, M~KRW; $S_T$: final inventory (kg).}",
         r"\label{tab:S_boundsext}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
         r"\begin{adjustbox}{max width=\textwidth}\begin{tabular}{lrrrrrcrrrrr}", r"\toprule",
         r" & \multicolumn{5}{c}{Cumulative accounting} & & \multicolumn{5}{c}{Monthly accounting}\\",
         r"\cmidrule(lr){2-6}\cmidrule(lr){8-12}",
         r"Offline problem & DSR & min DSR & Unmet (t) & Cost & $S_T$ & & DSR & min DSR & Unmet (t) & Cost & $S_T$\\",
         r"\midrule"]
    keys = list(B["cumulative"]["rows"])
    for k in keys:
        cells = []
        for per in ("cumulative", "monthly"):
            x = B[per]["rows"].get(k)
            cells.append("-- & -- & -- & -- & --" if x is None or x["n"] == 0 else
                         f"{x['DSR']:.4f} & {x['DSR_min']:.3f} & {x['unmet']/1000:.2f} & {x['cost']:.2f} & {x['S_T']:.0f}")
        L.append(f"{k} & {cells[0]} & & {cells[1]}\\\\")
        if k.startswith("cost-optimal, period-end") or k.startswith("max-service, period-end, S0"):
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}\end{adjustbox}", r"\end{table}"]
    _w("S_tab_boundsext.tex", L)


def ci_other_supp():
    C = R["ci_other"]
    labs = ["RB-React", "RB-TOU", "MPC (R=0)", "MPC (tuned R)", "CR-MPC", "PF-MPC", "Offline (feasible)",
            "Offline (relaxed)"]
    names = {"Offline (feasible)": "Bound, guard rows (iii)", "Offline (relaxed)": "Bound, period-end (i)"}
    L = [r"\begin{table}[!htbp]", r"\centering",
         r"\caption{Headroom for non-electricity emissions under monthly accounting (12 scenarios, reduced grid, "
         r"settings re-selected leave-one-year-out). The electricity allowance is $CI_{\max}-CI_{\mathrm{other}}$ "
         r"per kilogram of hydrogen produced, with $CI_{\max}=4$~kgCO$_2$e/kgH$_2$ and illustrative "
         r"$CI_{\mathrm{other}}\in\{0,1,2\}$. Cost: scoring window, M~KRW; DSR in parentheses.}",
         r"\label{tab:S_ciother}", r"\footnotesize",
         r"\begin{tabular}{lrrr}", r"\toprule",
         r"Electricity allowance (kgCO$_2$e/kgH$_2$) & 4 & 3 & 2\\", r"\midrule"]
    S = {k: {x["label"]: x for x in C[f"CI_elec={k}"]["summary"]} for k in (4, 3, 2)}
    for l in labs:
        L.append(f"{names.get(l, l)} & " + " & ".join(f"{S[k][l]['cost']:.2f} ({S[k][l]['DSR']:.3f})" for k in (4, 3, 2))
                 + "\\\\")
    L.append(r"\midrule")
    for a, b in (("CR-MPC", "RB-React"), ("CR-MPC", "MPC (tuned R)")):
        cells = []
        for k in (4, 3, 2):
            pr = [p for p in C[f"CI_elec={k}"]["pairs"] if p["A"] == a and p["B"] == b][0]
            cells.append(f"{pr['mean_rel_pct']:+.1f}\\% ({pr['wins']}/{pr['n']})")
        L.append(f"{a} vs {b} & " + " & ".join(cells) + "\\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    _w("S_tab_ciother.tex", L)


def penalty_supp():
    P = R.get("penalty_monthly")
    if not P:
        return
    cus = sorted(P, key=float)
    labs = ["RB-React", "MPC (tuned R)", "CR-MPC", "MPC + month-end value", "CR-MPC + month-end value", "Offline (feasible)"]
    names = {"Offline (feasible)": "Bound, guard rows (iii)", "MPC (tuned R)": "Constant-reserve MPC"}
    L = [r"\begin{table}[!htbp]", r"\centering",
         r"\caption{Unmet-demand penalty under monthly accounting (12 scenarios, year-matched contract, reduced grids, "
         r"settings re-selected leave-one-year-out for each penalty). Mean scoring-window cost (M~KRW) with DSR in "
         r"parentheses; bottom rows: mean paired difference of CR-MPC relative to the comparator, with the number of "
         r"scenarios in which CR-MPC is cheaper.}", r"\label{tab:S_penalty}", r"\footnotesize",
         r"\begin{tabular}{l" + "r" * len(cus) + "}", r"\toprule",
         r"Penalty $c_u$ (KRW/kg) & " + " & ".join(f"{float(c):,.0f}" for c in cus) + r"\\", r"\midrule"]
    for l in labs:
        cells = []
        for c in cus:
            S = {x["label"]: x for x in P[c]["summary"]}
            cells.append(f"{S[l]['cost']:.2f} ({S[l]['DSR']:.3f})")
        L.append(names.get(l, l) + " & " + " & ".join(cells) + r"\\")
    L.append(r"\midrule")
    for a, b in (("CR-MPC", "RB-React"), ("CR-MPC", "MPC + month-end value")):
        cells = []
        for c in cus:
            pr = [p for p in P[c]["pairs"] if p["A"] == a and p["B"] == b][0]
            cells.append(f"{pr['mean_rel_pct']:+.1f}\\% ({pr['wins']}/{pr['n']})")
        L.append(f"CR-MPC vs {b} & " + " & ".join(cells) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    _w("S_tab_penalty.tex", L)


def harmonise_terms():
    """One name per bound in every generated table (guard bound = formulation iii)."""
    for f in PAP.glob("*.tex"):
        s = f.read_text(); s0 = s
        for a, b in (("Offline (feasible)", "Guard bound (iii)"), ("Offline (relaxed)", "Period-end bound (i)"),
                     ("constraint-feasible offline bound", "guard bound"), ("feasible offline bound", "guard bound"),
                     ("feasible bound", "guard bound"), ("Feasible bound", "Guard bound"),
                     ("(R=0)", "($R=0$)"), ("(tuned R)", "(tuned $R$)"), ("(N=10)", "($N=10$)"),
                     (" & -0.0 & ", " & 0.0 & "), ("& +0.000 &", "& 0.000 &"), ("& +0.00 &", "& 0.00 &"), (" & -0.00 & ", " & 0.00 & ")):
            s = s.replace(a, b)
        if s != s0:
            f.write_text(s, newline="\n")


def caption_punctuation():
    """Replace semicolons in caption and note lines by commas (inside parentheses) or sentence breaks."""
    def fix_text(t):
        out, depth, i = [], 0, 0
        while i < len(t):
            ch = t[i]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth = max(0, depth - 1)
            if ch == ";" and i + 1 < len(t) and t[i + 1] == " " and (i == 0 or t[i - 1] != "\\"):
                if depth > 0:
                    out.append(","); i += 1; continue
                nxt = t[i + 2:i + 3]
                out.append(". " + nxt.upper()); i += 3; continue
            out.append(ch); i += 1
        return "".join(out)
    for f in PAP.glob("*tab_*.tex"):
        s0 = f.read_text(); lines = []
        for ln in s0.split("\n"):
            if "&" in ln or "tabular" in ln:
                lines.append(ln); continue
            parts = ln.split("$")
            for k in range(0, len(parts), 2):
                parts[k] = fix_text(parts[k])
            lines.append("$".join(parts))
        s = "\n".join(lines)
        if s != s0:
            f.write_text(s, newline="\n")


def event_main():
    E = R["event_ext"]
    L = [r"\begin{table}[!htbp]", r"\centering",
         r"\caption{Event-level check over 36 leave-one-year-out scenarios of the reconstructed demand. Vehicles do not wait, and incomplete fills receive less than their requested hydrogen. Re-selected settings are chosen on the event-level runs, transferred settings are those chosen on the hourly plant. Incomplete fills and episodes (runs of hours with an incomplete fill) refer to re-selected settings.}",
         r"\label{tab:event}", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}",
         r"\begin{adjustbox}{max width=\textwidth}\begin{tabular}{lrrrrr}", r"\toprule",
         r" & & \multicolumn{2}{c}{DSR event} & & \\", r"\cmidrule(lr){3-4}",
         r"Controller & DSR hourly & Re-selected & Transferred & Incomplete fills (\%) & Episodes/run\\"]
    for per, title in (("monthly", "Monthly accounting"), ("cumulative", "Cumulative accounting")):
        if per not in E:
            continue
        L += [r"\midrule", rf"\multicolumn{{6}}{{l}}{{\emph{{{title}}}}}\\"]
        rows = {r["label"]: r for r in E[per]["rows"]}
        for lab in ("RB-React", "MPC (tuned R)", "CR-MPC", "PF-MPC"):
            x = rows[lab]
            L.append(f"{lab} & {x['hourly_DSR']:.3f} & {x['re_ev_mass_DSR']:.3f} & {x['tr_ev_mass_DSR']:.3f} & "
                     f"{x['re_ev_incomplete_pct']:.2f} & {x['re_ev_episodes']:.1f}\\\\")
    L += [r"\bottomrule", r"\end{tabular}\end{adjustbox}", r"\end{table}"]
    _w("tab_event_main.tex", L)


if __name__ == "__main__":
    for f in (carbonforms, dayofmonth_supp, minload, smpc_supp, chrono_supp, estimands_supp, sens_full,
              boundsext_supp, ci_other_supp, penalty_supp, event_main):
        try:
            f(); print("ok", f.__name__)
        except KeyError as e:
            print("skip", f.__name__, e)
    harmonise_terms()
    caption_punctuation()
