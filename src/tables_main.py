"""Compact main-text tables (the full versions written by analyze_v16.py go to the
Supplementary Material).  Run after analyze_v16.py."""
from __future__ import annotations
import json
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from experiment import ROOT

OUT = ROOT / "outputs"; PAP = ROOT / "paper"; PAP.mkdir(exist_ok=True)


def _pt(p):
    return "$<$0.001" if p < 1e-3 else f"{p:.3f}"


def pairs_main(res):
    want = [("CR-MPC", "RB-React"), ("CR-MPC", "RB-TOU"), ("CR-MPC", "SMPC (N=10)"), ("CR-MPC", "MPC (tuned R)"),
            ("MPC (tuned R)", "MPC (R=0)"), ("CR-MPC (inventory score)", "CR-MPC")]
    want_m = [("CR-MPC", "RB-React"), ("CR-MPC", "RB-TOU"), ("CR-MPC", "MPC (tuned R)"), ("CR-MPC", "MPC (R=0)"),
              ("CR-MPC", "SMPC (N=10)"), ("MPC (tuned R)", "RB-React"), ("MPC + month-end value", "MPC (tuned R)"), ("MPC + month-end value", "CR-MPC"),
              ("CR-MPC + month-end value", "MPC + month-end value")]
    f18 = OUT / "v18_summary.json"
    est = json.loads(f18.read_text()).get("estimands", {}) if f18.exists() else {}
    def dom(stage, a, b):
        for e in est.get(stage, []):
            if e["A"] == a and e["B"] == b:
                return f"{e['diff_of_means_pct']:+.2f}"
        C = {x["label"]: x["cost"] for x in res[stage]["summary"]}       # relative difference of mean costs
        if stage == "monthly" and f18.exists():
            C.update({x["label"]: x["cost"] for x in json.loads(f18.read_text()).get("monthly_aware", {}).get("summary", [])})
        if a in C and b in C:
            return f"{100 * (C[a] / C[b] - 1):+.2f}"
        return "--"
    L = [r"\begin{table}[!htbp]", r"\centering",
         r"\caption{Key paired cost comparisons over 36 leave-one-year-out scenarios. Costs are scoring-window dispatch costs. $\Delta$ is the mean over scenarios of $100(c_A/c_B-1)$, so negative values mean that A is cheaper. $\Delta_{\bar c}$ is the relative difference of mean costs, $100(\bar c_A/\bar c_B-1)$. CI$_{\mid\mathrm{yr}}$ and CI$_{\mathrm{yr}}$ are 95\% intervals conditional on the three years and two-level, respectively. $W$ counts the scenarios in which A is cheaper. ME, month-end value.}",
         r"\label{tab:loyopairs}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
         r"\begin{adjustbox}{max width=\textwidth}\begin{tabular}{lrrrrrr}", r"\toprule",
         r"A vs B & $\Delta$ (\%) & $\Delta_{\bar c}$ (\%) & CI$_{\mid\mathrm{yr}}$ & CI$_{\mathrm{yr}}$ & W, $p$ & by year (\%)\\"]
    for stage, title, ww, key in (("monthly", "Monthly accounting", want_m, "pairs"), ("rev", "Cumulative accounting (benchmark)", want, "pairs")):
        P = {(p["A"], p["B"]): p for p in res[stage][key]}
        if stage == "monthly" and f18.exists():
            P.update({(p["A"], p["B"]): p for p in json.loads(f18.read_text()).get("monthly_aware", {}).get("pairs", [])})
        L += [r"\midrule", r"\multicolumn{7}{l}{\emph{" + title + r"}}\\"]
        for a, b in ww:
            if (a, b) not in P: continue
            x = P[(a, b)]
            py = ", ".join(f"{v:+.1f}" for v in x["per_year"].values())
            nm = lambda z: z.replace("CR-MPC (inventory score)", "Inventory score").replace(" + month-end value", " + ME")
            L.append(f"{nm(a)} vs {nm(b)} & {x['mean_rel_pct']:+.2f} & "
                     f"{dom(stage, a, b)} & "
                     f"[{x['cc_lo']:+.2f}, {x['cc_hi']:+.2f}] & [{x['ci_lo']:+.2f}, {x['ci_hi']:+.2f}] & "
                     f"{x['wins']}/{x['n']}, {_pt(x['p'])} & {py}\\\\")
    L += [r"\bottomrule", r"\end{tabular}\end{adjustbox}", r"\end{table}"]
    (PAP / "tab_pairs_main.tex").write_text("\n".join(L), newline="\n")


def coverage_main():
    dg = pd.read_csv(OUT / "v16_reserve_diag.csv", dtype={"hp_s": str})
    rows = [("CR-MPC, $\\alpha=0.05$", "CR-MPC", "0.05", "0.95", True), ("CR-MPC, $\\alpha=0.02$", "CR-MPC", "0.02", "0.98", True),
            ("Inventory score, $\\alpha=0.05$", "CR-INV", "0.05", "0.95", False), ("Constant $R=50$~kg", "MPC", "50", "--", True)]
    L = [r"\begin{table}[!htbp]", r"\centering",
         r"\caption{Reserve diagnostics pooled over the 36 scenarios (descriptive; consecutive horizons overlap). Score: "
         r"share of issue times whose score~\eqref{eq:score} did not exceed the reserve; inventory: the same for the realized "
         r"open-loop inventory error of the committed plan. Breach: hours ending below $\Smin+R_{t,0}$. Full table: Supplementary Table~S4.}",
         r"\label{tab:coverage}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
         r"\begin{adjustbox}{max width=\textwidth}\begin{tabular}{llrrrrrrr}", r"\toprule",
         r"Reserve & Target & \multicolumn{2}{c}{Score, lead} & \multicolumn{2}{c}{Inventory, lead} & $\bar R_{24}$ & Breach & "
         r"$P(u\mid$br.$)$\\", r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
         r" & & 1 h & 48 h & 1 h & 48 h & (kg) & (\% h) & \\", r"\midrule"]
    for name, c, h, tgt, sc in rows:
        x = dg[(dg.ctrl == c) & (dg.hp_s == h)].iloc[0]
        s1 = f"{x.covsc_L1:.3f}" if sc else "--"; s48 = f"{x.covsc_L48:.3f}" if sc else "--"
        pu = f"{x.P_unmet_given_breach:.2f}" if pd.notna(x.P_unmet_given_breach) else "--"
        L.append(f"{name} & {tgt} & {s1} & {s48} & {x.covinv_L1:.3f} & {x.covinv_L48:.3f} & {x.Rmean_L24:.0f} & "
                 f"{x.breach_pct:.1f} & {pu}\\\\")
    L += [r"\bottomrule", r"\end{tabular}\end{adjustbox}", r"\end{table}"]
    (PAP / "tab_coverage_main.tex").write_text("\n".join(L), newline="\n")


def event_main(res):
    E = {d["label"]: d for d in res["event_detail"]}
    L = [r"\begin{table}[!htbp]", r"\centering",
         r"\caption{Event-level service check over 36 leave-one-year-out scenarios under cumulative accounting. Vehicles do not wait; incomplete fills receive less than their requested hydrogen. Episodes are runs of hours with an incomplete fill.}",
         r"\label{tab:event}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
         r"\begin{adjustbox}{max width=\textwidth}\begin{tabular}{lrrrrr}", r"\toprule",
         r"Controller & DSR hourly & DSR event & Incomplete fills (\%) & of commercial (\%) & Episodes/run\\", r"\midrule"]
    for lab in ("RB-React", "MPC (tuned R)", "CR-MPC", "PF-MPC"):
        x = E[lab]
        L.append(f"{lab} & {x['hourly_DSR']:.3f} & {x['ev_mass_DSR']:.3f} & {x['ev_incomplete_pct']:.2f} & "
                 f"{x['ev_incomplete_bus_pct']:.2f} & {x['ev_episodes']:.1f}\\\\")
    L += [r"\bottomrule", r"\end{tabular}\end{adjustbox}", r"\end{table}"]
    (PAP / "tab_event_main.tex").write_text("\n".join(L), newline="\n")


def tiebreak_main(res):
    T = res["tiebreak"]
    f18 = OUT / "v18_summary.json"
    ST = json.loads(f18.read_text()).get("strongest", {}) if f18.exists() else {}
    L = [r"\begin{table}[!htbp]", r"\centering",
         r"\caption{Effect of the tie-break among equal-price hours under monthly and cumulative accounting. ``Defer'' postpones purchases (base case); ``advance'' brings them forward. Costs are mean scoring-window dispatch costs in M~KRW, with DSR in parentheses.}",
         r"\label{tab:tiebreak}",
         r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
         r"\begin{adjustbox}{max width=\textwidth}\begin{tabular}{llrrrr}", r"\toprule",
         r"Accounting & Tie-break & MPC $R{=}0$ & MPC tuned $R$ & CR-MPC & PF-MPC\\", r"\midrule"]
    for name in ("monthly", "cumulative"):
        for tb in ("defer", "advance"):
            S = T[name][tb]
            c = lambda l: f"{S[l]['cost']:.1f} ({S[l]['DSR']:.3f})"
            L.append(f"{name.capitalize() if tb == 'defer' else ''} & {tb} & {c('MPC (R=0)')} & {c('MPC (tuned R)')} & "
                     f"{c('CR-MPC')} & {c('PF-MPC')}\\\\")
        if name in ST:
            S2 = {x["label"]: x for x in ST[name]["summary"]}
            c2 = lambda l: f"{S2[l]['cost']:.1f} ({S2[l]['DSR']:.3f})"
            L.append(f" & selected$^{{a}}$ & -- & {c2('MPC, all variants selected')} & "
                     f"{c2('CR-MPC, all variants selected')} & --\\\\")
        L.append(r"\midrule")
    L[-1] = r"\bottomrule"
    L += [r"\end{tabular}\end{adjustbox}",
          r"\\[2pt]\raggedright\footnotesize RB-React / guard bound: 112.8 / 103.8 (monthly), 51.4 / 43.2 (cumulative). "
          r"$^{a}$Tie-break rule, reserve and (monthly only) month-end value selected together leave-one-year-out; "
          r"the MPC entry is the strongest tested constant-reserve implementation.",
          r"\end{table}"]
    (PAP / "tab_tiebreak_main.tex").write_text("\n".join(L), newline="\n")


def regimes_main(res):
    rows = [("Cumulative, matched contract", "rev"), ("Cap 2~kgCO$_2$e/kgH$_2$ (cumulative)", "rev2"),
            ("Fixed wind contract (cumulative)", "fixedcap")]
    L = [r"\begin{table}[!htbp]", r"\centering",
         r"\caption{Further operating regimes (36 leave-one-year-out scenarios each; monthly accounting in Table~\ref{tab:loyo}): mean scoring-window cost (M KRW) and, in "
         r"parentheses, gap of $J$ to the feasible bound of the same regime (\%).}", r"\label{tab:regimes}",
         r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
         r"\begin{adjustbox}{max width=\textwidth}\begin{tabular}{lrrrrrr}", r"\toprule",
         r"Regime & RB-React & MPC $R{=}0$ & MPC tuned $R$ & CR-MPC & Bound & DSR CR / bound\\", r"\midrule"]
    for name, k in rows:
        S = {d["label"]: d for d in res[k]["summary"]}
        c = lambda l: f"{S[l]['cost']:.1f} ({S[l]['gapJ']:.1f})"
        L.append(f"{name} & {c('RB-React')} & {c('MPC (R=0)')} & {c('MPC (tuned R)')} & {c('CR-MPC')} & "
                 f"{S['Offline (feasible)']['cost']:.1f} & {S['CR-MPC']['DSR']:.3f} / {S['Offline (feasible)']['DSR']:.3f}\\\\")
    L += [r"\bottomrule", r"\end{tabular}\end{adjustbox}", r"\end{table}"]
    (PAP / "tab_regimes_main.tex").write_text("\n".join(L), newline="\n")


def loyo_both(res):
    """Main comparison: cumulative (flexibility benchmark) and monthly (operational rules) side by side."""
    C = {d["label"]: d for d in res["rev"]["summary"]}; M = {d["label"]: d for d in res["monthly"]["summary"]}
    f18 = OUT / "v18_summary.json"
    ma = json.loads(f18.read_text()).get("monthly_aware") if f18.exists() else None
    if ma:
        M.update({d["label"]: d for d in ma["summary"] if "month-end" in d["label"]})
    order = ["RB-React", "RB-TOU", "MPC (R=0)", "SMPC (N=10)", "MPC (tuned R)", "CR-MPC",
             "MPC + month-end value", "CR-MPC + month-end value", "PF-MPC",
             "PF-MPC + month-end value", "Offline (feasible)", "Offline (relaxed)"]
    names = {"Offline (feasible)": "Bound, guard rows (iii)", "Offline (relaxed)": "Bound, period-end (i)",
             "CR-MPC": "CR-MPC"}
    L = [r"\begin{table}[!htbp]", r"\centering",
         r"\caption{Leave-one-year-out controller comparison at 4~kgCO$_2$e/kgH$_2$ under monthly accounting and cumulative accounting (benchmark), with a year-matched wind contract (36 test scenarios each). Cost (dispatch cost), Grid (grid expenditure), both in M~KRW, Unmet (t) and DSR cover the scoring window, days 29--257, for every row; Gap is the mean gap of the whole-run objective $J$ (days 1--257, Eq.~\eqref{eq:J}) to the guard bound.}",
         r"\label{tab:loyo}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
         r"\begin{adjustbox}{max width=\textwidth}\begin{tabular}{lrrrrrcrrrrr}", r"\toprule",
         r" & \multicolumn{5}{c}{Monthly accounting} & & \multicolumn{5}{c}{Cumulative accounting (benchmark)}\\",
         r"\cmidrule(lr){2-6}\cmidrule(lr){8-12}",
         r"Controller & Cost & Gap (\%) & Grid & Unmet & DSR & & Cost & Gap (\%) & Grid & Unmet & DSR\\", r"\midrule"]
    for lab in order:
        if lab not in C and lab not in M: continue
        c = C.get(lab); m = M.get(lab)
        cc = (f"{c['cost']:.2f} & {c['gapJ']:.1f} & {c['grid']:.2f} & {c['unmet'] / 1e3:.3f} & {c['DSR']:.3f}") if c else "-- & -- & -- & -- & --"
        mm = (f"{m['cost']:.2f} & {m['gapJ']:.1f} & {m['grid']:.2f} & {m['unmet'] / 1e3:.3f} & {m['DSR']:.3f}") if m else "-- & -- & -- & -- & --"
        L.append(f"{names.get(lab, lab)} & {mm} & & {cc}\\\\")
        if lab in ("RB-TOU", "CR-MPC", "CR-MPC + month-end value", "PF-MPC + month-end value"):
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}\end{adjustbox}", r"\end{table}"]
    (PAP / "tab_loyo_main.tex").write_text("\n".join(L), newline="\n")


def consolidated_main(res):
    f18 = OUT / "v18_summary.json"
    C = json.loads(f18.read_text()).get("consolidated") if f18.exists() else None
    if not C:
        return
    regs = [k for k in ("monthly, fixed contract", "monthly, year-matched", "cumulative, year-matched",
                        "minimum load, monthly", "minimum load, cumulative") if k in C]
    head = {"monthly, fixed contract": r"\shortstack{Monthly\\fixed contract}",
            "monthly, year-matched": r"\shortstack{Monthly\\year-matched}",
            "cumulative, year-matched": r"\shortstack{Cumulative\\year-matched}",
            "minimum load, monthly": r"\shortstack{Min.\ load$^{b}$\\monthly}",
            "minimum load, cumulative": r"\shortstack{Min.\ load$^{b}$\\cumulative}"}
    variants = {"monthly, fixed contract": "TB, ME", "monthly, year-matched": "TB, ME", "cumulative, year-matched": "TB",
                "minimum load, monthly": "LP/MILP, ME", "minimum load, cumulative": "LP/MILP"}
    rows = [("RB-React", "RB-React"), ("MPC (tuned R)", "Constant-reserve MPC, base"), ("CR-MPC", "CR-MPC, base"),
            ("strongest constant-reserve MPC", "Strongest constant-reserve MPC$^{a}$"),
            ("CR-MPC, variants selected", "CR-MPC, same selection$^{a}$"), ("bound", "Offline bound")]
    L = [r"\begin{table}[!htbp]", r"\centering",
         r"\caption{CR-MPC versus the strongest tested constant-reserve MPC in five regimes (36 scenarios; 12 with the minimum load). Costs are mean scoring-window dispatch costs (days 29--257, M~KRW) with DSR in parentheses. Percentages are mean paired cost differences of CR-MPC relative to the strongest constant-reserve MPC (negative: CR-MPC cheaper); parentheses give the scenarios in which CR-MPC is cheaper. The fixed contract is described in Section~\ref{sec:carbon}.}",
         r"\label{tab:strongest}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
         r"\begin{adjustbox}{max width=\textwidth}\begin{tabular}{l" + "r" * len(regs) + "}", r"\toprule",
         " & " + " & ".join(head[k] for k in regs) + r"\\", r"\midrule"]
    for lab, name in rows:
        cells = []
        for k in regs:
            S = {x["label"]: x for x in C[k]["summary"]}
            cells.append(f"{S[lab]['cost']:.1f} ({S[lab]['DSR']:.3f})" if lab in S else "--")
        L.append(name + " & " + " & ".join(cells) + r"\\")
        if lab in ("CR-MPC", "CR-MPC, variants selected"):
            L.append(r"\midrule")
    for key, name in (("CR-MPC vs strongest constant-reserve MPC", "CR-MPC, base (\\%)"),
                      ("CR-MPC, variants selected vs strongest constant-reserve MPC", "CR-MPC, same selection (\\%)")):
        cells = []
        for k in regs:
            p = C[k]["pairs"][key]
            cells.append(f"{p['mean_rel_pct']:+.1f} ({p['wins']}/{p['n']})")
        L.append(name + " & " + " & ".join(cells) + r"\\")
    L.append("Variants selected & " + " & ".join(variants[k] for k in regs) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}\end{adjustbox}",
          r"\\[2pt]\raggedright\footnotesize $^{a}$Strongest among the implementation variants evaluated in that regime under the same leave-one-year-out rule, not an exhaustive search over MPC designs; reserve and variants selected "
          r"together leave-one-year-out (TB: tie-break among equal-price hours; ME: month-end inventory value; LP/MILP: "
          r"planner with or without the minimum load). $^{b}$Three 1.1~MW modules, 20\% minimum load (dead-band "
          r"abstraction); the base implementations use the LP planner, so in these columns the CR-MPC base row also reflects LP versus MILP planning, not only the reserve rule. With both on the LP planner (base rows), the mean paired difference is 0.0\% (monthly; CR-MPC cheaper in 8 of 12 scenarios) and $+0.7$\% (cumulative; 1 of 12); with both on the MILP planner, see the same-selection row. Bound: feasible incumbent of the relaxed whole-run MILP.",
          r"\end{table}"]
    (PAP / "tab_strongest.tex").write_text("\n".join(L), newline="\n")


def supplementary_versions():
    """Full tables for the Supplementary Material: relabel to avoid clashes with the main text."""
    for f, newlab in (("tab_loyo.tex", "tab:S_loyo"), ("tab_loyopairs.tex", "tab:S_pairs"), ("tab_coverage.tex", "tab:S_coverage"),
                      ("tab_tiebreak.tex", "tab:S_tiebreak"), ("tab_event.tex", "tab:S_event"),
                      ("tab_sens.tex", "tab:S_sens"), ("tab_regimes.tex", "tab:S_regimes")):
        s = (PAP / f).read_text()
        import re
        s = re.sub(r"\\label\{[^}]*\}", r"\\label{" + newlab + "}", s, count=1)
        s = s.replace(r"score~\eqref{eq:score}", "score (Eq. 12 of the main text)")
        (PAP / ("S_" + f)).write_text(s, newline="\n")


def harmonise_terms():
    """One name per bound in every generated table (guard bound = formulation iii)."""
    for f in PAP.glob("*.tex"):
        s = f.read_text(); s0 = s
        for a, b in (("Offline (feasible)", "Guard bound (iii)"), ("Offline (relaxed)", "Period-end bound (i)"),
                     ("constraint-feasible offline bound", "guard bound"), ("feasible offline bound", "guard bound"),
                     ("feasible bound", "guard bound"), ("Feasible bound", "Guard bound"),
                     ("(R=0)", "($R=0$)"), ("(tuned R)", "(tuned $R$)"), ("(N=10)", "($N=10$)"),
                     (" & -0.0 & ", " & 0.0 & "), ("& +0.000 &", "& 0.000 &"), ("& +0.00 &", "& 0.00 &")):
            s = s.replace(a, b)
        if s != s0:
            f.write_text(s, newline="\n")


if __name__ == "__main__":
    res = json.loads((OUT / "v16_summary.json").read_text())
    for fn in (lambda: consolidated_main(res), lambda: pairs_main(res), coverage_main, lambda: tiebreak_main(res),
               lambda: regimes_main(res), lambda: loyo_both(res)):
        try:
            fn()
        except (KeyError, FileNotFoundError) as e:          # partial runs: stage not available
            print(f"skipped a table: input not available ({type(e).__name__}: {e})")
    print("main tables written")
    harmonise_terms()
