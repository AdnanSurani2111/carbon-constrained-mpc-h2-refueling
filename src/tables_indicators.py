"""Economic and carbon indicators of the main comparison (Table "tab_indicators").

For the controllers of the main comparison, settings are selected leave-one-year-out
exactly as in analyze_v16 (cumulative accounting) and analyze_v18.monthly_aware
(monthly accounting, including the month-end value).  Per run, the hydrogen
delivered in the scoring window is DSR x demand; the scenario demand is the median of
unmet_kg / (1 - DSR) over the runs of that scenario that leave demand unmet (the
reconstruction keeps daily sales, so demand is the same for every controller).
The table reports scenario means, except grid expenditure per kilogram delivered,
which is total grid expenditure divided by total hydrogen delivered.

Writes paper/tab_indicators.tex.
"""
from __future__ import annotations

import pandas as pd

import analyze_v16 as A
from analyze_v16 import load
from analyze_v18 import _loyo_fam

PAP = A.PAP


def _cumulative() -> pd.DataFrame:
    t, _ = A.loyo(load("rev"))
    return t


def _monthly() -> pd.DataFrame:
    m = load("monthly"); a = load("monthly_aware")

    def fam(ctrl, base_ctrl, grid):
        x = a[a.ctrl == ctrl].copy()
        b = m[(m.ctrl == base_ctrl) & m.hp_s.isin(grid)].copy(); b["hp_s"] = "[0, " + b.hp_s + "]"
        return pd.concat([x, b], ignore_index=True)

    fams = {"RB-React": m[m.ctrl == "RB-React"], "RB-TOU": m[m.ctrl == "RB-TOU"],
            "MPC (tuned R)": m[m.ctrl == "MPC"], "CR-MPC": m[m.ctrl == "CR-MPC"],
            "MPC + month-end value": fam("MPC-ME", "MPC", ["0", "25", "50", "100", "200"])}
    fixed = [("PF-MPC", m[m.ctrl == "PF-MPC"]), ("Offline (feasible)", m[m.ctrl == "Offline-prefix"])]
    t, _ = _loyo_fam(m, fams, fixed)
    return t


def _indicators(t: pd.DataFrame) -> pd.DataFrame:
    t = t.copy()
    # scoring-window demand of a scenario, from runs that leave some demand unmet
    ok = t.DSR < 0.9999
    est = (t.unmet_kg / (1.0 - t.DSR)).where(ok)
    demand = est.groupby([t.year, t.seed]).transform("median")
    t["delivered_kg"] = t.DSR * demand
    g = t.groupby("label")
    return pd.DataFrame(dict(
        delivered_t=g.delivered_kg.mean() / 1e3,
        grid_MWh=g.grid_MWh.mean(),
        grid_per_kg=1e6 * g.grid_cost_MKRW.sum() / g.delivered_kg.sum(),
        renew=g.renew_share.mean(),
        curt=g.curtail_pct.mean(),
        CI=g.CI.mean(),
        DSR=g.DSR.mean()))


ROWS = [("RB-React", "RB-React"), ("RB-TOU", "RB-TOU"), ("MPC (tuned R)", "MPC (tuned $R$)"),
        ("CR-MPC", "CR-MPC"), ("MPC + month-end value", "MPC + month-end value"),
        ("PF-MPC", "PF-MPC"), ("Offline (feasible)", "Guard bound (iii)")]


def main():
    ind = {"mon": _indicators(_monthly()), "cum": _indicators(_cumulative())}
    L = [r"\begin{table}[!htbp]", r"\centering",
         r"\caption{Economic and carbon indicators of the main comparison (36 leave-one-year-out scenarios, "
         r"scoring window). H$_2$, hydrogen delivered (t); Grid, grid electricity (MWh) and grid expenditure per "
         r"kilogram delivered (KRW/kg); Wind, wind share of the electricity used (\%); Curt., wind curtailed (\%); "
         r"CI, carbon intensity of all hydrogen produced over the run (kgCO$_2$e/kgH$_2$).}",
         r"\label{tab:indicators}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
         r"\begin{adjustbox}{max width=\textwidth}\begin{tabular}{lrrrrrrcrrrrrr}", r"\toprule",
         r" & \multicolumn{6}{c}{Monthly accounting} & & \multicolumn{6}{c}{Cumulative accounting}\\",
         r"\cmidrule(lr){2-7}\cmidrule(lr){9-14}",
         r"Controller & H$_2$ & Grid & KRW/kg & Wind & Curt. & CI & & H$_2$ & Grid & KRW/kg & Wind & Curt. & CI\\",
         r"\midrule"]

    def cells(s, lab):
        if lab not in s.index:
            return "-- & -- & -- & -- & -- & --"
        r = s.loc[lab]
        return (f"{r.delivered_t:.1f} & {r.grid_MWh:.0f} & {r.grid_per_kg:.0f} & {r.renew:.1f} & "
                f"{r.curt:.1f} & {r.CI:.2f}")

    for lab, name in ROWS:
        L.append(f"{name} & {cells(ind['mon'], lab)} & & {cells(ind['cum'], lab)}\\\\")
    L += [r"\bottomrule", r"\end{tabular}\end{adjustbox}", r"\end{table}"]
    (PAP / "tab_indicators.tex").write_text("\n".join(L) + "\n", newline="\n")
    print("tab_indicators.tex written")
    for k, s in ind.items():
        print(k); print(s.round(3).to_string())


if __name__ == "__main__":
    main()
