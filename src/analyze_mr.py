"""
Leave-one-resource-year-out (LOYO) analysis of the RMR-MPC experiments against the
published baselines (outputs/*.csv), with the selection rule of the paper: for each
held-out wind year, every controller family uses the setting that minimizes the mean
scoring-window dispatch cost on the other two years.

Writes outputs/mr_summary.json and the LaTeX tables paper/tab_mr_main.tex.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
YEARS = [2020, 2021, 2022]


def load_csv(*names):
    d = pd.concat([pd.read_csv(OUT / n) for n in names], ignore_index=True)
    d["hp"] = d["hp"].astype(str)
    d["cfg"] = d["cfg"].astype(str)
    return d


def load_mr(cfg: dict):
    rows = []
    for f in (OUT / "runs_mr").glob("*.json"):
        m = json.loads(f.read_text())
        if m["cfg"] == cfg:
            m["hp"] = str(m["hp"]); m["cfg"] = str(m["cfg"])
            rows.append(m)
    return pd.DataFrame(rows)


def cfg_match(d, cfg: dict):
    """Rows whose cfg dict equals cfg (key order in the CSV strings varies)."""
    import ast
    ok = d["cfg"].map(lambda s: ast.literal_eval(s) == cfg)
    return d[ok]


def loyo(d, ctrl, metric="total_cost_MKRW", hps=None):
    """Per held-out year, the setting with the lowest mean `metric` on the other years.
    Returns the held-out rows (year, seed) with the selected setting and the choices."""
    x = d[d.ctrl == ctrl]
    if hps is not None:
        x = x[x.hp.isin(hps)]
    if x.empty:
        return None, {}
    out, sel = [], {}
    for y in YEARS:
        tr = x[x.year != y]
        if tr.empty or set(tr.year) != set(YEARS) - {y}:
            return None, {}
        # only settings run on every training scenario
        cnt = tr.groupby("hp").size(); full = cnt[cnt == cnt.max()].index
        mean = tr[tr.hp.isin(full)].groupby("hp")[metric].mean()
        hp = mean.idxmin(); sel[y] = hp
        out.append(x[(x.year == y) & (x.hp == hp)])
    if any(o.empty for o in out):
        return None, {}
    r = pd.concat(out).set_index(["year", "seed"]).sort_index()
    return r, sel


def fixed(d, ctrl):
    x = d[d.ctrl == ctrl]
    return x.set_index(["year", "seed"]).sort_index() if len(x) else None


def pair(a, b, col="total_cost_MKRW"):
    """Mean over scenarios of 100 (a/b - 1), per-year means, wins of a, and the
    relative difference of mean costs."""
    j = a[[col]].join(b[[col]], lsuffix="_a", rsuffix="_b", how="inner")
    r = 100 * (j[col + "_a"] / j[col + "_b"] - 1)
    py = r.groupby(level=0).mean()
    ym = py.values
    # exact two-sided sign-flip test over the (independent) wind years; with 3 years min p = 0.25
    flips = np.array(np.meshgrid(*[[-1, 1]] * len(ym))).reshape(len(ym), -1).T
    p_year = float((np.abs((flips * ym).mean(1)) >= abs(ym.mean()) - 1e-12).mean())
    out = dict(mean=float(r.mean()), per_year=[round(float(py.get(y, np.nan)), 2) for y in YEARS],
               wins=int((r < 0).sum()), n=int(len(r)), p_year=p_year,
               rel_mean=float(100 * (j[col + "_a"].mean() / j[col + "_b"].mean() - 1)))
    if col == "total_cost_MKRW" and "J_adj_MKRW" in a and "J_adj_MKRW" in b:
        ja = a[["J_adj_MKRW"]].join(b[["J_adj_MKRW"]], lsuffix="_a", rsuffix="_b", how="inner")
        out["mean_Jadj"] = float((100 * (ja.J_adj_MKRW_a / ja.J_adj_MKRW_b - 1)).mean())
    return out


def boot2(a, b, col="total_cost_MKRW", B=4000, seed=0):
    """Two-level bootstrap (years, then realizations within year) of the mean paired %."""
    j = a[[col]].join(b[[col]], lsuffix="_a", rsuffix="_b", how="inner")
    r = (100 * (j[col + "_a"] / j[col + "_b"] - 1))
    g = {y: r.xs(y, level=0).values for y in r.index.get_level_values(0).unique()}
    ys = list(g); rng = np.random.default_rng(seed); est = []
    for _ in range(B):
        yy = rng.choice(ys, len(ys))
        est.append(np.mean([rng.choice(g[y], len(g[y])).mean() for y in yy]))
    return [float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))]


def summarize(rows: dict, bound):
    """Mean cost, DSR, J and gap of J to the bound for a dict name -> held-out rows."""
    S = {}
    for nm, r in rows.items():
        if r is None:
            continue
        j = r.join(bound[["J_full_MKRW"]], rsuffix="_bd", how="inner")
        S[nm] = dict(cost=float(r.total_cost_MKRW.mean()), grid=float(r.grid_cost_MKRW.mean()),
                     DSR=float(r.DSR.mean()), J=float(r.J_full_MKRW.mean()),
                     gapJ=float((100 * (j.J_full_MKRW / j.J_full_MKRW_bd - 1)).mean()), n=int(len(r)))
    return S


def regime(name, cfg, base_csvs, extra=None, mr_ctrls=("RMR-MPC", "RMR-CR", "MR-clim", "PF-MR"),
           ref_ctrls=("RB-React", "MPC", "CR-MPC", "MPC-ME", "CR-ME", "PF-MPC", "PF-ME"),
           bound_ctrl="Offline-prefix", milp=False):
    base = cfg_match(load_csv(*base_csvs), cfg)
    mr = load_mr(cfg)
    rows, sels = {}, {}
    ext = cfg_match(load_csv("rb_ext_results.csv"), cfg) if (OUT / "rb_ext_results.csv").exists() else None
    if ext is not None and len(ext):
        for c in ("RB-React", "RB-TOU"):
            rows[c + "*"], sels[c + "*"] = loyo(ext, c)
    for c in ref_ctrls:
        if c.startswith("PF") and c in ("PF-MPC", "PF-MILP"):
            rows[c] = fixed(base, c)
        else:
            rows[c], sels[c] = loyo(base, c)
    for c in mr_ctrls:
        if c.startswith("PF"):
            rows[c] = fixed(mr, c) if len(mr) else None
        else:
            rows[c], sels[c] = loyo(mr, c) if len(mr) else (None, {})
    # One jointly selected family. The tail type (climatology, analog mean, analog CVaR) and the reserve type
    # (constant, conformal) are hyperparameters, selected leave-one-year-out like the settings inside each variant.
    if len(mr):
        fam = mr[~mr.ctrl.str.startswith("PF")].copy()
        if len(fam):
            fam["hp"] = fam.ctrl + ":" + fam.hp; fam["ctrl"] = "RMR*"
            rows["RMR*"], sels["RMR*"] = loyo(fam, "RMR*")
    bound = fixed(base, bound_ctrl)
    if bound is not None and "J_dual_MKRW" in bound and bound["J_dual_MKRW"].notna().all():
        bound = bound.copy(); bound["J_full_MKRW"] = bound["J_dual_MKRW"]   # MIP dual bound (valid)
    rows = {k: v for k, v in rows.items() if v is not None and len(v)}
    S = summarize(rows, bound)
    P = {}
    for a in [k for k in rows if k.startswith(("RMR", "MR"))]:
        for b in [k for k in rows if not k.startswith(("RMR", "MR", "PF"))]:
            p = pair(rows[a], rows[b])
            if p["n"] >= 6:
                p["ci2"] = boot2(rows[a], rows[b])
                P[f"{a} vs {b}"] = p
    for a, b in (("CR-MPC", "RB-React"), ("MPC-ME", "RB-React"), ("CR-MPC", "MPC-ME"),
                 ("CR-MPC", "RB-React*"), ("CR-MPC", "RB-TOU*"), ("MPC-ME", "RB-TOU*"),
                 ("MPC-adv", "RB-TOU*"), ("CR-MPC", "MPC-adv")):
        if a in rows and b in rows:
            P[f"{a} vs {b}"] = pair(rows[a], rows[b])
    if bound is not None:
        S["Bound"] = dict(cost=float(bound.total_cost_MKRW.mean()), grid=float(bound.grid_cost_MKRW.mean()),
                          DSR=float(bound.DSR.mean()), J=float(bound.J_full_MKRW.mean()), gapJ=0.0,
                          n=int(len(bound)))
    # strongest tested online baseline: lowest mean dispatch cost among the non-proposed, non-oracle controllers
    # (chosen after the fact, which is conservative for the proposed method)
    cand = [k for k in S if k != "Bound" and not k.startswith(("RMR", "MR", "PF"))]
    strongest = min(cand, key=lambda k: S[k]["cost"]) if cand else None
    return dict(name=name, summary=S, pairs=P, strongest=strongest,
                selected={k: v for k, v in sels.items() if v})


STRONG = {"monthly": "MPC-ME", "fixedcap_monthly": "MPC-ME", "cumulative": "MPC-adv",
          "minload_cum": "MPC-MILP", "minload_mon": "MPC-MILP-ME"}
RMR = {k: "RMR*" for k in ("monthly", "fixedcap_monthly", "cumulative", "minload_cum", "minload_mon")}
LABEL = {"monthly": "Monthly accounting", "cumulative": "Cumulative accounting",
         "fixedcap_monthly": "Monthly, fixed contract", "minload_cum": "Min.\ load, cumulative",
         "minload_mon": "Min.\ load, monthly"}
REF = {"monthly": "RB-TOU*", "cumulative": "RB-TOU*", "fixedcap_monthly": "RB-React",
       "minload_cum": "RB-React", "minload_mon": "RB-React"}


def fmt_pct(x, d=1):
    return ("$-$" if x < 0 else "$+$") + f"{abs(x):.{d}f}"


def latex_table(R):
    """Main-text table: RMR-MPC against the strongest tested implementation in each regime."""
    L = [r"\begin{table}[!htbp]", r"\centering",
         r"\caption{Period-aware planning (RMR-MPC) in five regimes, leave-one-wind-year-out. Costs are mean scoring-window dispatch costs (M~KRW), gaps are mean differences of $J$ to the guard bound (to the MIP dual bound with minimum load). Strongest: the tested online baseline (rule-based, MPC, CR-MPC, month-aware and purchase-advancing variants) with the lowest mean dispatch cost in the regime, identified after the fact. $\Delta$: mean paired difference of dispatch cost, RMR-MPC relative to the strongest implementation, with per-year means, scenarios in which RMR-MPC is cheaper, and the terminal-adjusted difference $\Delta_J$. Rule: extended-grid RB-TOU where available, otherwise RB-React.}",
         r"\label{tab:mr}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
         r"\begin{adjustbox}{max width=\textwidth}\begin{tabular}{lrrrrrrrrrl}", r"\toprule",
         r" & \multicolumn{2}{c}{Rule} & \multicolumn{2}{c}{Strongest} & \multicolumn{2}{c}{RMR-MPC} & PF-MR & Bound & \multicolumn{2}{c}{$\Delta$ RMR vs strongest (\%)}\\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){10-11}",
         r"Regime & cost & gap & cost & gap & cost & gap & gap & DSR & mean (wins), $\Delta_J$ & per year\\", r"\midrule"]
    for r in R:
        n = r["name"]; S = r["summary"]; P = r["pairs"]
        rm, st, rf = RMR[n], r.get("strongest") or STRONG[n], REF[n]
        if rm not in S or st not in S:
            continue
        pf = S.get("PF-MR-MILP" if "minload" in n else "PF-MR")
        p = P.get(f"{rm} vs {st}")
        rule = S.get(rf)
        cells = [LABEL[n] + f" ({st})",
                 f"{rule['cost']:.1f}" if rule else "--", f"{rule['gapJ']:.1f}" if rule else "--",
                 f"{S[st]['cost']:.1f}", f"{S[st]['gapJ']:.1f}", f"{S[rm]['cost']:.1f}", f"{S[rm]['gapJ']:.1f}",
                 f"{pf['gapJ']:.1f}" if pf else "--", f"{S['Bound']['DSR']:.3f}",
                 f"{fmt_pct(p['mean'],2)} ({p['wins']}/{p['n']}), {fmt_pct(p.get('mean_Jadj', float('nan')),2)}",
                 ", ".join(fmt_pct(x, 1) for x in p["per_year"])]
        L.append(" & ".join(cells) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}\end{adjustbox}", r"\end{table}"]
    return "\n".join(L) + "\n"


def main():
    MON = dict(ratio=1.0, CI_cap=4.0, cap_period="monthly")
    CUM = dict(ratio=1.0, CI_cap=4.0)
    MOD3 = dict(n_mod=3, stack_min=0.2)
    R = []
    R.append(regime("monthly", MON, ["monthly_results.csv", "monthly_aware_results.csv"]))
    R.append(regime("cumulative", CUM, ["rev_results.csv", "tiebreak_results.csv"],
                    ref_ctrls=("RB-React", "MPC", "CR-MPC", "MPC-adv", "CR-adv", "PF-MPC")))
    R.append(regime("fixedcap_monthly", dict(MON, wcap="fixed"),
                    ["fixedcap_monthly_results.csv", "fixedcap_aware_results.csv"]))
    R.append(regime("minload_cum", dict(CUM, **MOD3), ["milp_cum3_results.csv"],
                    mr_ctrls=("RMR-MILP", "RMR-CR-MILP", "PF-MR-MILP"),
                    ref_ctrls=("RB-React", "MPC-MILP", "CR-MILP", "PF-MILP"), bound_ctrl="Offline-MILP"))
    R.append(regime("minload_mon", dict(MON, **MOD3), ["milp_monthly_results.csv", "milp_monthly_me_results.csv"],
                    mr_ctrls=("RMR-MILP", "RMR-CR-MILP", "PF-MR-MILP"),
                    ref_ctrls=("RB-React", "MPC-MILP", "CR-MILP", "MPC-MILP-ME", "CR-MILP-ME", "PF-MILP"),
                    bound_ctrl="Offline-MILP"))
    (OUT / "mr_summary.json").write_text(json.dumps(R, indent=1), newline="\n")
    (ROOT / "paper").mkdir(exist_ok=True)
    (ROOT / "paper" / "tab_mr.tex").write_text(latex_table(R), newline="\n")
    for r in R:
        print("\n=====", r["name"])
        for k, v in r["summary"].items():
            print(f"  {k:12s} cost {v['cost']:7.2f}  grid {v['grid']:6.2f}  DSR {v['DSR']:.4f}  J {v['J']:7.2f}  gapJ {v['gapJ']:6.2f}%  n={v['n']}")
        for k, v in r["pairs"].items():
            print(f"  {k:28s} {v['mean']:+6.2f}%  per-year {v['per_year']}  wins {v['wins']}/{v['n']}  rel-mean {v['rel_mean']:+.2f}%  Jadj {v.get('mean_Jadj', float('nan')):+.2f}%  p_yr {v['p_year']:.3f}  CI2 {v.get('ci2')}")
        print("  selected:", r["selected"])


if __name__ == "__main__":
    main()
