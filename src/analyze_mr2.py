"""
LOYO analysis of the round-2 period-aware planner (RMR2) against every baseline.

Selection rule (as analyze_mr.py): for each held-out wind year a family uses the setting with the
lowest mean scoring-window dispatch cost on the two other years.  In addition:
  * RMR2 is ONE family: all of its settings listed in FAMILY[regime] (tail type, reserve, beta,
    rho, horizon ...) are selected jointly by one LOYO call, and only that held-out result is
    reported as RMR2;
  * "Best baseline" is the LOYO-selected member of the union of all baseline families of the
    regime (rules with extended grids, MPC, CR-MPC, MPC-ME, CR-ME, MPC-adv, CR-adv, and the
    MPC-ME reserve-penalty grid run for parity), selected in the same way.
Only settings run on all 36 (or all regime) scenarios are candidates.

Writes outputs/mr2_summary.json and paper/tab_mr2.tex, and prints everything.
Usage: python analyze_mr2.py [regime ...]
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from analyze_mr import load_csv, cfg_match, loyo, fixed, pair, boot2, summarize, OUT, ROOT, YEARS
from run_mr2 import DEF, hpstr

MON = dict(ratio=1.0, CI_cap=4.0, cap_period="monthly")
CUM = dict(ratio=1.0, CI_cap=4.0)
MOD3 = dict(n_mod=3, stack_min=0.2)

REGIMES = {
    "monthly": dict(cfg=MON, csv=["monthly_results.csv", "monthly_aware_results.csv", "tiebreak_monthly_results.csv"],
                    base=("RB-React", "MPC", "CR-MPC", "MPC-ME", "CR-ME", "MPC-adv", "CR-adv"), bound="Offline-prefix"),
    "cumulative": dict(cfg=CUM, csv=["rev_results.csv", "tiebreak_results.csv"],
                       base=("RB-React", "MPC", "CR-MPC", "MPC-adv", "CR-adv"), bound="Offline-prefix"),
    "fixedcap_monthly": dict(cfg=dict(MON, wcap="fixed"),
                             csv=["fixedcap_monthly_results.csv", "fixedcap_aware_results.csv", "fixedcap_tiebreak_results.csv"],
                             base=("RB-React", "RB-TOU", "MPC", "CR-MPC", "MPC-ME", "CR-ME", "MPC-adv", "CR-adv"),
                             bound="Offline-prefix"),
    "minload_cum": dict(cfg=dict(CUM, **MOD3), csv=["milp_cum3_results.csv"],
                        base=("RB-React", "MPC-MILP", "CR-MILP"), bound="Offline-MILP"),
    "minload_mon": dict(cfg=dict(MON, **MOD3), csv=["milp_monthly_results.csv", "milp_monthly_me_results.csv"],
                        base=("RB-React", "MPC-MILP", "CR-MILP", "MPC-MILP-ME", "CR-MILP-ME"), bound="Offline-MILP"),
    # one-stack minimum-load configuration of the published artifact (3 years x 2 seeds)
    "minload_cum1": dict(cfg=dict(CUM, n_mod=1, stack_min=0.1), csv=["milp_results.csv", "milp_single_sel_results.csv"],
                         base=("RB-React", "MPC-MILP", "CR-MILP"), bound="Offline-MILP", dedup=True),
}
# round-1 RMR families (runs_mr) and their perfect-information reference
R1 = {"monthly": ("RMR-MPC", "PF-MR"), "cumulative": ("RMR-MPC", "PF-MR"), "fixedcap_monthly": ("RMR-MPC", None),
      "minload_cum": ("RMR-MILP", "PF-MR-MILP"), "minload_mon": ("RMR-MILP", "PF-MR-MILP"),
      "minload_cum1": ("RMR-MILP", None)}


def load_runs(folder, cfg):
    rows = []
    for f in (OUT / folder).glob("*.json"):
        m = json.loads(f.read_text())
        if m["cfg"] != cfg:
            continue
        if m["ctrl"] == "RMR2":
            m["hp"] = hpstr(m["hp"])
        else:
            m["hp"] = str(m["hp"]) if folder == "runs_mr" else hpstr(m["hp"])
        m["cfg"] = str(m["cfg"])
        rows.append(m)
    return pd.DataFrame(rows)


def complete(d, n_scen):
    """Settings (hp) of each controller run on all n_scen scenarios."""
    c = d.groupby(["ctrl", "hp"]).size()
    return set(c[c == n_scen].index)


def union(d, members, n_scen, name):
    """Rows of all complete settings of the given controllers as one family `name` (hp = ctrl|hp)."""
    ok = complete(d, n_scen)
    x = d[np.array([(c, h) in ok for c, h in zip(d.ctrl, d.hp)], bool) & d.ctrl.isin(members).values].copy()
    if x.empty:
        return x
    x["hp"] = x.ctrl + "|" + x.hp
    x["ctrl"] = name
    return x


def month_level(a, b):
    """Month-level paired differences (scoring-window dispatch cost per calendar month) of two
    LOYO-selected row sets that both carry month_cost: share of month units in which a is cheaper,
    mean difference (M KRW), and per-year means."""
    if "month_cost" not in a or "month_cost" not in b:
        return None
    j = a[["month_cost"]].join(b[["month_cost"]], lsuffix="_a", rsuffix="_b", how="inner")
    if j.empty or j.month_cost_a.isna().any() or j.month_cost_b.isna().any():
        return None
    rec = []
    for (y, s), r in j.iterrows():
        for m, ca in r.month_cost_a.items():
            cb = r.month_cost_b.get(m)
            if cb is not None:
                rec.append((y, s, int(m), ca - cb))
    x = pd.DataFrame(rec, columns=["year", "seed", "month", "d"])
    um = x.groupby(["year", "month"]).d.mean()            # year-month units (averaged over seeds)
    nz = um[um.abs() > 1e-6]
    return dict(n_units=int(len(um)), n_differ=int(len(nz)), a_cheaper=int((nz < 0).sum()),
                mean_diff=float(um.mean()), per_year={int(y): round(float(v), 3) for y, v in um.groupby(level=0).mean().items()})


def regime(name, family_hps=None, n_scen=36):
    R = REGIMES[name]; cfg = R["cfg"]
    base = cfg_match(load_csv(*R["csv"]), cfg)
    if R.get("dedup"):                                 # the same published run listed in two CSVs
        base = base.drop_duplicates(["ctrl", "hp", "year", "seed"])
    if name in ("monthly", "cumulative"):
        ext = cfg_match(load_csv("rb_ext_results.csv"), cfg)
        ext = ext.assign(ctrl=ext.ctrl + "*")
        base = pd.concat([base, ext], ignore_index=True)
    r1 = load_runs("runs_mr", cfg)
    r2 = load_runs("runs_mr2", cfg)
    n_scen = int(base[base.ctrl == R["bound"]].shape[0]) or n_scen
    rows, sels = {}, {}
    # baselines, per family
    fams = list(R["base"]) + ([c + "*" for c in ("RB-React", "RB-TOU")] if name in ("monthly", "cumulative") else [])
    for c in fams:
        rows[c], sels[c] = loyo(base, c)
    # parity runs (runs_mr2: reserve-penalty grid, purchase-advance MILP planners) joined with the published
    # grid of the same family; "<family>+" is reported per family and every member enters the union
    bu = union(base, fams, n_scen, "Best-baseline")
    if len(r2):
        milp_cfg = "n_mod" in cfg
        alias = {"MPC-ME": "MPC-MILP-ME", "CR-ME": "CR-MILP-ME", "MPC-adv": "MPC-MILP-adv",
                 "CR-adv": "CR-MILP-adv"} if milp_cfg else {}
        rb = r2[~r2.ctrl.isin(["RMR2", "PF-MR2"])].copy()
        rb["ctrl"] = rb.ctrl.map(lambda c: alias.get(c, c))
        for c in sorted(rb.ctrl.unique()):
            pub = base[base.ctrl == c].assign(hp=lambda z: z.hp.astype(str).str.replace(" ", ""))
            fx = pd.concat([pub, rb[rb.ctrl == c]], ignore_index=True).drop_duplicates(["hp", "year", "seed"])
            fx = fx[fx.groupby("hp").year.transform("size") == n_scen]
            if fx.empty:
                continue
            fx = fx.assign(ctrl=c + "+")
            rows[c + "+"], sels[c + "+"] = loyo(fx, c + "+")
            bu = pd.concat([bu, union(fx, [c + "+"], n_scen, "Best-baseline")], ignore_index=True)
        bu = bu.drop_duplicates(["hp", "year", "seed"]) if len(bu) else bu
    rows["Best-baseline"], sels["Best-baseline"] = loyo(bu, "Best-baseline")
    # round 1
    r1c, pf1 = R1[name]
    if len(r1):
        rows["RMR-r1"], sels["RMR-r1"] = loyo(r1[r1.ctrl == r1c].assign(ctrl="RMR-r1"), "RMR-r1")
        if pf1 and (r1.ctrl == pf1).any():
            x = r1[r1.ctrl == pf1]
            rows["PF-MR"] = x.set_index(["year", "seed"]).sort_index() if len(x) == n_scen else None
        if (r1.ctrl == "MR-clim").any():
            rows["MR-clim-r1"], sels["MR-clim-r1"] = loyo(r1[r1.ctrl == "MR-clim"], "MR-clim")
    # round-2 family, jointly selected; round-1 RMR and MR-clim settings are RMR2 members
    # (identical planners: pool A or C, c_res = 1500, rho = 1) and join the family
    conv = []
    if len(r1):
        import ast
        crc = "RMR-CR-MILP" if r1c == "RMR-MILP" else "RMR-CR"
        for _, m in r1[r1.ctrl.isin([r1c, "MR-clim", crc])].iterrows():
            h = ast.literal_eval(m.hp)
            if m.ctrl == crc:                  # conformal-reserve member of the same family (round 1)
                conv.append(dict(m, ctrl="RMR2", hp="CR:" + str(h).replace(" ", "")))
                continue
            d = dict(nd=h[0], R=h[1], b=h[2], g=h[3]) if m.ctrl == r1c else dict(nd=h[0], R=h[1], pool="C")
            conv.append(dict(m, ctrl="RMR2", hp=hpstr(d)))
    if conv:
        r2 = pd.concat([r2, pd.DataFrame(conv)], ignore_index=True)
    if len(r2) and (r2.ctrl == "RMR2").any():
        x = r2[r2.ctrl == "RMR2"].drop_duplicates(["hp", "year", "seed"])
        if family_hps is not None:
            x = x[x.hp.isin([hpstr(h) for h in family_hps])]
        x = x[x.groupby("hp").year.transform("size") == n_scen]
        rows["RMR2"], sels["RMR2"] = loyo(x, "RMR2") if len(x) else (None, {})
        clim = x.hp.str.contains("poolC")
        if clim.any() and (~clim).any():
            # attribution sub-families (reported, not used for the RMR2 headline): one deterministic
            # climatology tail (K = 1) vs the analog-scenario members
            rows["RMR2-clim"], sels["RMR2-clim"] = loyo(x[clim].assign(ctrl="RMR2-clim"), "RMR2-clim")
            rows["RMR2-analog"], sels["RMR2-analog"] = loyo(x[~clim].assign(ctrl="RMR2-analog"), "RMR2-analog")
        pf2 = r2[r2.ctrl == "PF-MR2"]
        for h, g in pf2.groupby("hp"):
            if len(g) == n_scen:
                rows[f"PF-MR2[{h}]"] = g.set_index(["year", "seed"]).sort_index()
    bound = fixed(base, R["bound"])
    if bound is not None and "J_dual_MKRW" in bound and bound["J_dual_MKRW"].notna().all():
        bound = bound.copy(); bound["J_full_MKRW"] = bound["J_dual_MKRW"]
    rows = {k: v for k, v in rows.items() if v is not None and len(v)}
    S = summarize(rows, bound)
    if bound is not None:
        S["Bound"] = dict(cost=float(bound.total_cost_MKRW.mean()), grid=float(bound.grid_cost_MKRW.mean()),
                          DSR=float(bound.DSR.mean()), J=float(bound.J_full_MKRW.mean()), gapJ=0.0, n=int(len(bound)))
    P = {}
    for a in ("RMR2", "RMR-r1", "RMR2-clim", "RMR2-analog"):
        if a not in rows:
            continue
        for b in [k for k in rows if k not in ("RMR2",) and not k.startswith("PF")]:
            if b == a:
                continue
            p = pair(rows[a], rows[b])
            if p["n"] >= 6:
                p["ci2"] = boot2(rows[a], rows[b])
                ml = month_level(rows[a], rows[b])
                if ml:
                    p["month_level"] = ml
                P[f"{a} vs {b}"] = p
    # share of the recoverable gap (best baseline -> perfect-information tail) captured by RMR2
    rec = None
    pfk = [k for k in rows if k.startswith("PF-MR")]
    if "RMR2" in rows and "Best-baseline" in rows and pfk:
        pf = rows[pfk[0]]
        j = rows["Best-baseline"][["J_full_MKRW"]].join(rows["RMR2"][["J_full_MKRW"]], rsuffix="_r").join(
            pf[["J_full_MKRW"]], rsuffix="_pf", how="inner")
        num = (j.J_full_MKRW - j.J_full_MKRW_r).groupby(level=0).mean()
        den = (j.J_full_MKRW - j.J_full_MKRW_pf).groupby(level=0).mean()
        rec = dict(pf=pfk[0], per_year={int(y): round(float(num[y] / den[y]), 3) if abs(den[y]) > 1e-9 else None
                                        for y in num.index},
                   pooled=float(num.mean() / den.mean()) if abs(den.mean()) > 1e-9 else None)
    return dict(name=name, summary=S, pairs=P, selected={k: v for k, v in sels.items() if v}, recoverable=rec,
                n_family=int(r2[r2.ctrl == "RMR2"].hp.nunique()) if len(r2) and "ctrl" in r2 else 0)


def fmt(x, d=2):
    return ("$-$" if x < 0 else "$+$") + f"{abs(x):.{d}f}"


NICE = {"monthly": "Monthly accounting", "cumulative": "Cumulative accounting",
        "fixedcap_monthly": "Monthly, fixed contract", "minload_cum": "Min.\\ load, cumulative, three modules",
        "minload_mon": "Min.\\ load, monthly, three modules", "minload_cum1": "Min.\\ load, cumulative, one stack"}


def latex(res):
    L = [r"\begin{table}[!htbp]", r"\centering",
         r"\caption{Period-aware planning: RMR-MPC (proposed) against the best baseline in six regimes, leave-one-wind-year-out. "
         r"RMR-MPC is selected as one family over all of its settings, and the best baseline over the union of all baseline "
         r"families (rule-based, MPC, CR-MPC, month-aware and purchase-advancing variants, re-tuned over the reserve penalty, "
         r"and with the minimum load MILP planners with 48-, 96- and 120-h horizons), both by the same leave-one-year-out rule. "
         r"Costs are mean scoring-window dispatch costs (M~KRW). Gaps are mean differences of $J$ to the bound (\%), to the "
         r"MIP dual bound with the minimum load. Bound: mean dispatch cost of the bound. $\Delta$: mean paired difference of "
         r"dispatch cost of RMR-MPC relative to the best baseline (\%), with the scenarios in which RMR-MPC is cheaper, the exact "
         r"sign-flip $p$ over the three wind years, the per-year means and the terminal-adjusted difference $\Delta_J$. "
         r"Min.\ load: three 1.1~MW modules (12 scenarios) or one 3.3~MW stack (6 scenarios), otherwise 36 scenarios.}",
         r"\label{tab:mr2}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
         r"\begin{adjustbox}{max width=\textwidth}\begin{tabular}{lrrrrrrlll}", r"\toprule",
         r" & \multicolumn{2}{c}{Best baseline} & \multicolumn{2}{c}{RMR-MPC (proposed)} & PF-MR & Bound & \multicolumn{3}{c}{$\Delta$ RMR-MPC vs best baseline}\\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){8-10}",
         r"Regime & cost & gap & cost & gap & gap & cost & mean (wins), $p$ & per year & $\Delta_J$\\", r"\midrule"]
    for r in res:
        S, P = r["summary"], r["pairs"]
        if "RMR2" not in S or "Best-baseline" not in S:
            continue
        p = P.get("RMR2 vs Best-baseline")
        pf = [v for k, v in S.items() if k.startswith("PF-MR")]
        L.append(" & ".join([NICE.get(r["name"], r["name"].replace("_", " ")), f"{S['Best-baseline']['cost']:.2f}", f"{S['Best-baseline']['gapJ']:.2f}",
                             f"{S['RMR2']['cost']:.2f}", f"{S['RMR2']['gapJ']:.2f}",
                             f"{pf[0]['gapJ']:.2f}" if pf else "--", f"{S['Bound']['cost']:.2f}",
                             f"{fmt(p['mean'])} ({p['wins']}/{p['n']}), {p['p_year']:.2f}",
                             ", ".join(fmt(v, 2) for v in p["per_year"]), fmt(p.get("mean_Jadj", float('nan')))]) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}\end{adjustbox}", r"\end{table}"]
    return "\n".join(L) + "\n"


def main():
    from stages_mr2 import FAMILY
    names = sys.argv[1:] or list(REGIMES)
    res = []
    for nm in names:
        try:
            res.append(regime(nm, FAMILY.get(nm)))
        except Exception as e:                     # regime without data yet
            print(f"[{nm}] skipped: {e!r}")
    (OUT / "mr2_summary.json").write_text(json.dumps(res, indent=1, default=str), newline="\n")
    (ROOT / "paper").mkdir(exist_ok=True)
    (ROOT / "paper" / "tab_mr2.tex").write_text(latex(res), newline="\n")
    for r in res:
        print(f"\n===== {r['name']}   (RMR2 settings in family with runs: {r['n_family']})")
        for k, v in r["summary"].items():
            print(f"  {k:16s} cost {v['cost']:7.2f}  grid {v['grid']:6.2f}  DSR {v['DSR']:.4f}  J {v['J']:7.2f}  gapJ {v['gapJ']:6.2f}%  n={v['n']}")
        for k, v in r["pairs"].items():
            ml = v.get("month_level")
            mls = f"  months {ml['a_cheaper']}/{ml['n_differ']} cheaper ({ml['n_units']} units), mean {ml['mean_diff']:+.3f}" if ml else ""
            print(f"  {k:30s} {v['mean']:+6.2f}%  per-year {v['per_year']}  wins {v['wins']}/{v['n']}  rel-mean {v['rel_mean']:+.2f}%"
                  f"  Jadj {v.get('mean_Jadj', float('nan')):+.2f}%  p_yr {v['p_year']:.3f}{mls}")
        if r["recoverable"]:
            print("  recoverable gap captured (best baseline -> PF):", r["recoverable"])
        for k, v in r["selected"].items():
            print(f"  selected {k}: {v}")


if __name__ == "__main__":
    main()
