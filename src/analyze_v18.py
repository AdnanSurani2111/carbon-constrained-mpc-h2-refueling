"""Additional analyses.  Run after analyze_v16.py; reads its summary and
writes outputs/v18_summary.json plus the new tables.

  * estimands      : mean of paired percentage differences vs. difference of means
  * carbon forms   : conservative guard / Eq. (1) at every hour / period-end only
  * dayofmonth     : when, within the month, the hourly-prefix rule binds (bounds)
  * milp           : module minimum stable load inside the planner and the bound
  * chrono         : strictly chronological 2022/23 fold
  * smpc36         : scenario-MPC convergence and sampling variability
  * sens_sec       : specific electricity consumption
  * tiebreak_check : primary optimality of the tie-broken solutions
"""
from __future__ import annotations
import ast
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import analyze_v16 as A
from analyze_v16 import load, loyo, summarize, paired, bound_check, OUT

R16 = json.loads((OUT / "v16_summary.json").read_text())


def _S(summary):
    return {d["label"]: d for d in summary}


# ----------------------------------------------------------------------------
def estimands(res):
    """Mean paired percentage difference vs. percentage difference of means."""
    out = {}
    for stage in ("rev", "monthly"):
        if not (OUT / f"{stage}_results.csv").exists():
            continue
        t, _ = loyo(load(stage))
        rows = []
        for a, b in [("CR-MPC", "RB-React"), ("CR-MPC", "RB-TOU"), ("CR-MPC", "MPC (tuned R)"),
                     ("MPC (tuned R)", "MPC (R=0)"), ("MPC (tuned R)", "RB-React"), ("CR-MPC", "SMPC (N=10)"), ("CR-MPC", "MPC (R=0)"),
                     ("CR-MPC (inventory score)", "CR-MPC")]:
            if a not in set(t.label) or b not in set(t.label):
                continue
            x = t[t.label == a].set_index(["year", "seed"]).total_cost_MKRW
            y = t[t.label == b].set_index(["year", "seed"]).total_cost_MKRW
            j = x.index.intersection(y.index)
            rel = 100 * (x[j] / y[j] - 1)
            rows.append(dict(A=a, B=b, mean_paired_pct=float(rel.mean()), median_paired_pct=float(rel.median()),
                             diff_of_means_pct=float(100 * (x[j].mean() / y[j].mean() - 1)),
                             diff_MKRW=float((x[j] - y[j]).mean())))
        out[stage] = rows
    res["estimands"] = out


# ----------------------------------------------------------------------------
def carbon_forms(res):
    """Three carbon formulations x two accounting periods."""
    out = {}
    for name, st_guard, st_wind in (("cumulative", "rev", "windguard"), ("monthly", "monthly", "windguard_monthly")):
        if not (OUT / f"{st_wind}_results.csv").exists():
            continue
        g = load(st_guard); w = load(st_wind)
        if name == "cumulative" and (OUT / "windguard_bounds_results.csv").exists():
            wb = load("windguard_bounds")
            wbounds = pd.concat([w[w.ctrl == "Offline-prefix"], wb]).drop_duplicates(["year", "seed"])
        else:
            wbounds = w[w.ctrl == "Offline-prefix"]
        keep = set(zip(w.year, w.seed))
        gs = g[[(y, s_) in keep for y, s_ in zip(g.year, g.seed)]]       # same scenarios as the wind runs
        tg, _ = loyo(gs); tw, chw = loyo(w)
        sw = summarize(tw)
        # bounds of the three formulations (same scenarios)
        bG = g[g.ctrl == "Offline-prefix"].set_index(["year", "seed"])
        bW = wbounds.set_index(["year", "seed"])
        bP = g[g.ctrl == "Offline-LP"].set_index(["year", "seed"])
        k = bG.index.intersection(bW.index)
        bounds = {}
        for lab, b in (("guard", bG), ("hourly Eq. (1)", bW), ("period-end", bP)):
            b = b.loc[k]
            bounds[lab] = dict(n=int(len(k)), cost=float(b.total_cost_MKRW.mean()), J=float(b.J_full_MKRW.mean()),
                               DSR=float(b.DSR.mean()), grid_MWh=float(b.grid_MWh.mean()),
                               unmet=float(b.unmet_kg.mean()),
                               J_vs_guard_pct=float(100 * (b.J_full_MKRW / bG.loc[k].J_full_MKRW - 1).mean()),
                               cost_vs_guard_pct=float(100 * (b.total_cost_MKRW / bG.loc[k].total_cost_MKRW - 1).mean()))
        # online controllers: guard vs wind-aware guard, paired by scenario
        ctl = {}
        for lab in ("RB-React", "MPC (R=0)", "MPC (tuned R)", "CR-MPC", "PF-MPC"):
            x = tg[tg.label == lab].set_index(["year", "seed"]); y = tw[tw.label == lab].set_index(["year", "seed"])
            j = x.index.intersection(y.index)
            ctl[lab] = dict(cost_guard=float(x.loc[j].total_cost_MKRW.mean()), cost_wind=float(y.loc[j].total_cost_MKRW.mean()),
                            DSR_guard=float(x.loc[j].DSR.mean()), DSR_wind=float(y.loc[j].DSR.mean()),
                            grid_MWh_guard=float(x.loc[j].grid_MWh.mean()), grid_MWh_wind=float(y.loc[j].grid_MWh.mean()),
                            rel_pct=float((100 * (y.loc[j].total_cost_MKRW / x.loc[j].total_cost_MKRW - 1)).mean()),
                            clip_h_wind=float(y.loc[j].clip_carbon_h.mean()) if "clip_carbon_h" in y else float("nan"))
        out[name] = dict(bounds=bounds, controllers=ctl, n_ctl=int(len(keep)), chosen_wind=chw.to_dict("records"),
                         bound_check_wind=bound_check(w),
                         summary_wind=sw.round(4).reset_index().to_dict("records"))
    res["carbon_forms"] = out


def dayofmonth(res, scen=None):
    """Monthly accounting, perfect-information bounds of the three formulations on 12
    scenarios: grid energy and unmet demand by day of month."""
    f = OUT / "v18_dayofmonth.csv"
    if not f.exists():
        from experiment import build
        from system import Params
        from controllers import offline_lp, offline_lp_prefix
        rows = []
        for y in (2020, 2021, 2022):
            for sd in range(4):
                for lab, gm, fn in (("guard", "conservative", offline_lp_prefix), ("hourly Eq. (1)", "wind", offline_lp_prefix),
                                    ("period-end", "conservative", offline_lp)):
                    p = Params(ratio=1.0, CI_cap=4.0, cap_period="monthly", guard_mode=gm)
                    sc = build(y, sd, p)
                    o = fn(p, sc)
                    d = pd.DataFrame(dict(g=o["g"], u=o["u"], h=o["h"], D=sc.D))
                    d["dom"] = sc.ts.day.values; d["t"] = np.arange(len(d))
                    d = d[d.t >= 28 * 24]                       # scoring window
                    q = d.assign(wk=np.minimum((d.dom - 1) // 7, 3)).groupby("wk").agg(
                        g=("g", "sum"), u=("u", "sum"), D=("D", "sum"), h=("h", "sum"))
                    for wk, r in q.iterrows():
                        rows.append(dict(year=y, seed=sd, form=lab, week=int(wk), grid_MWh=r.g / 1e3, unmet_kg=r.u,
                                         D_kg=r.D, h_kg=r.h))
        pd.DataFrame(rows).to_csv(f, index=False)
    d = pd.read_csv(f)
    s = d.groupby(["form", "week"]).agg(grid_MWh=("grid_MWh", "mean"), unmet_kg=("unmet_kg", "mean"),
                                        D_kg=("D_kg", "mean")).reset_index()
    s["DSR"] = 1 - s.unmet_kg / s.D_kg
    res["dayofmonth"] = s.round(4).to_dict("records")


# ----------------------------------------------------------------------------
MILP_LAB = {"RB-React": "RB-React", "MPC": "MPC $R{=}50$ (LP)", "CR-MPC": "CR-MPC (LP)", "PF-MPC": "PF-MPC (LP)",
            "MPC-MILP": "MPC $R{=}50$ (MILP)", "CR-MILP": "CR-MPC (MILP)", "PF-MILP": "PF-MPC (MILP)",
            "Offline-MILP": "Offline (MILP)", "Offline-prefix": "Offline (LP, no min.\\ load)"}


def milp(res):
    if not (OUT / "milp_results.csv").exists():
        return
    df = load("milp")
    df["cfgk"] = df.cfg.astype(str)
    out = {}
    for ck, g in df.groupby("cfgk"):
        c = ast.literal_eval(ck)
        main = g[~((g.ctrl == "MPC-MILP48"))]
        bd = main[main.ctrl == "Offline-MILP"].set_index(["year", "seed"])
        rows = {}
        for ctrl, lab in MILP_LAB.items():
            x = main[main.ctrl == ctrl].set_index(["year", "seed"])
            if not len(x):
                continue
            j = x.index.intersection(bd.index)
            gap = 100 * (x.loc[j].J_full_MKRW / bd.loc[j].J_dual_MKRW - 1)
            rows[lab] = dict(cost=float(x.loc[j].total_cost_MKRW.mean()), J=float(x.loc[j].J_full_MKRW.mean()),
                             gap_dual_pct=float(gap.mean()), DSR=float(x.loc[j].DSR.mean()),
                             grid=float(x.loc[j].grid_cost_MKRW.mean()), curt=float(x.loc[j].curtail_pct.mean()),
                             unmet=float(x.loc[j].unmet_kg.mean()),
                             solve_ms=float(x.loc[j].solve_ms_mean.mean()) if "solve_ms_mean" in x and x.solve_ms_mean.notna().any() else float("nan"),
                             runtime_min=float(x.loc[j].runtime_s.mean() / 60), n=int(len(j)))
        lp = main[main.ctrl == "CR-MPC"].set_index(["year", "seed"]); mi = main[main.ctrl == "CR-MILP"].set_index(["year", "seed"])
        j = lp.index.intersection(mi.index)
        pr = None
        if len(j):
            t = pd.concat([lp.loc[j].reset_index().assign(label="LP"), mi.loc[j].reset_index().assign(label="MILP")])
            pr = paired(t, "MILP", "LP", n_boot=4000)
        chk = g[g.ctrl == "MPC-MILP48"]; m12 = main[(main.ctrl == "MPC-MILP") & (main.year == 2021) & (main.seed == 0)]
        out[f"n_mod={c.get('n_mod')}, m={c.get('stack_min')}"] = dict(
            rows=rows, dual_J=float(bd.J_dual_MKRW.mean()), mip_gap_max=float(bd.mip_gap.max()),
            bound_primal_J=float(bd.J_full_MKRW.mean()), cr_milp_vs_lp=pr,
            h_int_check=dict(J48=float(chk.J_full_MKRW.iloc[0]) if len(chk) else None,
                             J12=float(m12.J_full_MKRW.iloc[0]) if len(m12) else None),
            bound_valid=bool((main[~main.ctrl.isin(["Offline-MILP", "Offline-prefix"])].apply(
                lambda r: r.J_full_MKRW >= bd.J_dual_MKRW.loc[(r.year, r.seed)] - 1e-6, axis=1)).all()))
    res["milp"] = out


# ----------------------------------------------------------------------------
def chrono(res):
    out = {}
    for name, st, base in (("cumulative", "chrono", "rev"), ("monthly", "chrono_monthly", "monthly")):
        if not (OUT / f"{st}_results.csv").exists():
            continue
        d = load(st)
        b = load(base)
        # comparator: same scenarios and the same reduced grid, with the standard (LOYO) forecasts
        keep = set(zip(d.year, d.seed)); grid = set(zip(d.ctrl, d.hp_s))
        b = b[[(y, s_) in keep for y, s_ in zip(b.year, b.seed)] & np.array([(c, h) in grid for c, h in zip(b.ctrl, b.hp_s)])]
        t, ch = loyo(d); tb, chb = loyo(b)
        t = t[t.year == 2022]; tb = tb[tb.year == 2022]
        s, sb = summarize(t), summarize(tb)
        prs = [paired(t, a, b, n_boot=4000) for a, b in [("CR-MPC", "RB-React"), ("CR-MPC", "MPC (tuned R)"),
                                                         ("MPC (tuned R)", "RB-React")]]
        out[name] = dict(summary=s.round(4).reset_index().to_dict("records"),
                         summary_loyo_2022=sb.round(4).reset_index().to_dict("records"),
                         chosen=ch[ch.test_year == 2022].to_dict("records"),
                         chosen_loyo=chb[chb.test_year == 2022].to_dict("records"),
                         pairs=prs)
    # forecast skill
    fc = {}
    for y in (2020, 2021, 2022):
        from experiment import wind_forecasts          # cached; trained on first use
        a = wind_forecasts(y, "loyo"); b = wind_forecasts(y, "chrono")
        r = lambda f, k: float(np.sqrt(np.nanmean((f[:, k] - a["truth"][:, k]) ** 2)))
        fc[y] = {f"L{k + 1}": [r(a["mean"], k), r(b["mean"], k)] for k in (0, 5, 23, 47)}
    out["rmse_loyo_vs_chrono"] = fc
    res["chrono"] = out


def smpc36(res):
    if not (OUT / "smpc36_results.csv").exists():
        return
    s = load("smpc36"); r = load("rev")
    base = r[r.ctrl == "SMPC"].copy(); base["hp_s"] = "[10, 0]"
    s = pd.concat([s, base], ignore_index=True)
    t, _ = loyo(r); cr = t[t.label == "CR-MPC"].set_index(["year", "seed"])
    mt = t[t.label == "MPC (tuned R)"].set_index(["year", "seed"])
    rows = {}
    for hp, g in s.groupby("hp_s"):
        g = g.set_index(["year", "seed"])
        j = g.index.intersection(cr.index)
        tt = pd.concat([g.loc[j].reset_index().assign(label="SMPC"), cr.loc[j].reset_index().assign(label="CR-MPC")])
        p = paired(tt, "CR-MPC", "SMPC", n_boot=4000)
        rows[hp] = dict(cost=float(g.loc[j].total_cost_MKRW.mean()), DSR=float(g.loc[j].DSR.mean()),
                        unmet=float(g.loc[j].unmet_kg.mean()), solve_ms=float(g.loc[j].solve_ms_mean.mean()),
                        p99_ms=float(g.loc[j].solve_ms_p99.mean()), run_min=float(g.loc[j].runtime_s.mean() / 60),
                        cr_vs_smpc=p, n=int(len(j)))
    # sampling variability of N=10 across three scenario-sampling streams
    ten = s[s.hp_s.isin(["[10, 0]", "[10, 1]", "[10, 2]"])].pivot_table(index=["year", "seed"], columns="hp_s",
                                                                        values="total_cost_MKRW")
    var = dict(mean_within_sd_MKRW=float(ten.std(axis=1, ddof=1).mean()),
               mean_within_range_pct=float((100 * (ten.max(axis=1) - ten.min(axis=1)) / ten.mean(axis=1)).mean()),
               stream_means=ten.mean().round(4).to_dict(),
               cr_mean=float(cr.loc[ten.index].total_cost_MKRW.mean()),
               mpcR_mean=float(mt.loc[ten.index].total_cost_MKRW.mean()))
    res["smpc36"] = dict(rows=rows, variability=var,
                         cr_runtime_min=float(r[r.ctrl == "CR-MPC"].runtime_s.mean() / 60),
                         cr_solve_ms=float(r[r.ctrl == "CR-MPC"].solve_ms_mean.mean()))


def sens_sec(res):
    if not (OUT / "sens_sec_results.csv").exists():
        return
    ch = pd.DataFrame(R16["rev"]["chosen"])
    A.by_variant("sens_sec", A.sens_key, res, ch)


def tiebreak_check(res):
    f = OUT / "tiebreak_check.json"
    if f.exists():
        res["tiebreak_check"] = json.loads(f.read_text())


def _loyo_fam(df, fams, fixed=()):
    """Leave-one-year-out selection over arbitrary families {label: dataframe with hp_s}."""
    rows, chosen = [], []
    for yt in sorted(df.year.unique()):
        for lab, g in fams.items():
            tr, te = g[g.year != yt], g[g.year == yt]
            hb = tr.groupby("hp_s").total_cost_MKRW.mean().idxmin()
            chosen.append(dict(test_year=int(yt), family=lab, hp=hb))
            x = te[te.hp_s == hb].copy(); x["label"] = lab; rows.append(x)
        for lab, g in fixed:
            x = g[g.year == yt].copy(); x["label"] = lab; rows.append(x)
    return pd.concat(rows, ignore_index=True), pd.DataFrame(chosen)


def _summ(t, bound_label):
    b = t[t.label == bound_label].set_index(["year", "seed"]).J_full_MKRW
    t = t.copy(); t["gapJ"] = 100 * (t.J_full_MKRW.values / b.loc[list(zip(t.year, t.seed))].values - 1)
    return t, t.groupby("label").agg(cost=("total_cost_MKRW", "mean"), gapJ=("gapJ", "mean"), DSR=("DSR", "mean"),
                                     grid=("grid_cost_MKRW", "mean"), unmet=("unmet_kg", "mean"), n=("DSR", "size"))


def monthly_aware(res, m_stage="monthly", a_stage="monthly_aware", key="monthly_aware"):
    """Month-aware layer (month-end inventory value) with no, constant and conformal reserves.
    Also used with the fixed (training-year) contract: m_stage='fixedcap_monthly', a_stage='fixedcap_aware'."""
    if not (OUT / f"{a_stage}_results.csv").exists():
        return
    m = load(m_stage); a = load(a_stage)
    def fam(ctrl, base_ctrl, grid):
        x = a[a.ctrl == ctrl].copy()
        b = m[(m.ctrl == base_ctrl) & m.hp_s.isin(grid)].copy(); b["hp_s"] = "[0, " + b.hp_s + "]"
        return pd.concat([x, b], ignore_index=True)
    pf = pd.concat([a[a.ctrl == "PF-ME"], m[m.ctrl == "PF-MPC"].assign(hp_s="0")], ignore_index=True)
    fams = {"RB-React": m[m.ctrl == "RB-React"], "MPC (tuned R)": m[m.ctrl == "MPC"], "CR-MPC": m[m.ctrl == "CR-MPC"],
            "MPC + month-end value": fam("MPC-ME", "MPC", ["0", "25", "50", "100", "200"]),
            "CR-MPC + month-end value": fam("CR-ME", "CR-MPC", ["0.1", "0.05", "0.02", "0.01"]),
            "PF-MPC + month-end value": pf}
    fixed = [("PF-MPC", m[m.ctrl == "PF-MPC"]), ("Offline (feasible)", m[m.ctrl == "Offline-prefix"])]
    t, ch = _loyo_fam(m, fams, fixed)
    t, s = _summ(t, "Offline (feasible)")
    prs = [paired(t, x, y, n_boot=4000) for x, y in [
        ("CR-MPC + month-end value", "MPC + month-end value"), ("MPC + month-end value", "MPC (tuned R)"),
        ("CR-MPC + month-end value", "CR-MPC"), ("CR-MPC + month-end value", "RB-React"),
        ("MPC + month-end value", "CR-MPC"), ("PF-MPC + month-end value", "PF-MPC"),
        ("MPC (tuned R)", "RB-React"), ("MPC + month-end value", "RB-React")]]
    res[key] = dict(summary=s.round(5).reset_index().to_dict("records"), chosen=ch.to_dict("records"),
                    pairs=prs)


def strongest(res):
    """CR-MPC against the strongest tested MPC implementation.  The tie-break rule (and, under
    monthly accounting, the month-end value) is treated as one more setting selected
    leave-one-year-out, for constant-reserve and conformal MPC alike."""
    out = {}
    for per, bs, ts in (("cumulative", "rev", "tiebreak"), ("monthly", "monthly", "tiebreak_monthly")):
        if not (OUT / f"{ts}_results.csv").exists():
            continue
        b = load(bs); tb = load(ts)
        def tag(x, t):
            x = x.copy(); x["hp_s"] = t + "|" + x.hp_s.astype(str); return x
        mpc = [tag(b[b.ctrl == "MPC"], "defer"), tag(tb[tb.ctrl == "MPC-adv"], "advance")]
        cr = [tag(b[b.ctrl == "CR-MPC"], "defer"), tag(tb[tb.ctrl == "CR-adv"], "advance")]
        if per == "monthly" and (OUT / "monthly_aware_results.csv").exists():
            a_ = load("monthly_aware")
            mpc.append(tag(a_[a_.ctrl == "MPC-ME"], "defer+ME")); cr.append(tag(a_[a_.ctrl == "CR-ME"], "defer+ME"))
        fams = {"RB-React": b[b.ctrl == "RB-React"], "MPC (tuned R)": b[b.ctrl == "MPC"],
                "CR-MPC": b[b.ctrl == "CR-MPC"],
                "MPC, all variants selected": pd.concat(mpc, ignore_index=True),
                "CR-MPC, all variants selected": pd.concat(cr, ignore_index=True)}
        fixed = [("MPC (R=0), advance", tb[(tb.ctrl == "MPC-adv") & (tb.hp_s.astype(str) == "0")]),
                 ("Offline (feasible)", b[b.ctrl == "Offline-prefix"])]
        t, ch = _loyo_fam(b, fams, fixed)
        t, s = _summ(t, "Offline (feasible)")
        prs = [paired(t, x, y, n_boot=4000) for x, y in [
            ("CR-MPC, all variants selected", "MPC, all variants selected"),
            ("CR-MPC", "MPC, all variants selected"), ("CR-MPC", "MPC (R=0), advance"),
            ("MPC, all variants selected", "RB-React"), ("CR-MPC, all variants selected", "RB-React")]]
        out[per] = dict(summary=s.round(5).reset_index().to_dict("records"),
                        chosen=ch[ch.family.str.contains("variants")].to_dict("records"), pairs=prs)
    res["strongest"] = out


def consolidated(res):
    """CR-MPC against the strongest tested constant-reserve MPC in five regimes.  In each regime the
    implementation choices tested there (tie-break, month-end value, LP or MILP planner) are selected
    leave-one-year-out together with the reserve, for constant-reserve and conformal MPC alike."""
    def tag(x, t):
        x = x.copy(); x["hp_s"] = t + "|" + x.hp_s.astype(str); return x
    def have(*st):
        return all((OUT / f"{q}_results.csv").exists() for q in st)
    reg = {}
    for key, bs, ts, aw in (("monthly, year-matched", "monthly", "tiebreak_monthly", "monthly_aware"),
                            ("monthly, fixed contract", "fixedcap_monthly", "fixedcap_tiebreak", "fixedcap_aware"),
                            ("cumulative, year-matched", "rev", "tiebreak", None)):
        if not have(bs):
            continue
        b = load(bs)
        mpc = [tag(b[b.ctrl == "MPC"], "defer")]; cr = [tag(b[b.ctrl == "CR-MPC"], "defer")]
        if ts and have(ts):
            t_ = load(ts); mpc.append(tag(t_[t_.ctrl == "MPC-adv"], "advance")); cr.append(tag(t_[t_.ctrl == "CR-adv"], "advance"))
        if aw and have(aw):
            a_ = load(aw); mpc.append(tag(a_[a_.ctrl == "MPC-ME"], "defer+ME")); cr.append(tag(a_[a_.ctrl == "CR-ME"], "defer+ME"))
        reg[key] = (b, mpc, cr, "Offline-prefix", "RB-React", "MPC", "CR-MPC")
    for key, st in (("minimum load, cumulative", "milp_cum3"), ("minimum load, monthly", "milp_monthly")):
        if not have(st):
            continue
        d = load(st)
        mpc = [tag(d[d.ctrl == "MPC"], "LP"), tag(d[d.ctrl == "MPC-MILP"], "MILP")]
        cr = [tag(d[d.ctrl == "CR-MPC"], "LP"), tag(d[d.ctrl == "CR-MILP"], "MILP")]
        if st == "milp_monthly" and have("milp_monthly_me"):
            e = load("milp_monthly_me")
            mpc.append(tag(e[e.ctrl == "MPC-MILP-ME"], "MILP+ME")); cr.append(tag(e[e.ctrl == "CR-MILP-ME"], "MILP+ME"))
        reg[key] = (d, mpc, cr, "Offline-MILP", "RB-React", "MPC", "CR-MPC")
    out = {}
    for key, (b, mpc, cr, bound, rb, m0, c0) in reg.items():
        fams = {"RB-React": b[b.ctrl == rb], "MPC (tuned R)": b[b.ctrl == m0], "CR-MPC": b[b.ctrl == c0],
                "strongest constant-reserve MPC": pd.concat(mpc, ignore_index=True),
                "CR-MPC, variants selected": pd.concat(cr, ignore_index=True)}
        t, ch = _loyo_fam(b, fams, [("bound", b[b.ctrl == bound])])
        bj = t[t.label == "bound"].set_index(["year", "seed"])
        bj = bj.J_dual_MKRW if bound == "Offline-MILP" else bj.J_full_MKRW
        t = t.copy(); t["gapJ"] = 100 * (t.J_full_MKRW.values / bj.loc[list(zip(t.year, t.seed))].values - 1)
        sm = t.groupby("label").agg(cost=("total_cost_MKRW", "mean"), J=("J_full_MKRW", "mean"), gapJ=("gapJ", "mean"), DSR=("DSR", "mean"),
                                    n=("DSR", "size"))
        prs = {f"{x} vs {y}": paired(t, x, y, n_boot=4000) for x, y in
               (("CR-MPC", "strongest constant-reserve MPC"), ("CR-MPC, variants selected", "strongest constant-reserve MPC"),
                ("strongest constant-reserve MPC", "RB-React"), ("CR-MPC", "RB-React"))}
        out[key] = dict(summary=sm.round(5).reset_index().to_dict("records"),
                        chosen=ch[ch.family.isin(["strongest constant-reserve MPC", "CR-MPC, variants selected"])].to_dict("records"),
                        pairs=prs)
    res["consolidated"] = out


S12_KEYS = [(y, sd) for y in (2020, 2021, 2022) for sd in range(4)]


def penalty_monthly(res):
    """Unmet-demand penalty 10,000 and 40,000 KRW/kg under monthly accounting (12 scenarios, settings re-selected).
    The base penalty (20,000) is evaluated on the same scenarios from the monthly stages."""
    if not (OUT / "penalty_monthly_results.csv").exists():
        return
    d = load("penalty_monthly"); d["cu"] = d.cfg.astype(str).str.extract(r"'c_unmet': ([0-9.]+)")[0].astype(float)
    keep = set(S12_KEYS)
    m = load("monthly"); a = load("monthly_aware")
    m = m[[k in keep for k in zip(m.year, m.seed)]].assign(cu=20000.0)
    a = a[[k in keep for k in zip(a.year, a.seed)]].assign(cu=20000.0)
    a = a[a.hp_s.astype(str).str.match(r"\[(1000|2000|4000), ")]
    grid_m = set(d.groupby("ctrl").hp_s.apply(lambda x: set(x.astype(str))).get("MPC", set()))
    grid_c = set(d.groupby("ctrl").hp_s.apply(lambda x: set(x.astype(str))).get("CR-MPC", set()))
    m = m[~m.ctrl.isin(["MPC"]) | m.hp_s.astype(str).isin(grid_m)]
    m = m[~m.ctrl.isin(["CR-MPC"]) | m.hp_s.astype(str).isin(grid_c)]
    allv = pd.concat([d, m, a], ignore_index=True)
    out = {}
    for cu, g in allv.groupby("cu"):
        fams = {"RB-React": g[g.ctrl == "RB-React"], "MPC (tuned R)": g[g.ctrl == "MPC"], "CR-MPC": g[g.ctrl == "CR-MPC"],
                "MPC + month-end value": g[g.ctrl == "MPC-ME"], "CR-MPC + month-end value": g[g.ctrl == "CR-ME"]}
        t, ch = _loyo_fam(g, fams, [("Offline (feasible)", g[g.ctrl == "Offline-prefix"])])
        t, sm = _summ(t, "Offline (feasible)")
        prs = [paired(t, x, y, n_boot=4000) for x, y in (("CR-MPC", "RB-React"), ("CR-MPC", "MPC (tuned R)"),
                                                         ("CR-MPC", "MPC + month-end value"),
                                                         ("CR-MPC + month-end value", "MPC + month-end value"),
                                                         ("MPC + month-end value", "RB-React"))]
        out[f"{cu:g}"] = dict(summary=sm.round(5).reset_index().to_dict("records"), pairs=prs,
                              chosen=ch.to_dict("records"))
    res["penalty_monthly"] = out


def milp_hint(res):
    """Binary horizon of the MILP planners (12 h in the main runs; 24 and 48 h here, six scenarios)."""
    if not (OUT / "milp_hint_results.csv").exists():
        return
    h = load("milp_hint"); b = load("milp_cum3")
    out = {}
    for ctrl, base_ctrl, x in (("MPC-MILPH", "MPC-MILP", "0"), ("CR-MILPH", "CR-MILP", "0.05")):
        bb = b[(b.ctrl == base_ctrl) & (b.hp_s.astype(str) == x)].set_index(["year", "seed"])
        for H in (24, 48):
            g = h[(h.ctrl == ctrl) & (h.hp_s.astype(str).str.endswith(f", {H}]"))].set_index(["year", "seed"])
            j = g.index.intersection(bb.index)
            if len(j) == 0:
                continue
            rel = 100 * (g.loc[j].J_full_MKRW / bb.loc[j].J_full_MKRW - 1)
            out[f"{base_ctrl} {x}, H_int={H}"] = dict(n=int(len(j)), dJ_pct_mean=float(rel.mean()),
                                                     dJ_pct_min=float(rel.min()), dJ_pct_max=float(rel.max()),
                                                     dDSR_pp=float(100 * (g.loc[j].DSR - bb.loc[j].DSR).mean()),
                                                     solve_ms=float(g.loc[j].solve_ms_mean.mean()),
                                                     solve_ms_12=float(bb.loc[j].solve_ms_mean.mean()))
    res["milp_hint"] = out


def milp_monthly(res, stage="milp_monthly", base_stage="monthly"):
    """Three modules, settings re-selected leave-one-year-out (milp_monthly: monthly
    accounting; milp_cum3: cumulative accounting, same scenarios and grids)."""
    if not (OUT / f"{stage}_results.csv").exists():
        return
    d = load(stage)
    fams = {"RB-React": d[d.ctrl == "RB-React"], "MPC tuned $R$ (LP)": d[d.ctrl == "MPC"],
            "CR-MPC (LP)": d[d.ctrl == "CR-MPC"], "MPC tuned $R$ (MILP)": d[d.ctrl == "MPC-MILP"],
            "CR-MPC (MILP)": d[d.ctrl == "CR-MILP"]}
    fixed = [(l, d[d.ctrl == c]) for c, l in (("PF-MPC", "PF-MPC (LP)"), ("PF-MILP", "PF-MPC (MILP)"),
                                               ("Offline-MILP", "Offline (MILP)"),
                                               ("Offline-prefix", "Offline (LP, no min. load)"))]
    t, ch = _loyo_fam(d, fams, fixed)
    b = t[t.label == "Offline (MILP)"].set_index(["year", "seed"]).J_dual_MKRW
    t["gap_dual"] = 100 * (t.J_full_MKRW.values / b.loc[list(zip(t.year, t.seed))].values - 1)
    s = t.groupby("label").agg(cost=("total_cost_MKRW", "mean"), J=("J_full_MKRW", "mean"),
                               gap_dual_pct=("gap_dual", "mean"), DSR=("DSR", "mean"),
                               unmet=("unmet_kg", "mean"), n=("DSR", "size"))
    base = load(base_stage); keep = set(zip(d.year, d.seed))
    bm = base[(base.ctrl == "Offline-prefix") & np.array([(y, s_) in keep for y, s_ in zip(base.year, base.seed)])]
    bi = d[d.ctrl == "Offline-MILP"]
    res[stage] = dict(incumbent_DSR=float(bi.DSR.mean()), incumbent_J=float(bi.J_full_MKRW.mean()),summary=s.round(5).reset_index().to_dict("records"), chosen=ch.to_dict("records"),
                               dual_J=float(b.mean()), mip_gap_max=float(d[d.ctrl == "Offline-MILP"].mip_gap.max()),
                               base_bound_cost=float(bm.total_cost_MKRW.mean()), base_bound_DSR=float(bm.DSR.mean()),
                               base_bound_J=float(bm.J_full_MKRW.mean()),
                               pair_cr_milp_lp=paired(t, "CR-MPC (MILP)", "CR-MPC (LP)", n_boot=4000),
                               pair_cr_mpc_milp=paired(t, "CR-MPC (MILP)", "MPC tuned $R$ (MILP)", n_boot=4000))


def complete_months(res):
    if not (OUT / "complete_months_results.csv").exists():
        return
    d = load("complete_months")
    d["per"] = np.where(d.cfg.astype(str).str.contains("monthly"), "monthly", "cumulative")
    out = {}
    for per, base_stage in (("cumulative", "rev"), ("monthly", "monthly")):
        g = d[d.per == per]
        b = load(base_stage)
        keep = set(zip(g.year, g.seed)); grid = set(zip(g.ctrl, g.hp_s))
        b = b[np.array([(y, s_) in keep for y, s_ in zip(b.year, b.seed)])
              & np.array([(c, h) in grid for c, h in zip(b.ctrl, b.hp_s)])]
        t, ch = loyo(g); tb, chb = loyo(b)
        P = [("CR-MPC", "RB-React"), ("CR-MPC", "MPC (tuned R)")]
        out[per] = dict(summary=summarize(t).round(5).reset_index().to_dict("records"),
                        summary_full=summarize(tb).round(5).reset_index().to_dict("records"),
                        pairs=[paired(t, x, y, n_boot=4000) for x, y in P],
                        pairs_full=[paired(tb, x, y, n_boot=4000) for x, y in P])
    res["complete_months"] = out


def quantile_effect(res):
    """Previous (one order statistic too high) vs corrected conformal reserve."""
    old = OUT / "runs_preq" / "v16_summary.json"
    if not old.exists():
        return
    o = json.loads(old.read_text()); out = {}
    for k in ("rev", "monthly", "rev2", "fixedcap", "event"):
        if k in o and k in R16:
            so = {d["label"]: d for d in o[k]["summary"]}; sn = {d["label"]: d for d in R16[k]["summary"]}
            po = {(p["A"], p["B"]): p["mean_rel_pct"] for p in o[k]["pairs"]}
            pn = {(p["A"], p["B"]): p["mean_rel_pct"] for p in R16[k]["pairs"]}
            out[k] = dict(cr_cost_old=so["CR-MPC"]["cost"], cr_cost_new=sn["CR-MPC"]["cost"],
                          cr_DSR_old=so["CR-MPC"]["DSR"], cr_DSR_new=sn["CR-MPC"]["DSR"],
                          pairs={f"{a} vs {b}": [po.get((a, b)), pn.get((a, b))] for (a, b) in pn},
                          chosen_old=[c for c in o[k]["chosen"] if c["family"] == "CR-MPC"],
                          chosen_new=[c for c in R16[k]["chosen"] if c["family"] == "CR-MPC"])
    res["quantile_effect"] = out


def bounds_ext(res):
    """Lexicographic maximum-service bounds (terminal inventory controlled) and split inventory.
    Comparisons are like-for-like: cost-optimal vs cost-optimal and max-service vs max-service."""
    if not (OUT / "bounds_ext_results.csv").exists():
        return
    d = load("bounds_ext"); d["cfgk"] = d.cfg.astype(str); d["hp_s"] = d.hp_s.astype(str)
    d["per"] = np.where(d.cfgk.str.contains("monthly"), "monthly", "cumulative")
    d["cap"] = d.cfgk.str.extract(r"'split_cap': ([0-9.]+)")[0].astype(float).fillna(0.0)
    def row(x):
        return dict(n=int(len(x)), DSR=float(x.DSR.mean()), DSR_min=float(x.DSR.min()),
                    unmet=float(x.unmet_kg.mean()), cost=float(x.total_cost_MKRW.mean()),
                    grid=float(x.grid_cost_MKRW.mean()), J=float(x.J_full_MKRW.mean()),
                    S_T=float(x.S_T.mean()))
    def paired_d(x, y):
        x = x.set_index(["year", "seed"]); y = y.set_index(["year", "seed"]); j = x.index.intersection(y.index)
        dd = 100 * (x.loc[j].DSR - y.loc[j].DSR)
        dj = 100 * (x.loc[j].J_full_MKRW / y.loc[j].J_full_MKRW - 1)
        return dict(n=int(len(j)), dDSR_pp=float(dd.mean()), dDSR_pp_max=float(dd.max()),
                    dDSR_pp_min=float(dd.min()), dJ_pct=float(dj.mean()),
                    n_gain_gt_0p1pp=int((dd > 0.1).sum()))
    out = {}
    for per, stage in (("cumulative", "rev"), ("monthly", "monthly")):
        b = load(stage); g = d[(d.per == per)]
        co_g = b[b.ctrl == "Offline-prefix"]; co_p = b[b.ctrl == "Offline-LP"]
        o = {"rows": {}, "paired": {}}
        o["rows"]["cost-optimal, guard"] = row(co_g)
        o["rows"]["cost-optimal, period-end"] = row(co_p)
        for h in ("ST", "S0"):
            mg = g[(g.ctrl == "Offline-maxserv") & (g.hp_s == h)]
            mp = g[(g.ctrl == "Offline-LP-maxserv") & (g.hp_s == h)]
            o["rows"][f"max-service, guard, {h}"] = row(mg)
            o["rows"][f"max-service, period-end, {h}"] = row(mp)
            o["paired"][f"maxserv-guard-{h} vs cost-guard"] = paired_d(mg, co_g)
            o["paired"][f"maxserv-pend-{h} vs cost-pend"] = paired_d(mp, co_p)
        mgST = g[(g.ctrl == "Offline-maxserv") & (g.hp_s == "ST")]
        for cap in sorted(set(g.cap) - {0.0}, reverse=True):
            sc_ = g[(g.ctrl == "Offline-split") & (g.cap == cap)]
            sm_ = g[(g.ctrl == "Offline-split-maxserv") & (g.cap == cap)]
            o["rows"][f"split {cap:g} kg/h, cost-optimal"] = row(sc_)
            o["rows"][f"split {cap:g} kg/h, max-service ST"] = row(sm_)
            o["paired"][f"split{cap:g}-cost vs pooled-cost"] = paired_d(sc_, co_g)
            o["paired"][f"split{cap:g}-maxserv vs pooled-maxserv"] = paired_d(sm_, mgST)
        if (OUT / "split_fixed_results.csv").exists():      # tank size held at 462.5 kg
            f_ = load("split_fixed"); f_["cfgk"] = f_.cfg.astype(str)
            f_["per"] = np.where(f_.cfgk.str.contains("monthly"), "monthly", "cumulative")
            f_["cap"] = f_.cfgk.str.extract(r"'split_cap': ([0-9.]+)")[0].astype(float)
            for cap in sorted(set(f_.cap), reverse=True):
                x_ = f_[(f_.per == per) & (f_.cap == cap)]
                o["rows"][f"split {cap:g} kg/h, tanks 462.5 kg"] = row(x_)
                o["paired"][f"split{cap:g}-fixedtank vs pooled-cost"] = paired_d(x_, co_g)
        out[per] = o
    res["bounds_ext"] = out


def ci_other(res):
    if not (OUT / "ci_other_results.csv").exists():
        return
    d = load("ci_other"); out = {}
    for ci, g in d.groupby(d.cfg.astype(str)):
        c = ast.literal_eval(ci)["CI_cap"]
        t, ch = loyo(g)
        out[f"CI_elec={c:g}"] = dict(summary=summarize(t).round(5).reset_index().to_dict("records"),
                                     pairs=[paired(t, a, b, n_boot=4000) for a, b in
                                            [("CR-MPC", "RB-React"), ("CR-MPC", "MPC (tuned R)")]])
    base = load("monthly"); keep = set(zip(d.year, d.seed)); grid = set(zip(d.ctrl, d.hp_s))
    base = base[np.array([(y, s_) in keep for y, s_ in zip(base.year, base.seed)])
                & np.array([(c, h) in grid for c, h in zip(base.ctrl, base.hp_s)])]
    t, _ = loyo(base)
    out["CI_elec=4"] = dict(summary=summarize(t).round(5).reset_index().to_dict("records"),
                            pairs=[paired(t, a, b, n_boot=4000) for a, b in
                                   [("CR-MPC", "RB-React"), ("CR-MPC", "MPC (tuned R)")]])
    if (OUT / "bounds_ci_results.csv").exists():          # maximum-service check with headroom
        bc = load("bounds_ci"); bc["ci"] = bc.cfg.astype(str).str.extract(r"'CI_cap': ([0-9.]+)")[0].astype(float)
        cmp_ = {}
        for ci, g in bc.groupby("ci"):
            dd = d[d.cfg.astype(str).str.contains(f"'CI_cap': {ci}")]
            for ms, co in (("Offline-maxserv", "Offline-prefix"), ("Offline-LP-maxserv", "Offline-LP")):
                x = g[g.ctrl == ms].set_index(["year", "seed"]); y = dd[dd.ctrl == co].set_index(["year", "seed"])
                j = x.index.intersection(y.index)
                cmp_[f"CI_elec={ci:g} {ms}"] = dict(
                    n=int(len(j)), DSR_max=float(x.loc[j].DSR.mean()), DSR_cost=float(y.loc[j].DSR.mean()),
                    max_abs_unmet_diff_kg=float((x.loc[j].unmet_kg - y.loc[j].unmet_kg).abs().max()))
        out["maxserv_check"] = cmp_
    res["ci_other"] = out


def fixedcap_monthly(res):
    if not (OUT / "fixedcap_monthly_results.csv").exists():
        return
    d = load("fixedcap_monthly"); t, ch = loyo(d)
    res["fixedcap_monthly"] = dict(summary=summarize(t).round(5).reset_index().to_dict("records"),
                                   chosen=ch.to_dict("records"),
                                   pairs=[paired(t, a, b, n_boot=4000) for a, b in
                                          [("CR-MPC", "RB-React"), ("CR-MPC", "MPC (tuned R)"), ("CR-MPC", "MPC (R=0)")]])


def smpc_conv(res):
    if not (OUT / "smpc_conv_results.csv").exists():
        return
    parts = [load("smpc_conv"), load("smpc36"), load("smpcN")]
    if (OUT / "smpc_n100_results.csv").exists():
        parts.append(load("smpc_n100"))
    s = pd.concat(parts, ignore_index=True)
    r = load("rev"); r10 = r[r.ctrl == "SMPC"].copy(); r10["hp_s"] = "10"
    s = pd.concat([s, r10], ignore_index=True)
    s["N"] = s.hp_s.replace({"nan": "10", "[10, 0]": "10"})
    s = s[s.N.isin(["10", "25", "50", "100"])].drop_duplicates(["N", "year", "seed"])
    t, _ = loyo(r); cr = t[t.label == "CR-MPC"].set_index(["year", "seed"]).total_cost_MKRW
    mr = t[t.label == "MPC (tuned R)"].set_index(["year", "seed"]).total_cost_MKRW
    out = {}
    for sub, keys in (("12", [(y, sd) for y in (2020, 2021, 2022) for sd in range(4)]),
                      ("3", [(2021, 0), (2021, 1), (2022, 0)])):
        rows = {}
        for N, g in s.groupby("N"):
            g = g.set_index(["year", "seed"]); j = [k for k in keys if k in g.index]
            if len(j) < len(keys):
                continue
            rel = 100 * (g.loc[j].total_cost_MKRW / cr.loc[j] - 1)
            relm = 100 * (g.loc[j].total_cost_MKRW / mr.loc[j] - 1)
            rows[N] = dict(cost=float(g.loc[j].total_cost_MKRW.mean()), excess_over_CR_pct=float(rel.mean()),
                           excess_over_MPCR_pct=float(relm.mean()), CR_cost=float(cr.loc[j].mean()),
                           MPCR_cost=float(mr.loc[j].mean()), wins_vs_CR=int((rel < 0).sum()), n=len(j),
                           solve_ms=float(g.loc[j].solve_ms_mean.mean()), run_min=float(g.loc[j].runtime_s.mean() / 60))
        out[f"{sub} scenarios"] = rows
    if "100" in out.get("12 scenarios", {}):        # N=100 on the 12-scenario subset supersedes the 3-scenario check
        out.pop("3 scenarios", None)
    res["smpc_conv"] = out


# ----------------------------------------------------------------------------
def event_ext(res):
    """Event-level plant under both accounting periods, with settings re-selected on the
    event-level runs and with the settings selected on the hourly plant transferred."""
    out = {}
    cols = ["DSR", "ev_mass_DSR", "ev_incomplete_pct", "ev_incomplete_bus_pct", "ev_episodes", "total_cost_MKRW"]
    for per, ev_st, hr_st in (("cumulative", "event", "rev"), ("monthly", "event_monthly", "monthly")):
        if not (OUT / f"{ev_st}_results.csv").exists():
            continue
        ev, hr = load(ev_st), load(hr_st)
        th, chh = loyo(hr)
        fixed = {(r.test_year, r.family): r.hp for r in chh.itertuples()}
        tre, _ = loyo(ev)
        ttr, _ = loyo(ev, fixed_hp=fixed)
        labs = ["RB-React", "RB-TOU", "MPC (R=0)", "MPC (tuned R)", "CR-MPC", "PF-MPC"]
        rows = []
        for lab in labs:
            if lab not in set(tre.label):
                continue
            a, b = tre[tre.label == lab], ttr[ttr.label == lab]
            h = th[th.label == lab]
            rows.append(dict(label=lab, hourly_DSR=float(h.DSR.mean()), hourly_cost=float(h.total_cost_MKRW.mean()),
                             **{f"re_{c}": float(a[c].mean()) for c in cols},
                             **{f"tr_{c}": float(b[c].mean()) for c in cols}))
        pairs = {}
        for name, t in (("reselected", tre), ("transferred", ttr), ("hourly", th)):
            pairs[name] = [paired(t, "CR-MPC", x, n_boot=2000) for x in ("RB-React", "MPC (tuned R)")]
        out[per] = dict(rows=rows, pairs=pairs)
    res["event_ext"] = out


# ----------------------------------------------------------------------------
def main():
    res = {}
    estimands(res); carbon_forms(res); dayofmonth(res); milp(res); chrono(res); smpc36(res); sens_sec(res)
    tiebreak_check(res)
    strongest(res)
    consolidated(res)
    monthly_aware(res); monthly_aware(res, "fixedcap_monthly", "fixedcap_aware", "fixedcap_aware"); milp_monthly(res); milp_monthly(res, "milp_cum3", "rev"); complete_months(res); quantile_effect(res)
    bounds_ext(res); ci_other(res); fixedcap_monthly(res); smpc_conv(res); penalty_monthly(res); milp_hint(res); event_ext(res)
    (OUT / "v18_summary.json").write_text(json.dumps(res, indent=1, default=str), newline="\n")
    print(json.dumps(res, indent=1, default=str)[:6000])


if __name__ == "__main__":
    main()
