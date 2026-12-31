"""Main analyses (leave-one-resource-year-out everywhere).

Objectives
  cost  : operating cost of the scoring window (days 29-257), grid + unmet penalty.
          Used for hyper-parameter selection and for the controller tables.
  J     : bound-comparable objective over the whole run from the common initial
          state, with the terminal inventory valued at V_T:
              J = sum_t (pi g + c_u u) - V_T (S_T - S_0).
          The offline bounds minimize J, so they are valid lower bounds on every
          controller's J (checked scenario by scenario below).  Gaps and the
          sequential comparison use J.
"""
from __future__ import annotations
import ast
import sys, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
sys.path.insert(0, str(Path(__file__).parent))
from experiment import ROOT

OUT = ROOT / "outputs"; PAP = ROOT / "paper"; PAP.mkdir(exist_ok=True)
FAMS = {"RB-React": "RB-React", "RB-TOU": "RB-TOU", "MPC": "MPC (tuned R)", "CR-MPC": "CR-MPC",
        "CR-INV": "CR-MPC (inventory score)", "CR-Wperf": "CR-MPC, perfect wind",
        "CR-Dperf": "CR-MPC, perfect demand", "CR2": "CR-MPC (recourse horizon)"}
FIXED = [("MPC", "0", "MPC (R=0)"), ("PF-MPC", "nan", "PF-MPC"), ("Q-MPC", "nan", "Q-MPC (P10 wind)"),
         ("SMPC", "nan", "SMPC (N=10)"), ("Offline-LP", "nan", "Offline (relaxed)"),
         ("Offline-prefix", "nan", "Offline (feasible)")]
ORDER = ["RB-React", "RB-TOU", "MPC (R=0)", "Q-MPC (P10 wind)", "SMPC (N=10)", "MPC (tuned R)", "CR-MPC",
         "CR-MPC (inventory score)", "CR-MPC, perfect demand", "CR-MPC, perfect wind", "PF-MPC",
         "Offline (feasible)", "Offline (relaxed)"]
YL = {2020: "2020/21", 2021: "2021/22", 2022: "2022/23"}


def load(stage):
    df = pd.read_csv(OUT / f"{stage}_results.csv")
    df["hp_s"] = df.hp.astype(object).where(df.hp.notna(), "nan").astype(str)
    df["hp_s"] = df.hp_s.str.replace(r"^(\d+)\.0$", r"\1", regex=True)
    return df


def loyo(df, metric="total_cost_MKRW", fixed_hp=None):
    """fixed_hp: optional {(test_year, family_label): hp_s} to TRANSFER settings
    selected elsewhere instead of re-selecting on this data."""
    rows, chosen = [], []
    for yt in sorted(df.year.unique()):
        tr, te = df[df.year != yt], df[df.year == yt]
        for fam, lab in FAMS.items():
            if fam not in set(df.ctrl):
                continue
            if fixed_hp is not None and (yt, lab) in fixed_hp:
                hb = fixed_hp[(yt, lab)]
                avail = set(df[df.ctrl == fam].hp_s)
                if hb not in avail:                 # reduced grid: nearest available setting
                    try:
                        hb = min(avail, key=lambda h: abs(float(h) - float(hb)))
                    except ValueError:
                        pass
            else:
                hb = tr[tr.ctrl == fam].groupby("hp_s")[metric].mean().idxmin()
            chosen.append(dict(test_year=yt, family=lab, hp=hb))
            x = te[(te.ctrl == fam) & (te.hp_s == hb)].copy(); x["label"] = lab; rows.append(x)
        for c, hp, lab in FIXED:
            x = te[(te.ctrl == c) & (te.hp_s == hp)].copy()
            if len(x):
                x["label"] = lab; rows.append(x)
    t = pd.concat(rows, ignore_index=True)
    b = t[t.label == "Offline (feasible)"].set_index(["year", "seed"])
    key = list(zip(t.year, t.seed))
    t["gapJ"] = 100 * (t.J_full_MKRW / b.J_full_MKRW.loc[key].values - 1)
    t["gap"] = 100 * (t.total_cost_MKRW / b.total_cost_MKRW.loc[key].values - 1)
    return t, pd.DataFrame(chosen)


def summarize(t):
    return t.groupby("label").agg(cost=("total_cost_MKRW", "mean"), cost_sd=("total_cost_MKRW", "std"),
                                  J=("J_full_MKRW", "mean"), gapJ=("gapJ", "mean"), gap=("gap", "mean"),
                                  grid=("grid_cost_MKRW", "mean"), unmet=("unmet_kg", "mean"),
                                  DSR=("DSR", "mean"), CI=("CI", "mean"), curt=("curtail_pct", "mean"),
                                  S_T=("S_T", "mean"), n=("DSR", "size")).reindex(
        [o for o in ORDER if o in set(t.label)])


def paired(t, a, b, metric="total_cost_MKRW", n_boot=10000):
    x = t[t.label == a].set_index(["year", "seed"])[metric]
    y = t[t.label == b].set_index(["year", "seed"])[metric]
    j = x.index.intersection(y.index)
    d = (x[j] - y[j]).values; rel = 100 * d / y[j].values
    p = wilcoxon(d).pvalue if np.any(d != 0) else np.nan
    rng = np.random.default_rng(0)
    yrs = np.array([k[0] for k in j]); uy = np.unique(yrs)
    by = {u: rel[yrs == u] for u in uy}
    bs = []
    for _ in range(n_boot):
        ys = rng.choice(uy, len(uy))
        bs.append(np.mean(np.concatenate([rng.choice(by[u], len(by[u])) for u in ys])))
    # inference conditional on the three wind years: resample realizations only
    bc = [np.mean(np.concatenate([rng.choice(by[u], len(by[u])) for u in uy])) for _ in range(n_boot)]
    return dict(A=a, B=b, n=len(j), mean_rel_pct=float(rel.mean()),
                ci_lo=float(np.percentile(bs, 2.5)), ci_hi=float(np.percentile(bs, 97.5)),
                cc_lo=float(np.percentile(bc, 2.5)), cc_hi=float(np.percentile(bc, 97.5)),
                wins=int((d < 0).sum()), p=float(p),
                per_year={int(u): float(by[u].mean()) for u in uy},
                wins_year={int(u): int((by[u] < 0).sum()) for u in uy},
                n_year={int(u): int(len(by[u])) for u in uy},
                years_same_sign=int(sum(np.sign(by[u].mean()) == np.sign(rel.mean()) for u in uy)))


def bound_check(df):
    """Every controller's J must be >= the feasible bound's J in the same scenario."""
    b = df[df.ctrl == "Offline-prefix"].set_index(["year", "seed"]).J_full_MKRW
    r = df[df.ctrl == "Offline-LP"].set_index(["year", "seed"]).J_full_MKRW
    c = df[~df.ctrl.isin(["Offline-prefix", "Offline-LP"])]
    v = c.J_full_MKRW.values - b.loc[list(zip(c.year, c.seed))].values
    return dict(n_runs=int(len(c)), violations=int((v < -1e-6).sum()), min_margin_MKRW=float(v.min()),
                relaxed_le_feasible=bool((r.loc[b.index] <= b + 1e-6).all()))


def sequential(m):
    """Sequential comparison of SELECTED policies (not a unique causal decomposition)."""
    steps = [("RB-React", "MPC (R=0)", "receding-horizon planning"),
             ("MPC (R=0)", "MPC (tuned R)", "adding a constant reserve"),
             ("MPC (tuned R)", "CR-MPC", "conformal calibration of the reserve"),
             ("CR-MPC", "PF-MPC", "residual forecast error"),
             ("PF-MPC", "Offline (feasible)", "finite horizon")]
    gap = m["RB-React"] - m["Offline (feasible)"]
    return [dict(step=s, frm=a, to=b, delta=float(m[b] - m[a]), share=float((m[a] - m[b]) / gap))
            for a, b, s in steps], float(gap)


def reserve_split(m):
    r = m["MPC (R=0)"] - m["MPC (tuned R)"]; c = m["MPC (tuned R)"] - m["CR-MPC"]
    return dict(reserve_value=float(r), calibration_value=float(c), total=float(r + c),
                reserve_share=float(r / (r + c)) if r + c != 0 else float("nan"))


PAIRS = [("CR-MPC", "RB-React"), ("CR-MPC", "RB-TOU"), ("CR-MPC", "MPC (R=0)"), ("CR-MPC", "Q-MPC (P10 wind)"),
         ("CR-MPC", "SMPC (N=10)"), ("CR-MPC", "MPC (tuned R)"), ("MPC (tuned R)", "RB-React"),
         ("MPC (tuned R)", "MPC (R=0)"), ("CR-MPC (inventory score)", "CR-MPC"), ("PF-MPC", "CR-MPC")]


# ----------------------------------------------------------------------------
def main_rev(res):
    df = load("rev")
    t, ch = loyo(df)
    s = summarize(t)
    m = s.J
    pr = [paired(t, a, b) for a, b in PAIRS if a in set(t.label) and b in set(t.label)]
    seqJ, gapJ = sequential(m); seqC, gapC = sequential(s.cost)
    res["rev"] = dict(summary=s.round(6).reset_index().to_dict("records"), chosen=ch.to_dict("records"),
                      pairs=pr, pairs_J=[paired(t, a, b, "J_full_MKRW") for a, b in PAIRS[:7]],
                      seqJ=seqJ, gapJ=gapJ, seqC=seqC, gapC=gapC,
                      split_J=reserve_split(m), split_cost=reserve_split(s.cost),
                      bound_check=bound_check(df))
    # reserve frontier (all settings pooled over 36 scenarios)
    fr = df[df.ctrl.isin(["MPC", "CR-MPC", "CR-INV"])].groupby(["ctrl", "hp_s"]).agg(
        cost=("total_cost_MKRW", "mean"), J=("J_full_MKRW", "mean"), unmet=("unmet_kg", "mean"),
        grid=("grid_cost_MKRW", "mean"), DSR=("DSR", "mean")).reset_index()
    fr.round(4).to_csv(OUT / "v16_frontier.csv", index=False)
    res["rev"]["frontier_range"] = {c: [float(fr[fr.ctrl == c].cost.min()), float(fr[fr.ctrl == c].cost.max())]
                                    for c in ("MPC", "CR-MPC", "CR-INV")}
    # reserve diagnostics per setting (pooled 36 scenarios)
    dcols = [c for c in df.columns if c.startswith(("covsc_", "covinv_", "Rmean_"))] + \
        ["openloop_depl24_pct", "breach_pct", "P_unmet_given_breach", "P_unmet_given_nobreach",
         "low_episodes", "low_episode_mean_h"]
    dg = df[df.ctrl.isin(["MPC", "CR-MPC", "CR-INV"])].groupby(["ctrl", "hp_s"])[dcols].mean()
    dg.round(4).to_csv(OUT / "v16_reserve_diag.csv")
    dgy = df[df.ctrl == "CR-MPC"].groupby(["hp_s", "year"])[[c for c in dcols if c.startswith("cov")]].mean()
    dgy.round(4).to_csv(OUT / "v16_reserve_diag_year.csv")
    res["rev"]["diag"] = dg.round(4).reset_index().to_dict("records")
    # carbon-guard clipping and slack (all MPC-type runs)
    mp = df[df.ctrl.isin(["MPC", "CR-MPC", "CR-INV", "PF-MPC", "Q-MPC", "SMPC", "CR-Wperf", "CR-Dperf"])]
    rb = df[df.ctrl.isin(["RB-React", "RB-TOU"])]
    res["rev"]["clip"] = dict(
        mpc_clip_carbon_h_max=int(mp.clip_carbon_h.max()), mpc_clip_carbon_MWh_max=float(mp.clip_carbon_MWh.max()),
        mpc_sig_used_max=int(mp.sig_used.max()), mpc_exec_reduced_h_mean=float(mp.clip_tank_h.mean()),
        mpc_exec_reduced_MWh_mean=float(mp.clip_tank_MWh.mean()),
        rb_clip_carbon_h_mean=float(rb.clip_carbon_h.mean()), rb_clip_carbon_MWh_mean=float(rb.clip_carbon_MWh.mean()),
        n_solves=int(mp.n_solves.sum()), solve_ms_mean=float((mp.solve_ms_mean * mp.n_solves).sum() / mp.n_solves.sum()),
        solve_ms_p99=float(mp[mp.ctrl != "SMPC"].solve_ms_p99.mean()), solve_ms_max=float(mp[mp.ctrl != "SMPC"].solve_ms_max.max()),
        n_fail=int(mp.n_fail.sum()))
    res["rev"]["runtime_s"] = df.groupby("ctrl").runtime_s.mean().round(2).to_dict()
    write_main_tables(s, pr, res["rev"])
    return t, ch


def generic(stage, res, transfer=None, label=None, extra=()):
    df = load(stage)
    more = [load(e) for e in extra if (OUT / f"{e}_results.csv").exists()]
    if more:                                    # e.g. scenario MPC run in a separate stage
        df = pd.concat([df] + more, ignore_index=True)
    t, ch = loyo(df)
    out = dict(summary=summarize(t).round(6).reset_index().to_dict("records"), chosen=ch.to_dict("records"),
               bound_check=bound_check(df))
    labs = set(t.label)
    out["pairs"] = [paired(t, a, b, n_boot=4000) for a, b in
                    [("CR-MPC", "RB-React"), ("CR-MPC", "RB-TOU"), ("CR-MPC", "MPC (R=0)"),
                     ("CR-MPC", "MPC (tuned R)"), ("MPC (R=0)", "RB-React"), ("PF-MPC", "CR-MPC"),
                     ("CR-MPC", "SMPC (N=10)")]
                    if a in labs and b in labs]
    if transfer is not None:
        tt, _ = loyo(df, fixed_hp=transfer)
        out["transfer_summary"] = summarize(tt).round(4).reset_index().to_dict("records")
    res[label or stage] = out
    return t, df


def by_variant(stage, key_fn, res, base_chosen):
    df = load(stage)
    df["variant"] = df.cfg.map(key_fn)
    tr = {(r.test_year, r.family): r.hp for r in base_chosen.itertuples()}
    out = {}
    for v, g in df.groupby("variant"):
        t, ch = loyo(g)
        tt, _ = loyo(g, fixed_hp=tr)
        out[v] = dict(retuned=summarize(t).round(4).reset_index().to_dict("records"),
                      transfer=summarize(tt).round(4).reset_index().to_dict("records"),
                      chosen=ch.to_dict("records"), bound_check=bound_check(g))
    res[stage] = out
    return out


def sens_key(cfg):
    c = ast.literal_eval(cfg) if isinstance(cfg, str) else cfg
    c = {k: v for k, v in c.items() if k not in ("ratio", "CI_cap")}
    return ", ".join(f"{k}={v}" for k, v in sorted(c.items())) or "base"


def map_key(cfg):
    c = ast.literal_eval(cfg) if isinstance(cfg, str) else cfg
    return f"r={c['ratio']}, CI={c['CI_cap']}"


# ----------------------------------------------------------------------------
def write_main_tables(s, pr, r):
    L = [r"\begin{table}[!htbp]", r"\centering",
         r"\caption{Leave-one-resource-year-out evaluation at the 4~kgCO$_2$e/kgH$_2$ limit (36 test scenarios: "
         r"3 held-out resource-years $\times$ 12 demand realizations; every hyper-parameter selected on the two other "
         r"years). Cost: scoring window (days 29--257). $J$: whole run from the common initial state with the terminal "
         r"inventory valued at $V_T$, the objective minimized by the offline bounds; gap relative to the feasible bound. "
         r"$S_T$: final inventory.}", r"\label{tab:loyo}", r"\small", r"\setlength{\tabcolsep}{3pt}",
         r"\resizebox{\textwidth}{!}{\begin{tabular}{lrrrrrrrr}", r"\toprule",
         r"Controller & Cost (M KRW) & $J$ (M KRW) & Gap$_J$ (\%) & Grid (M KRW) & Unmet (kg) & DSR & CI$^{a}$ & $S_T$ (kg)\\",
         r"\midrule"]
    for lab, x in s.iterrows():
        name = lab + (" (proposed)" if lab == "CR-MPC" else "")
        c = f"{x.cost:.2f} $\\pm$ {x.cost_sd:.2f}"
        if lab == "CR-MPC": c = r"\textbf{" + c + "}"
        L.append(f"{name} & {c} & {x.J:.2f} & {x.gapJ:.1f} & {x.grid:.2f} & {x.unmet:.0f} & {x.DSR:.3f} & "
                 f"{x.CI:.2f} & {x.S_T:.0f}\\\\")
        if lab in ("RB-TOU", "CR-MPC (inventory score)", "PF-MPC"): L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}}", r"\\[2pt]\raggedright\footnotesize $^{a}$ Realized cumulative "
          r"kgCO$_2$e/kgH$_2$ over the whole run. The period-end bound (i) imposes the cap only on the period total.",
          r"\end{table}"]
    (PAP / "tab_loyo.tex").write_text("\n".join(L), newline="\n")
    L = [r"\begin{table}[!htbp]", r"\centering",
         r"\caption{Paired cost comparisons in the leave-one-year-out evaluation ($n=36$). $\Delta$: mean over scenarios of the relative cost difference of A "
         r"to B. CI$_{\mathrm{yr}}$: two-level bootstrap (resource-years, then realizations within years), an "
         r"indication of uncertainty across wind years that rests on only three years. CI$_{\mid\mathrm{yr}}$: "
         r"realizations resampled within the three observed years (inference conditional on those years). "
         r"W: scenarios in which A is cheaper; exact Wilcoxon $p$ (conditional on the observed years); per-year means.}",
         r"\label{tab:loyopairs}", r"\small", r"\resizebox{\textwidth}{!}{\begin{tabular}{lrrrrr}", r"\toprule",
         r"A vs B & $\Delta$ (\%) & CI$_{\mathrm{yr}}$ & CI$_{\mid\mathrm{yr}}$ & W, $p$ & 2020/21, 2021/22, 2022/23 (\%)\\",
         r"\midrule"]
    for x in pr:
        py = ", ".join(f"{v:+.1f}" for v in x["per_year"].values())
        pt = "$<$0.001" if x["p"] < 1e-3 else f"{x['p']:.3f}"
        L.append(f"{x['A']} vs {x['B']} & {x['mean_rel_pct']:+.2f} & [{x['ci_lo']:+.2f}, {x['ci_hi']:+.2f}] & "
                 f"[{x['cc_lo']:+.2f}, {x['cc_hi']:+.2f}] & {x['wins']}/{x['n']}, {pt} & {py}\\\\")
    L += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    (PAP / "tab_loyopairs.tex").write_text("\n".join(L), newline="\n")


def write_coverage_table(res):
    dg = pd.read_csv(OUT / "v16_reserve_diag.csv", dtype={"hp_s": str})
    L = [r"\begin{table}[!htbp]", r"\centering",
         r"\caption{Reserve diagnostics pooled over the 36 scenarios (descriptive; consecutive horizons overlap). "
         r"Score: share of issue times at which the cumulative net-supply score~\eqref{eq:score} did not exceed the reserve. "
         r"Inventory: share at which the realized open-loop inventory error of the committed plan (plan replayed "
         r"through the plant with realized wind and fills, including tank, rating and carbon-guard limits) did not "
         r"exceed the reserve. Breach: hours ending below $S_{\min}+R_{t,0}$; $P(u\mid\cdot)$: share of those hours "
         r"with unmet demand.}", r"\label{tab:coverage}", r"\small", r"\setlength{\tabcolsep}{3pt}",
         r"\resizebox{\textwidth}{!}{\begin{tabular}{llrrrrrrrrr}", r"\toprule",
         r"Reserve & Target & \multicolumn{3}{c}{Score coverage, lead (h)} & \multicolumn{3}{c}{Inventory coverage, lead (h)} "
         r"& Mean $R_{24}$ & Breach & $P(u\mid$breach$)$\\", r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
         r" & & 1 & 12 & 48 & 1 & 12 & 48 & (kg) & (\% h) & \\", r"\midrule"]
    def row(name, tgt, x, sc=True):
        f = lambda k: f"{x[k]:.3f}" if (k in x and pd.notna(x[k])) else "--"
        return (f"{name} & {tgt} & {f('covsc_L1') if sc else '--'} & {f('covsc_L12') if sc else '--'} & "
                f"{f('covsc_L48') if sc else '--'} & {f('covinv_L1')} & {f('covinv_L12')} & {f('covinv_L48')} & "
                f"{x['Rmean_L24']:.0f} & {x['breach_pct']:.1f} & "
                + (f"{x['P_unmet_given_breach']:.2f}" if pd.notna(x['P_unmet_given_breach']) else "--") + "\\\\")
    for a in ("0.3", "0.1", "0.05", "0.02"):
        x = dg[(dg.ctrl == "CR-MPC") & (dg.hp_s == a)].iloc[0]
        L.append(row(f"CR-MPC, $\\alpha={a}$", f"{1 - float(a):.2f}", x))
    L.append(r"\midrule")
    for a in ("0.3", "0.1", "0.05"):
        q = dg[(dg.ctrl == "CR-INV") & (dg.hp_s == a)]
        if len(q):
            L.append(row(f"Inventory score, $\\alpha={a}$", f"{1 - float(a):.2f}", q.iloc[0], sc=False))
    L.append(r"\midrule")
    for R in ("0", "50", "100"):
        q = dg[(dg.ctrl == "MPC") & (dg.hp_s == R)]
        if len(q):
            L.append(row(f"Constant $R={R}$~kg", "--", q.iloc[0]))
    L += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    (PAP / "tab_coverage.tex").write_text("\n".join(L), newline="\n")


GAPCOLS = ["RB-React", "RB-TOU", "MPC (R=0)", "MPC (tuned R)", "CR-MPC", "PF-MPC"]


def write_sens_table(res):
    sens = res["sens"]
    names = {"base": "Base case", "profile=uniform": "Arrivals uniform 08--20 h", "profile=depot": "Arrivals bus-depot",
             "S_max=500.0": "Tank 500 kg", "S_max=2000.0": "Tank 2000 kg", "tariff_mult=1.3": "Tariff $\\times$1.3",
             "c_unmet=10000.0": "$c_u=10{,}000$", "c_unmet=40000.0": "$c_u=40{,}000$",
             "fill_cv=0.2": "Fill-size CV 0.2", "fill_cv=0.5": "Fill-size CV 0.5",
             "h_min_frac=0.05": "Min. load 5\\% (idle)", "h_min_frac=0.1": "Min. load 10\\% (idle)",
             "h_min_frac=0.2, h_min_mode=topup": "Min. load 20\\% (grid top-up)", "S_min=150.0": "Heel 150 kg"}
    L = [r"\begin{table}[!htbp]", r"\centering",
         r"\caption{Sensitivity (cap 4~kgCO$_2$e/kgH$_2$, $r=1.0$; 12 scenarios per variant, leave-one-year-out). "
         r"Entries: mean gap of $J$ to the feasible bound of the same variant (\%). T: settings transferred from the "
         r"base-case selection of the same fold (nearest setting of the reduced grid); R: settings re-selected within the "
         r"variant. Minimum-load cases are applied in the plant only; controllers and bounds plan without them, so the "
         r"bound is valid but loose and the gaps are large.}", r"\label{tab:sens}", r"\small",
         r"\setlength{\tabcolsep}{2.5pt}", r"\resizebox{\textwidth}{!}{\begin{tabular}{lrrrrrrrrrr}", r"\toprule",
         r" & RB-React & RB-TOU & MPC $R{=}0$ & \multicolumn{2}{c}{MPC tuned $R$} & \multicolumn{2}{c}{CR-MPC} & PF-MPC & "
         r"DSR$_{\mathrm{CR}}$ & DSR$_{\mathrm{bnd}}$\\", r"\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
         r"Variant & R & R & & T & R & T & R & & R & \\", r"\midrule"]
    order = ["profile=uniform", "profile=depot", "fill_cv=0.2", "fill_cv=0.5", "S_max=500.0", "S_max=2000.0",
             "S_min=150.0", "h_min_frac=0.05", "h_min_frac=0.1", "h_min_frac=0.2, h_min_mode=topup",
             "tariff_mult=1.3", "c_unmet=10000.0", "c_unmet=40000.0"]
    for v in order:
        if v not in sens: continue
        R_ = {d["label"]: d for d in sens[v]["retuned"]}; T_ = {d["label"]: d for d in sens[v]["transfer"]}
        g = lambda D, l: f"{D[l]['gapJ']:.1f}" if l in D else "--"
        L.append(f"{names.get(v, v)} & {g(R_, 'RB-React')} & {g(R_, 'RB-TOU')} & {g(R_, 'MPC (R=0)')} & "
                 f"{g(T_, 'MPC (tuned R)')} & {g(R_, 'MPC (tuned R)')} & {g(T_, 'CR-MPC')} & {g(R_, 'CR-MPC')} & "
                 f"{g(R_, 'PF-MPC')} & {R_['CR-MPC']['DSR']:.3f} & {R_['Offline (feasible)']['DSR']:.3f}\\\\")
    L += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    (PAP / "tab_sens.tex").write_text("\n".join(L), newline="\n")


def write_regime_table(res):
    """Monthly accounting, cap 2, fixed capacity and event-level service in one table."""
    rows = [("Base (cumulative, matched capacity)", "rev"), ("Monthly accounting", "monthly"),
            ("Cap 2 kgCO$_2$e/kgH$_2$", "rev2"), ("Fixed capacity (training years)", "fixedcap"),
            ("Event-level execution", "event")]
    L = [r"\begin{table}[!htbp]", r"\centering",
         r"\caption{Operating regimes (36 leave-one-year-out scenarios each). Mean cost (M KRW, scoring window), "
         r"DSR and gap of $J$ to the feasible bound of the same regime (\%).}", r"\label{tab:regimes}", r"\small",
         r"\setlength{\tabcolsep}{3pt}", r"\resizebox{\textwidth}{!}{\begin{tabular}{lrrrrrrrr}", r"\toprule",
         r"Regime & RB-React & RB-TOU & MPC $R{=}0$ & MPC tuned $R$ & CR-MPC & PF-MPC & Bound & DSR (CR / bound)\\",
         r"\midrule"]
    for name, k in rows:
        if k not in res: continue
        S = {d["label"]: d for d in res[k]["summary"]}
        c = lambda l: (f"{S[l]['cost']:.1f} ({S[l]['gapJ']:.1f})" if l in S else "--")
        L.append(f"{name} & {c('RB-React')} & {c('RB-TOU')} & {c('MPC (R=0)')} & {c('MPC (tuned R)')} & "
                 f"{c('CR-MPC')} & {c('PF-MPC')} & {S['Offline (feasible)']['cost']:.1f} & "
                 f"{S['CR-MPC']['DSR']:.3f} / {S['Offline (feasible)']['DSR']:.3f}\\\\")
    L += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    (PAP / "tab_regimes.tex").write_text("\n".join(L), newline="\n")


def event_summary(res):
    df = load("event"); hr = load("rev")
    t, ch = loyo(df)
    th, _ = loyo(hr)
    cols = ["DSR", "ev_mass_DSR", "ev_bus_mass_DSR", "ev_incomplete_pct", "ev_incomplete_bus_pct",
            "ev_incomplete_car_pct", "ev_failed_pct", "ev_episodes", "ev_episode_mean_h", "ev_episode_max_h",
            "total_cost_MKRW"]
    e = t.groupby("label")[cols].mean().reindex([o for o in ORDER if o in set(t.label)])
    h = th.groupby("label")[["DSR", "total_cost_MKRW", "unmet_hours"]].mean()
    e["hourly_DSR"] = h.DSR.reindex(e.index); e["hourly_cost"] = h.total_cost_MKRW.reindex(e.index)
    e["ev_episode_max_h_max"] = t.groupby("label").ev_episode_max_h.max().reindex(e.index)
    res["event_detail"] = e.round(4).reset_index().to_dict("records")
    res["event_pairs"] = [paired(t, a, b, n_boot=4000) for a, b in [("CR-MPC", "RB-React"), ("CR-MPC", "MPC (tuned R)"),
                                                                    ("CR-MPC", "RB-TOU")]]
    L = [r"\begin{table}[!htbp]", r"\centering",
         r"\caption{Event-level service check (36 leave-one-year-out scenarios). Hourly decisions and carbon guard are "
         r"unchanged; within each hour production accrues minute by minute and each fill is served at its arrival "
         r"minute from the inventory then available. Incomplete: fills that received less than their reconstructed "
         r"quantity. Episodes: runs of consecutive hours with an incomplete fill (scoring window).}",
         r"\label{tab:event}", r"\small", r"\setlength{\tabcolsep}{3pt}",
         r"\resizebox{\textwidth}{!}{\begin{tabular}{lrrrrrrrr}", r"\toprule",
         r"Controller & DSR (hourly) & DSR (event) & Comm. DSR & Incompl. (\%) & Comm. (\%) & Pass. (\%) & Episodes & "
         r"Mean / max (h)\\", r"\midrule"]
    for lab, x in e.iterrows():
        if lab.startswith("Offline"): continue
        L.append(f"{lab} & {x.hourly_DSR:.3f} & {x.ev_mass_DSR:.3f} & {x.ev_bus_mass_DSR:.3f} & "
                 f"{x.ev_incomplete_pct:.2f} & {x.ev_incomplete_bus_pct:.2f} & {x.ev_incomplete_car_pct:.2f} & "
                 f"{x.ev_episodes:.1f} & {x.ev_episode_mean_h:.1f} / {x.ev_episode_max_h_max:.0f}\\\\")
    L += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    (PAP / "tab_event.tex").write_text("\n".join(L), newline="\n")


def service_select(res):
    df = load("rev"); out = []
    for target in (0.985, 0.990):
        rows = []
        for yt in (2020, 2021, 2022):
            tr, te = df[df.year != yt], df[df.year == yt]
            for fam, lab in (("MPC", "MPC (const. R)"), ("CR-MPC", "CR-MPC")):
                g = tr[tr.ctrl == fam].groupby("hp_s").agg(DSR=("DSR", "mean"), grid=("grid_cost_MKRW", "mean"))
                feas = g[g.DSR >= target]
                hb = (feas if len(feas) else g.sort_values("DSR", ascending=False).head(1)).grid.idxmin()
                x = te[(te.ctrl == fam) & (te.hp_s == hb)].copy(); x["label"] = lab; x["sel"] = hb; rows.append(x)
        t = pd.concat(rows)
        s = t.groupby("label").agg(grid=("grid_cost_MKRW", "mean"), DSR=("DSR", "mean"), unmet=("unmet_kg", "mean"),
                                   cost=("total_cost_MKRW", "mean"))
        out.append(dict(target=target, summary=s.round(6).reset_index().to_dict("records"),
                        grid_pair=paired(t, "CR-MPC", "MPC (const. R)", "grid_cost_MKRW", 4000),
                        cost_pair=paired(t, "CR-MPC", "MPC (const. R)", "total_cost_MKRW", 4000),
                        sel=t.groupby(["label", "year"]).sel.first().astype(str).to_dict()))
    res["service_select"] = [{**o, "sel": {f"{k[0]}|{k[1]}": v for k, v in o["sel"].items()}} for o in out]


def tiebreak_summary(res):
    """Defer (base) vs advance tie-break among equal-price hours, LOYO in each regime."""
    out = {}
    regimes = [("cumulative", "rev", "tiebreak"), ("monthly", "monthly", "tiebreak_monthly"),
               ("event", "event", "tiebreak_event")]
    global FAMS, FIXED
    F0, X0 = FAMS, FIXED
    for name, base_stage, tb_stage in regimes:
        if not (OUT / f"{tb_stage}_results.csv").exists() or not (OUT / f"{base_stage}_results.csv").exists():
            continue
        b = load(base_stage); d = load(tb_stage)
        tb, _ = loyo(b)
        FAMS = {"MPC-adv": "MPC (tuned R)", "CR-adv": "CR-MPC"}
        FIXED = [("MPC-adv", "0", "MPC (R=0)"), ("PF-adv", "nan", "PF-MPC"), ("Offline-prefix", "nan", "Offline (feasible)")]
        ta, cha = loyo(pd.concat([d, b[b.ctrl.isin(["Offline-prefix", "RB-React"])]], ignore_index=True))
        FAMS, FIXED = F0, X0
        sb, sa = summarize(tb), ta.groupby("label").agg(cost=("total_cost_MKRW", "mean"), J=("J_full_MKRW", "mean"),
                                                         gapJ=("gapJ", "mean"), DSR=("DSR", "mean"),
                                                         unmet=("unmet_kg", "mean"))
        rb = tb[tb.label == "RB-React"].copy()
        ta2 = pd.concat([ta, rb], ignore_index=True)
        o = dict(defer=sb[["cost", "J", "gapJ", "DSR", "unmet"]].round(4).to_dict("index"),
                 advance=sa.round(4).to_dict("index"), chosen_adv=cha.to_dict("records"),
                 pairs_adv=[paired(ta2, a, b_, n_boot=4000) for a, b_ in
                            [("CR-MPC", "MPC (tuned R)"), ("CR-MPC", "MPC (R=0)"), ("MPC (R=0)", "RB-React"),
                             ("CR-MPC", "RB-React")]])
        if name == "cumulative":
            m = ta2.groupby("label").J_full_MKRW.mean()
            o["seqJ_adv"], o["gapJ_adv"] = sequential(m)
        out[name] = o
    res["tiebreak"] = out
    L = [r"\begin{table}[!htbp]", r"\centering",
         r"\caption{Sensitivity to the tie-break among equal-price hours (36 leave-one-year-out scenarios per regime; "
         r"settings re-selected for each rule). Defer: purchases among equally optimal plans are postponed (base case); "
         r"advance: they are brought forward. Mean scoring-window cost (M KRW) and DSR.}", r"\label{tab:tiebreak}",
         r"\small", r"\setlength{\tabcolsep}{3pt}", r"\resizebox{\textwidth}{!}{\begin{tabular}{llrrrrr}", r"\toprule",
         r"Regime & Tie-break & MPC $R{=}0$ & MPC tuned $R$ & CR-MPC & PF-MPC & RB-React / bound\\", r"\midrule"]
    for name, o in out.items():
        for tbn in ("defer", "advance"):
            S = o[tbn]; Sd = o["defer"]
            c = lambda l: f"{S[l]['cost']:.1f} ({S[l]['DSR']:.3f})" if l in S else "--"
            last = f"{Sd['RB-React']['cost']:.1f} / {Sd['Offline (feasible)']['cost']:.1f}" if tbn == "defer" else ""
            L.append(f"{name.capitalize() if tbn == 'defer' else ''} & {tbn} & {c('MPC (R=0)')} & {c('MPC (tuned R)')} & "
                     f"{c('CR-MPC')} & {c('PF-MPC')} & {last}\\\\")
        L.append(r"\midrule")
    L[-1] = r"\bottomrule"
    L += [r"\end{tabular}}", r"\end{table}"]
    (PAP / "tab_tiebreak.tex").write_text("\n".join(L), newline="\n")


ROTATED = ("tab_loyo.tex", "tab_loyopairs.tex", "tab_sens.tex", "tab_regimes.tex")


def finalize_tables():
    """Final layout: wide tables rotated (sidewaystable), others capped at text width; needs
    \\usepackage{adjustbox,rotating} in the manuscript."""
    for f in ("tab_loyo.tex", "tab_loyopairs.tex", "tab_coverage.tex", "tab_event.tex", "tab_regimes.tex",
              "tab_tiebreak.tex", "tab_sens.tex"):
        p = PAP / f
        if not p.exists():
            continue
        s = p.read_text()
        if "adjustbox" in s:
            continue
        s = s.replace("\\resizebox{\\textwidth}{!}{\\begin{tabular}", "\\begin{tabular}").replace("\\end{tabular}}", "\\end{tabular}")
        if f in ROTATED:
            s = s.replace("\\begin{table}[!htbp]", "\\begin{sidewaystable}").replace("\\end{table}", "\\end{sidewaystable}")
            s = s.replace("\\begin{tabular}", "\\begin{adjustbox}{max width=\\textheight}\\begin{tabular}", 1)
        else:
            s = s.replace("\\small", "\\footnotesize", 1)
            s = s.replace("\\begin{tabular}", "\\begin{adjustbox}{max width=\\textwidth}\\begin{tabular}", 1)
        i = s.rfind("\\end{tabular}")
        s = s[:i] + "\\end{tabular}\\end{adjustbox}" + s[i + len("\\end{tabular}"):]
        p.write_text(s, newline="\n")


def main():
    res = {}
    t, ch = main_rev(res)
    write_coverage_table(res)
    tr = {(r.test_year, r.family): r.hp for r in ch.itertuples()}
    for st in ("monthly", "rev2", "fixedcap"):
        if (OUT / f"{st}_results.csv").exists():
            generic(st, res, transfer=tr if st in ("fixedcap", "monthly") else None,
                    extra=("smpc_monthly",) if st == "monthly" else ())
    if (OUT / "event_results.csv").exists():
        generic("event", res); event_summary(res)
    if (OUT / "fixedcap_results.csv").exists():
        f = load("fixedcap")
        res["fixedcap"]["C_w"] = f.groupby("year").C_w.first().to_dict()
        res["rev"]["C_w"] = load("rev").groupby("year").C_w.first().to_dict()
    if (OUT / "sens_results.csv").exists():
        by_variant("sens", sens_key, res, ch); write_sens_table(res)
    if (OUT / "map_results.csv").exists():
        by_variant("map", map_key, res, ch)
    if (OUT / "cr2_results.csv").exists():
        c = load("cr2"); g = c.groupby("hp_s").total_cost_MKRW.mean()
        base = load("rev"); base = base[(base.seed < 4) & (base.ctrl == "CR-MPC")].groupby("hp_s").total_cost_MKRW.mean()
        res["cr2"] = dict(by_hp=g.round(4).to_dict(), cr_base_by_alpha=base.round(4).to_dict())
    if (OUT / "smpcN_results.csv").exists():
        s = load("smpcN"); s["N"] = s.hp_s.replace("nan", "10")
        cr = load("rev"); cr = cr[(cr.ctrl == "CR-MPC") & (cr.hp_s == "0.05")].set_index(["year", "seed"]).total_cost_MKRW
        s["vs_CR005_pct"] = 100 * (s.total_cost_MKRW.values / cr.loc[list(zip(s.year, s.seed))].values - 1)
        res["smpcN"] = s.groupby("N").agg(cost=("total_cost_MKRW", "mean"), vs=("vs_CR005_pct", "mean"),
                                          ms=("solve_ms_mean", "mean"), p99=("solve_ms_p99", "mean"),
                                          run_min=("runtime_s", lambda x: x.mean() / 60)).round(3).to_dict()
    service_select(res)
    tiebreak_summary(res)
    write_regime_table(res)
    (OUT / "v16_summary.json").write_text(json.dumps(res, indent=1, default=str), newline="\n")
    finalize_tables()
    print(json.dumps({k: (v if k != "rev" else {kk: vv for kk, vv in v.items() if kk in
                                                 ("seqJ", "split_J", "split_cost", "bound_check", "clip", "C_w")})
                      for k, v in res.items() if k in ("rev",)}, indent=1, default=str))


if __name__ == "__main__":
    main()
