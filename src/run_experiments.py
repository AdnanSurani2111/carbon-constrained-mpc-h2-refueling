"""
Experiment driver.

Protocol (every stage)
  * Scenarios: resource-year (2020/21, 2021/22, 2022/23) x demand realization; 36
    scenarios (12 realizations per year) for the main stages, 12 (4 per year) for the
    regime map and sensitivities, 6 (2 per year) for the minimum-load stages.
  * Each stage runs the full hyper-parameter grid of every controller on every scenario;
    settings are selected leave-one-resource-year-out in the analysis (analyze_v16.py,
    analyze_v18.py), so no test scenario selects the setting applied to it.
  * Scoring excludes the 28-day demand-model warm-up; carbon is accounted over the run.
Results are cached per run in outputs/runs/*.json, so the driver is restartable.

Usage:  python run_experiments.py [stage ...]      (default: all stages in STAGES)
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
from multiprocessing import Pool
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from experiment import build, WARM_DAYS, ROOT
from controllers import (RBReact, RBTOU, MPC, ScenarioMPC, InventoryCRMPC, perfect_forecast_matrices,
                         net_error_scores, online_conformal_reserve, offline_lp,
                         offline_lp_prefix, offline_milp, offline_split, _offline, replay_plan,
                         month_boundary, HZ)
from system import Params, Plant, EventPlant, metrics

LEADS = [1, 6, 12, 24, 48]
BUILD_KEYS = ("profile", "wcap", "plant", "fc", "days")


def reserve_diagnostics(ctl, R, sc, p, df, scores=None):
    """Physical check of the reserve: (i) coverage of the score used for
    calibration, (ii) coverage of the REALIZED open-loop inventory error of each
    committed plan (replayed through the plant physics), (iii) closed-loop reserve
    breaches and unmet demand conditional on them."""
    T = len(sc.D); out = {}
    ok = [t for t in range(SKIP, T - HZ) if t in ctl.plans]
    E = np.full((T, HZ), np.nan); dep = np.zeros(T, bool)
    for t in ok:
        pl = ctl.plans[t]
        g, Sp = pl[0], pl[1]
        S0, Hp, Gp, m = (pl[2], pl[3], pl[4], pl[5]) if len(pl) > 2 else ctl._replay_in[t]
        Sr, ur = replay_plan(p, sc, t, g, S0, Hp, Gp, m)
        E[t] = Sp - Sr; dep[t] = (ur[:24] > 1e-6).any()
    ok = np.array(ok)
    Rm = np.asarray(R)
    Rm = np.broadcast_to(Rm, (T, HZ)) if Rm.ndim <= 1 else Rm
    for k in LEADS:
        out[f"covinv_L{k}"] = float((E[ok, k - 1] <= Rm[ok, k - 1] + 1e-6).mean())
        if scores is not None:
            out[f"covsc_L{k}"] = float((scores[ok, k - 1] <= Rm[ok, k - 1] + 1e-6).mean())
        out[f"Rmean_L{k}"] = float(Rm[ok, k - 1].mean())
    out["openloop_depl24_pct"] = float(100 * dep[ok].mean())
    # closed loop: end-of-hour inventory below heel + lead-0 reserve
    S = df.S.values; u = df.u.values; tt = np.arange(SKIP, T)
    br = S[tt] < p.S_min + Rm[tt, 0] - 1e-6
    out["breach_pct"] = float(100 * br.mean())
    out["P_unmet_given_breach"] = float((u[tt][br] > 1e-6).mean()) if br.any() else float("nan")
    out["P_unmet_given_nobreach"] = float((u[tt][~br] > 1e-6).mean())
    out["unmet_share_in_breach"] = float(u[tt][br].sum() / max(u[tt].sum(), 1e-9))
    low = (S[tt] <= p.S_min + 1e-6).astype(int)
    runs = np.diff(np.r_[0, low, 0]); dur = np.where(runs == -1)[0] - np.where(runs == 1)[0]
    out["low_episodes"] = int(len(dur)); out["low_episode_mean_h"] = float(dur.mean()) if len(dur) else 0.0
    return out


RUNS = ROOT / "outputs" / "runs"; RUNS.mkdir(parents=True, exist_ok=True)
SKIP = WARM_DAYS * 24
RB_GRID = [("RB-React", dict(S_on=a, S_off=a + b)) for a in (100, 150, 250, 400) for b in (100, 250)] + \
          [("RB-TOU", dict(S_on=a, S_tou=b)) for a in (75, 150) for b in (300, 500, 700)]
# extended rule-based grid (lower thresholds, where the original selection sat at the grid edge)
RB_EXT = [("RB-React", dict(S_on=a, S_off=b)) for a, b in ((55, 80), (55, 105), (55, 155), (75, 100), (75, 125),
                                                          (75, 175), (100, 125), (100, 150))] + \
         [("RB-TOU", dict(S_on=a, S_tou=b)) for a, b in ((55, 150), (55, 200), (55, 250), (55, 300), (75, 150),
                                                        (75, 200), (75, 250))]


def key(cfg: dict, ctrl: str, hp, y, s):
    c = "_".join(f"{k}{v}" for k, v in sorted(cfg.items()))
    h = "" if hp is None else "_" + "_".join(f"{k}{v}" for k, v in sorted(hp.items())) \
        if isinstance(hp, dict) else f"_{hp}"
    return f"{c}__{ctrl}{h}__{y}_{s}"


_SC_CACHE = {}


def job(args):
    cfg, ctrl, hp, y, s = args
    f = RUNS / (key(cfg, ctrl, hp, y, s) + ".json")
    if f.exists():
        return json.loads(f.read_text())
    p = Params(**{k: v for k, v in cfg.items() if k not in BUILD_KEYS})
    bk = (json.dumps(cfg, sort_keys=True), y, s)
    if bk in _SC_CACHE:
        sc = _SC_CACHE[bk]
    else:
        sc = build(y, s, p, profile=cfg.get("profile", "bimodal"), wcap=cfg.get("wcap", "matched"),
                   fc=cfg.get("fc", "loyo"), days=cfg.get("days"))
        _SC_CACHE.clear(); _SC_CACHE[bk] = sc
    t0 = time.time()
    ctl = None; R = None; sco = None
    # reserve diagnostics (plan replay) are needed only for the base-case stage
    diag = ctrl in ("MPC", "CR-MPC", "CR-INV") and cfg == dict(ratio=1.0, CI_cap=4.0)
    if ctrl == "RB-React":
        ctl = RBReact(p, **hp)
    elif ctrl == "RB-TOU":
        ctl = RBTOU(p, **hp)
    elif ctrl == "MPC":
        R = float(hp); ctl = MPC(p, sc.W_fc["mean"], sc.D_fc, R=R, keep_plans=diag)
        sco = net_error_scores(sc.W_fc["mean"], sc.D_fc, sc.W, sc.D, p) if diag else None
    elif ctrl == "MPC-adv":                        # tie-break sensitivity: advance purchases
        ctl = MPC(p, sc.W_fc["mean"], sc.D_fc, R=float(hp), tie=-1.0)
    elif ctrl == "CR-adv":
        sco_ = net_error_scores(sc.W_fc["mean"], sc.D_fc, sc.W, sc.D, p)
        ctl = MPC(p, sc.W_fc["mean"], sc.D_fc, R=online_conformal_reserve(sco_, hp, warm=7 * 24, cap=0.8 * p.S_max), tie=-1.0)
    elif ctrl == "PF-adv":
        ctl = MPC(p, *perfect_forecast_matrices(sc), R=0.0, tie=-1.0)
    elif ctrl == "MPC-blend":                      # forecast-source ablation
        ctl = MPC(p, sc.W_fc["blend"], sc.D_fc, R=hp)
    elif ctrl == "Q-MPC":                          # robust: 10th-percentile wind, no reserve
        ctl = MPC(p, sc.W_fc["q10"], sc.D_fc, R=0.0)
    elif ctrl in ("CR-MPC", "CR-Wperf", "CR-Dperf"):
        Wf, Df = sc.W_fc["mean"], sc.D_fc
        if ctrl != "CR-MPC":
            Wp, Dp = perfect_forecast_matrices(sc)
            if ctrl == "CR-Wperf": Wf = Wp
            else: Df = Dp
        sco = net_error_scores(Wf, Df, sc.W, sc.D, p)
        R = online_conformal_reserve(sco, hp, warm=7 * 24, cap=0.8 * p.S_max)
        ctl = MPC(p, Wf, Df, R=R, keep_plans=diag)
    elif ctrl == "CR-INV":                         # production-aware (inventory-error) score
        sco0 = net_error_scores(sc.W_fc["mean"], sc.D_fc, sc.W, sc.D, p)
        R0 = online_conformal_reserve(sco0, hp, warm=7 * 24, cap=0.8 * p.S_max)
        ctl = InventoryCRMPC(p, sc.W_fc["mean"], sc.D_fc, alpha=hp, R0=R0, cap=0.8 * p.S_max)
    elif ctrl == "CR2":                            # recourse-horizon conformal reserve
        a, tau = hp
        sco = net_error_scores(sc.W_fc["mean"], sc.D_fc, sc.W, sc.D, p)
        R = online_conformal_reserve(sco, a, warm=7 * 24, cap=0.8 * p.S_max, tau=tau)
        ctl = MPC(p, sc.W_fc["mean"], sc.D_fc, R=R)
    elif ctrl == "SMPC":
        # hp: None (10 scenarios), N, or [N, k] (k-th independent scenario-sampling stream)
        n_, so = (10, 0) if hp is None else ((int(hp[0]), int(hp[1])) if isinstance(hp, list) else (int(hp), 0))
        ctl = ScenarioMPC(p, sc.W_fc["mean"], sc.D_fc, sc.W, sc.D,
                          n_scen=n_, window=24 * 56, seed=s + 1000 * so)
    elif ctrl == "MPC-ME":                         # month-aware layer + constant reserve
        me, R_ = hp
        ctl = MPC(p, sc.W_fc["mean"], sc.D_fc, R=float(R_), me_val=float(me))
    elif ctrl == "CR-ME":                          # month-aware layer + conformal reserve
        me, a_ = hp
        sco_ = net_error_scores(sc.W_fc["mean"], sc.D_fc, sc.W, sc.D, p)
        ctl = MPC(p, sc.W_fc["mean"], sc.D_fc, R=online_conformal_reserve(sco_, a_, warm=7 * 24, cap=0.8 * p.S_max),
                  me_val=float(me))
    elif ctrl == "PF-ME":
        ctl = MPC(p, *perfect_forecast_matrices(sc), R=0.0, me_val=float(hp))
    elif ctrl == "MPC-MILP":                       # min load inside the planner (on/off binaries)
        ctl = MPC(p, sc.W_fc["mean"], sc.D_fc, R=float(hp), milp=True, H_int=12)
    elif ctrl == "CR-MILP":
        sco_ = net_error_scores(sc.W_fc["mean"], sc.D_fc, sc.W, sc.D, p)
        ctl = MPC(p, sc.W_fc["mean"], sc.D_fc, R=online_conformal_reserve(sco_, hp, warm=7 * 24, cap=0.8 * p.S_max),
                  milp=True, H_int=12)
    elif ctrl == "MPC-MILP-ME":                    # MILP planner + month-end value; hp = [me, R]
        me, R_ = hp
        ctl = MPC(p, sc.W_fc["mean"], sc.D_fc, R=float(R_), milp=True, H_int=12, me_val=float(me))
    elif ctrl == "CR-MILP-ME":                     # hp = [me, alpha]
        me, a_ = hp
        sco_ = net_error_scores(sc.W_fc["mean"], sc.D_fc, sc.W, sc.D, p)
        ctl = MPC(p, sc.W_fc["mean"], sc.D_fc, R=online_conformal_reserve(sco_, a_, warm=7 * 24, cap=0.8 * p.S_max),
                  milp=True, H_int=12, me_val=float(me))
    elif ctrl == "PF-MILP":
        ctl = MPC(p, *perfect_forecast_matrices(sc), R=0.0, milp=True, H_int=12)
    elif ctrl == "PF-MILP-LONG":                   # perfect forecasts, longer planning horizon hp (h), binaries first 12 h
        ctl = MPC(p, *perfect_forecast_matrices(sc, int(hp)), R=0.0, milp=True, H_int=12, H=int(hp))
    elif ctrl == "PF-MILPH":                       # perfect forecasts, binaries over the first hp hours
        ctl = MPC(p, *perfect_forecast_matrices(sc), R=0.0, milp=True, H_int=int(hp))
    elif ctrl == "MPC-MILPH":                      # binary-horizon sensitivity: hp = [R, H_int]
        R_, H_ = hp
        ctl = MPC(p, sc.W_fc["mean"], sc.D_fc, R=float(R_), milp=True, H_int=int(H_))
    elif ctrl == "CR-MILPH":                       # hp = [alpha, H_int]
        a_, H_ = hp
        sco_ = net_error_scores(sc.W_fc["mean"], sc.D_fc, sc.W, sc.D, p)
        ctl = MPC(p, sc.W_fc["mean"], sc.D_fc, R=online_conformal_reserve(sco_, a_, warm=7 * 24, cap=0.8 * p.S_max),
                  milp=True, H_int=int(H_))
    elif ctrl == "MPC-MILP48":                     # check: integer on/off over the whole horizon
        ctl = MPC(p, sc.W_fc["mean"], sc.D_fc, R=float(hp), milp=True)
    elif ctrl == "PF-MPC":
        Wf, Df = perfect_forecast_matrices(sc)
        ctl = MPC(p, Wf, Df, R=0.0)
    ev_m = {}
    if ctl is not None:
        if cfg.get("plant") == "event":
            plant = EventPlant(p, sc, sc.meta["events"])
        else:
            plant = Plant(p, sc)
        if diag:
            ctl._replay_in = {}
        for t in range(len(sc.D)):
            if diag and ctrl != "CR-INV":
                Hp, Gp = plant.budget_state(t)
                m_ = month_boundary(sc, t, HZ) if p.cap_period == "monthly" else HZ
                ctl._replay_in[t] = (plant.S, Hp, Gp, m_)
            plant.step(t, ctl(t, plant, sc))
        df = plant.results()
        if cfg.get("plant") == "event":
            ev_m = plant.event_metrics(SKIP)
    elif ctrl == "Offline-LP":
        o = offline_lp(p, sc)
        df = pd.DataFrame(dict(D=sc.D, W=sc.W, **o))
    elif ctrl == "Offline-prefix":
        o = offline_lp_prefix(p, sc)
        df = pd.DataFrame(dict(D=sc.D, W=sc.W, **o))
    elif ctrl in ("Offline-maxserv", "Offline-LP-maxserv", "Offline-split-maxserv"):
        # maximum achievable service (lexicographic).  hp = "S0": final inventory >= initial;
        # hp = "ST": final inventory >= that of the cost-optimal bound of the same problem
        prefix = ctrl != "Offline-LP-maxserv"
        if ctrl == "Offline-split-maxserv":
            ref = offline_split(p, sc)
            Smin_T = p.S0 if hp == "S0" else float(ref["S"][-1])
            o = offline_split(p, sc, obj="maxserv", S_final_min=Smin_T, skip=SKIP)
        else:
            ref = _offline(p, sc, prefix=prefix)
            Smin_T = p.S0 if hp == "S0" else float(ref["S"][-1])
            o = _offline(p, sc, prefix=prefix, obj="maxserv", S_final_min=Smin_T, skip=SKIP)
        df = pd.DataFrame(dict(D=sc.D, W=sc.W, **o))
    elif ctrl == "Offline-split":                                 # split plant/station inventory
        o = offline_split(p, sc)
        df = pd.DataFrame(dict(D=sc.D, W=sc.W, **o))
    elif ctrl == "Offline-MILP":
        o = offline_milp(p, sc, time_limit=900.0)
        extra_m = dict(J_dual_MKRW=o.pop("_J_dual"), mip_gap=o.pop("_mip_gap"))
        df = pd.DataFrame(dict(D=sc.D, W=sc.W, **o))
    else:
        raise ValueError(ctrl)
    if "month" not in df:
        df["month"] = sc.ts.month.values
    m = metrics(df, p, SKIP)
    m = {k: float(v) for k, v in m.items()}
    m.update(ev_m)
    if ctrl == "Offline-MILP":
        m.update(extra_m)
    m.update(cfg=cfg, ctrl=ctrl, hp=hp, year=y, seed=s, runtime_s=time.time() - t0,
             C_w=float(sc.meta["C_w"]))
    if ctl is not None and getattr(ctl, "solve_times", None):
        st = np.array(ctl.solve_times) * 1e3
        m.update(solve_ms_mean=float(st.mean()), solve_ms_p99=float(np.percentile(st, 99)),
                 solve_ms_max=float(st.max()), n_fail=int(ctl.n_fail), n_solves=int(len(st)),
                 sig_used=int(getattr(ctl, "sig_used", 0)), sig_max=float(getattr(ctl, "sig_max", 0.0)),
                 sig_timelimit=int(getattr(ctl, "sig_tl", 0)), n_timelimit=int(getattr(ctl, "n_tl", 0)))
    if diag:
        if ctrl == "CR-INV":
            Rlog = np.array(ctl.Rlog)
            m.update(reserve_diagnostics(_InvView(ctl, sc, p), Rlog, sc, p, df, scores=None))
        else:
            m.update(reserve_diagnostics(ctl, R, sc, p, df, scores=sco))
    f.write_text(json.dumps(m), newline="\n")
    if ctrl in ("RB-React", "CR-MPC", "MPC", "PF-MPC", "SMPC", "Offline-LP", "Offline-prefix",
                "MPC-MILP", "CR-MILP", "Offline-MILP") and s == 0 \
            and y == 2021 and cfg.get("plant") != "event":
        df.to_csv(RUNS / (key(cfg, ctrl, hp, y, s) + ".csv.gz"), index=False)
    return m


class _InvView:
    """CR-INV keeps only recent plans; re-run diagnostics need all plans, so the
    controller stores a full copy in `allplans`."""
    def __init__(self, ctl, sc, p):
        self.plans = ctl.allplans


def n_workers():
    """Worker processes; set H2_NJOBS to override (default: all cores but one)."""
    import os
    v = os.environ.get("H2_NJOBS")
    return max(1, int(v)) if v else max(1, (os.cpu_count() or 2) - 1)


def pmap(jobs, nproc=None):
    nproc = nproc or n_workers()
    with Pool(nproc) as pool:
        return pool.map(job, jobs, chunksize=4)


# ----------------------------------------------------------------------------
# Grids and stages: every stage runs the full hyper-parameter grid on every scenario;
# hyper-parameters are selected leave-one-resource-year-out in the analysis.
# ----------------------------------------------------------------------------
R_GRID16 = [0, 25, 50, 75, 100, 150, 200, 300]
A_GRID16 = [0.5, 0.3, 0.2, 0.1, 0.05, 0.02, 0.01]
# conformal grid for the minimum-load stages
MILP_A = (0.5, 0.3, 0.2, 0.1, 0.05, 0.01)
R_SMALL = [0, 25, 50, 100, 200]
A_SMALL = [0.3, 0.1, 0.05]
INV_GRID = [0.3, 0.1, 0.05]
S36 = [(y, sd) for y in (2020, 2021, 2022) for sd in range(12)]
S12 = [(y, sd) for y in (2020, 2021, 2022) for sd in range(4)]
BASE = dict(ratio=1.0, CI_cap=4.0)


def grid_jobs(cfg, scen, core=True, inv=False, perf=False, smpc=False, q=False, cr2=False, small=False):
    J = []
    Rg, Ag = (R_SMALL, A_SMALL) if small else (R_GRID16, A_GRID16)
    for y, sd in scen:
        if core:
            J += [(cfg, c, hp, y, sd) for c, hp in RB_GRID]
            J += [(cfg, "MPC", r, y, sd) for r in Rg]
            J += [(cfg, "CR-MPC", a, y, sd) for a in Ag]
            J += [(cfg, c, None, y, sd) for c in ("PF-MPC", "Offline-LP", "Offline-prefix")]
        if inv:
            J += [(cfg, "CR-INV", a, y, sd) for a in INV_GRID]
        if perf:
            J += [(cfg, c, a, y, sd) for c in ("CR-Wperf", "CR-Dperf") for a in (0.3, 0.1, 0.05)]
        if q:
            J += [(cfg, "Q-MPC", None, y, sd)]
        if smpc:
            J += [(cfg, "SMPC", None, y, sd)]
        if cr2:
            J += [(cfg, "CR2", [a, t], y, sd) for a in (0.3, 0.1, 0.05) for t in (3, 6, 12, 24)]
    return J


SENS16 = [dict(profile="uniform"), dict(profile="depot"), dict(S_max=500.0), dict(S_max=2000.0),
          dict(tariff_mult=1.3), dict(c_unmet=10000.0), dict(c_unmet=40000.0),
          dict(h_min_frac=0.05), dict(h_min_frac=0.1), dict(h_min_frac=0.2, h_min_mode="topup"),
          dict(S_min=150.0), dict(fill_cv=0.2), dict(fill_cv=0.5)]


def stage_jobs(stage):
    if stage == "rev":
        return grid_jobs(BASE, S36, inv=True, perf=True, q=True, smpc=True)
    if stage == "monthly":
        return grid_jobs(dict(BASE, cap_period="monthly"), S36)
    if stage == "rev2":
        return grid_jobs(dict(ratio=1.0, CI_cap=2.0), S36)
    if stage == "event":
        return grid_jobs(dict(BASE, plant="event"), S36, inv=False)
    if stage == "event_monthly":                   # event-level plant under monthly accounting
        return grid_jobs(dict(BASE, plant="event", cap_period="monthly"), S36, inv=False)
    if stage == "fixedcap":
        return grid_jobs(dict(BASE, wcap="fixed"), S36)
    if stage == "ef_sens":                         # emission-factor basis: 2021-approved national CO2e factor
        return [j for per in ("cumulative", "monthly")
                for j in grid_jobs(dict(BASE, EF=0.4781, **({"cap_period": "monthly"} if per == "monthly" else {})), S12, small=True)]
    if stage == "ef_sens_lci":                     # life-cycle grid factor (2021, Seol et al. 2026)
        return [j for per in ("cumulative", "monthly")
                for j in grid_jobs(dict(BASE, EF=0.5304, **({"cap_period": "monthly"} if per == "monthly" else {})), S12, small=True)]
    if stage == "sens":
        return [j for v in SENS16 for j in grid_jobs(dict(BASE, **v), S12, small=True)]
    if stage == "map":
        return [j for r_ in (0.9, 1.0, 1.2) for c_ in (1.0, 2.0, 4.0) if (r_, c_) != (1.0, 4.0)
                for j in grid_jobs(dict(ratio=r_, CI_cap=c_), S12, small=True)]
    if stage == "cr2":
        return grid_jobs(BASE, S12, core=False, cr2=True)
    if stage == "tiebreak":
        return [(BASE, c, h, y, sd) for y, sd in S36 for c, hs in
                (("MPC-adv", R_GRID16), ("CR-adv", A_GRID16), ("PF-adv", [None])) for h in hs]
    if stage == "tiebreak_monthly":
        cm = dict(BASE, cap_period="monthly")
        return [(cm, c, h, y, sd) for y, sd in S36 for c, hs in
                (("MPC-adv", R_GRID16), ("CR-adv", A_GRID16), ("PF-adv", [None])) for h in hs]
    if stage == "tiebreak_event":
        ce = dict(BASE, plant="event")
        return [(ce, c, h, y, sd) for y, sd in S36 for c, hs in
                (("MPC-adv", R_GRID16), ("CR-adv", A_GRID16), ("PF-adv", [None])) for h in hs]
    if stage == "smpcN":
        return [(BASE, "SMPC", n, y, sd) for n in (25, 50) for y, sd in [(2021, 0), (2021, 1), (2022, 0)]] + \
               [(BASE, "SMPC", None, y, sd) for y, sd in [(2021, 0), (2021, 1), (2022, 0)]]
    if stage == "windguard":
        return grid_jobs(dict(BASE, guard_mode="wind"), S12)
    if stage == "windguard_bounds":                # cumulative: wind-aware bound on all 36 scenarios
        return [(dict(BASE, guard_mode="wind"), "Offline-prefix", None, y, sd) for y, sd in S36]
    if stage == "windguard_monthly":
        return grid_jobs(dict(BASE, guard_mode="wind", cap_period="monthly"), S36)
    if stage == "chrono":          # held-out 2022/23 (12 realizations); selection years 4 each
        return grid_jobs(dict(BASE, fc="chrono"), S_CHRONO, small=True)
    if stage == "chrono_monthly":
        return grid_jobs(dict(BASE, fc="chrono", cap_period="monthly"), S_CHRONO, small=True)
    if stage == "sens_sec":                       # specific electricity consumption range
        return [j for v in (dict(SEC=50.0), dict(SEC=65.0)) for j in grid_jobs(dict(BASE, **v), S12, small=True)]
    if stage == "monthly_aware":                   # month-aware benchmark (monthly accounting)
        cm = dict(BASE, cap_period="monthly")
        return [(cm, c, [me, h], y, sd) for y, sd in S36 for me in ME_GRID
                for c, hs in (("MPC-ME", [0, 25, 50, 100, 200]), ("CR-ME", [0.1, 0.05, 0.02, 0.01])) for h in hs] + \
               [(cm, "PF-ME", me, y, sd) for y, sd in S36 for me in ME_GRID]
    if stage == "fixedcap_aware":                  # month-aware layer with the fixed (training-year) contract
        cm = dict(BASE, wcap="fixed", cap_period="monthly")
        return [(cm, c, [me, h], y, sd) for y, sd in S36 for me in ME_GRID
                for c, hs in (("MPC-ME", [0, 25, 50, 100, 200]), ("CR-ME", [0.1, 0.05, 0.02, 0.01])) for h in hs] + \
               [(cm, "PF-ME", me, y, sd) for y, sd in S36 for me in ME_GRID]
    if stage == "fixedcap_tiebreak":               # advance tie-break with the fixed contract (monthly)
        cm = dict(BASE, wcap="fixed", cap_period="monthly")
        return [(cm, c, h, y, sd) for y, sd in S36 for c, hs in
                (("MPC-adv", R_GRID16), ("CR-adv", A_GRID16), ("PF-adv", [None])) for h in hs]
    if stage == "penalty_monthly":                 # unmet-demand penalty under monthly accounting
        J = []
        for cu in (10000.0, 40000.0):
            cm = dict(BASE, cap_period="monthly", c_unmet=cu)
            J += grid_jobs(cm, S12, small=True)
            J += [(cm, c, [me, h], y, sd) for y, sd in S12 for me in (1000, 2000, 4000)
                  for c, hs in (("MPC-ME", [0, 25, 50, 100, 200]), ("CR-ME", [0.1, 0.05, 0.02, 0.01])) for h in hs]
        return J
    if stage == "rb_ext":                          # rule-based controllers on the full extended grid
        return [(cfg, c, hp, y, sd) for cfg in (BASE, dict(BASE, cap_period="monthly")) for y, sd in S36
                for c, hp in RB_GRID + RB_EXT]
    if stage in ("eul", "eul_monthly"):            # tariff sensitivity: KEPCO industrial (Eul) rates
        ce = dict(BASE, tariff="eul", **({"cap_period": "monthly"} if stage == "eul_monthly" else {}))
        return grid_jobs(ce, S36) + [(ce, c, hp, y, sd) for y, sd in S36 for c, hp in RB_EXT]
    if stage in ("eul_tiebreak", "eul_tiebreak_monthly"):
        ce = dict(BASE, tariff="eul", **({"cap_period": "monthly"} if stage == "eul_tiebreak_monthly" else {}))
        return [(ce, c, h, y, sd) for y, sd in S36 for c, hs in
                (("MPC-adv", R_GRID16), ("CR-adv", A_GRID16), ("PF-adv", [None])) for h in hs]
    if stage == "eul_aware":
        cm = dict(BASE, tariff="eul", cap_period="monthly")
        return [(cm, c, [me, h], y, sd) for y, sd in S36 for me in ME_GRID
                for c, hs in (("MPC-ME", [0, 25, 50, 100, 200]), ("CR-ME", [0.1, 0.05, 0.02, 0.01])) for h in hs] + \
               [(cm, "PF-ME", me, y, sd) for y, sd in S36 for me in ME_GRID]
    if stage == "milp_hint":                       # binary horizon of the MILP planner (three modules, cumulative)
        c3 = dict(BASE, n_mod=3, stack_min=0.2)
        sc6 = [(2020, 0), (2020, 1), (2021, 0), (2021, 1), (2022, 0), (2022, 1)]
        return [(c3, c, [x, H], y, sd) for y, sd in sc6 for H in (24, 48)
                for c, x in (("MPC-MILPH", 0), ("CR-MILPH", 0.05))]
    if stage == "milp_pf_bin":                     # perfect-forecast MILP planner: 12-h vs full 48-h binaries
        J = []
        for cfg, sc_ in ((dict(BASE, n_mod=3, stack_min=0.2), S12), (dict(BASE, n_mod=1, stack_min=0.1), S6)):
            J += [(cfg, "PF-MILP", None, y, sd) for y, sd in sc_]
            J += [(cfg, "PF-MILPH", 48, y, sd) for y, sd in sc_]
        return J
    if stage == "milp_pf_long":                    # perfect-forecast MILP planner with a 120-h horizon
        return [(cfg, "PF-MILP-LONG", 120, y, sd)
                for cfg, sc_ in ((dict(BASE, n_mod=3, stack_min=0.2), S12), (dict(BASE, n_mod=1, stack_min=0.1), S6))
                for y, sd in sc_]
    if stage == "minload_topup":                   # execution-interface sensitivity: wind-shortfall top-up for all
        J = []
        cc = dict(BASE, n_mod=3, stack_min=0.2, topup_wind=True)
        cm = dict(cc, cap_period="monthly")
        rb_m = {2020: {"S_on": 400, "S_off": 500}, 2021: {"S_on": 250, "S_off": 350}, 2022: {"S_on": 100, "S_off": 350}}
        a_m = {2020: 0.3, 2021: 0.5, 2022: 0.5}
        for y, sd in S12:
            J += [(cc, "RB-React", {"S_on": 100, "S_off": 200}, y, sd), (cc, "MPC-MILP", 0, y, sd),
                  (cc, "CR-MILP", 0.5, y, sd), (cc, "PF-MILP", None, y, sd),
                  (cm, "RB-React", rb_m[y], y, sd), (cm, "MPC-MILP-ME", [2000, 0], y, sd),
                  (cm, "CR-MILP-ME", [2000, a_m[y]], y, sd), (cm, "PF-MILP", None, y, sd)]
        return J
    if stage == "milp_single_sel":                 # single stack: re-select R and alpha on the three-module grids
        return [(MILP_CFGS[0], "MPC-MILP", R_, y, sd) for y, sd in S6 for R_ in (0, 50, 200)] + \
               [(MILP_CFGS[0], "CR-MILP", a, y, sd) for y, sd in S6 for a in MILP_A]
    if stage == "milp_cr_alpha_hi":                # check beyond the grid edge: alpha 0.7, 0.9 (three modules, cumulative)
        c3 = dict(BASE, n_mod=3, stack_min=0.2)
        return [(c3, "CR-MILP", a, y, sd) for y, sd in S12 for a in (0.7, 0.9)]
    if stage == "milp_cr_alpha":                   # wider conformal grid with the MILP planner (three modules)
        c3 = dict(BASE, n_mod=3, stack_min=0.2)
        return [(c3, "MPC-MILP", 0, y, sd) for y, sd in S12] + \
               [(c3, "CR-MILP", a, y, sd) for y, sd in S12 for a in (0.3, 0.2, 0.1, 0.05, 0.01)]
    if stage == "smpc_monthly":
        return [(dict(BASE, cap_period="monthly"), "SMPC", None, y, sd) for y, sd in S36]
    if stage in ("milp_monthly", "milp_cum3"):     # three modules, 12 scenarios, settings re-selected;
        # identical scenarios, grids and selection rule under both accounting periods
        cfg = dict(BASE, n_mod=3, stack_min=0.2, **({"cap_period": "monthly"} if stage == "milp_monthly" else {}))
        J = []
        for y, sd in S12:
            J += [(cfg, c, hp, y, sd) for c, hp in RB_GRID]
            J += [(cfg, c, r, y, sd) for c in ("MPC", "MPC-MILP") for r in (0, 50, 200)]
            J += [(cfg, c, a, y, sd) for c in ("CR-MPC", "CR-MILP") for a in MILP_A]
            J += [(cfg, c, None, y, sd) for c in ("PF-MPC", "PF-MILP", "Offline-prefix", "Offline-MILP")]
        return J
    if stage == "complete_months":                 # evaluation ending 30 June (complete months only)
        J = []
        for per in ("cumulative", "monthly"):
            J += grid_jobs(dict(BASE, cap_period=per, days=242), S12, small=True)
        return J
    if stage == "bounds_ext":                      # maximum achievable service; split inventory
        J = []
        for per in ("cumulative", "monthly"):
            c0 = dict(BASE, cap_period=per)
            J += [(c0, c, h, y, sd) for y, sd in S36 for c in ("Offline-maxserv", "Offline-LP-maxserv")
                  for h in ("ST", "S0")]
            J += [(dict(c0, split_cap=cap), c, h, y, sd) for y, sd in S36 for cap in SPLIT_CAPS
                  for c, h in (("Offline-split", None), ("Offline-split-maxserv", "ST"))]
        return J
    if stage == "bounds_ci":                      # max-service bounds with non-electricity headroom
        return [(dict(ratio=1.0, CI_cap=ci, cap_period="monthly"), c, "ST", y, sd)
                for ci in (3.0, 2.0) for y, sd in S12 for c in ("Offline-maxserv", "Offline-LP-maxserv")]
    if stage == "bounds_fixed":                   # maximum-service bounds with the fixed contract (monthly)
        cf = dict(BASE, wcap="fixed", cap_period="monthly")
        return [(cf, c, "ST", y, sd) for y, sd in S36 for c in ("Offline-maxserv", "Offline-LP-maxserv")]
    if stage == "split_fixed":                    # split inventory with tank size held fixed (462.5 kg)
        J = []
        for per in ("cumulative", "monthly"):
            for cap in (8.0, 25.0):
                cfg = dict(BASE, cap_period=per, split_cap=cap, split_tank=462.5)
                J += [(cfg, "Offline-split", None, y, sd) for y, sd in S36]
        return J
    if stage == "smpc_n100":                      # SMPC N=100 on the 12-scenario subset
        return [(BASE, "SMPC", 100, y, sd) for y, sd in S12]
    if stage == "milp_monthly_me":                # month-end value with the MILP planner (three modules, monthly)
        cfg = dict(BASE, n_mod=3, stack_min=0.2, cap_period="monthly")
        J = []
        for y, sd in S12:
            J += [(cfg, "MPC-MILP-ME", [me, r], y, sd) for me in (1000, 2000, 4000) for r in (0, 50, 200)]
            J += [(cfg, "CR-MILP-ME", [me, a], y, sd) for me in (1000, 2000, 4000) for a in MILP_A]
        return J
    if stage == "ci_other":                        # non-electricity emissions headroom (monthly)
        return [j for ci in (3.0, 2.0) for j in grid_jobs(dict(ratio=1.0, CI_cap=ci, cap_period="monthly"), S12,
                                                          small=True)]
    if stage == "fixedcap_monthly":
        return grid_jobs(dict(BASE, wcap="fixed", cap_period="monthly"), S36)
    if stage == "smpc_conv":                       # scenario-MPC convergence
        return [(BASE, "SMPC", 50, y, sd) for y, sd in S12] + \
               [(BASE, "SMPC", 100, y, sd) for y, sd in [(2021, 0), (2021, 1), (2022, 0)]]
    if stage == "smpc36":
        return [(BASE, "SMPC", hp, y, sd) for y, sd in S36 for hp in (25, [10, 1], [10, 2])]
    if stage == "smpc36_core":         # the comparison runs at the same small grid for the chrono fold
        return []
    if stage == "milp":
        J = []
        for cfg in MILP_CFGS:
            for y, sd in S6:
                a = 0.05 if y == 2022 else 0.02       # base-case leave-one-year-out selections
                J += [(cfg, "RB-React", dict(S_on=100, S_off=200), y, sd), (cfg, "MPC", 50, y, sd),
                      (cfg, "CR-MPC", a, y, sd), (cfg, "PF-MPC", None, y, sd), (cfg, "Offline-prefix", None, y, sd),
                      (cfg, "Offline-MILP", None, y, sd), (cfg, "MPC-MILP", 50, y, sd), (cfg, "CR-MILP", a, y, sd),
                      (cfg, "PF-MILP", None, y, sd)]
            J += [(cfg, "MPC-MILP48", 50, 2021, 0)]
        return J
    raise ValueError(stage)


S6 = [(y, sd) for y in (2020, 2021, 2022) for sd in range(2)]
SPLIT_CAPS = [25.0, 12.5, 8.0]                                 # kg/h plant-to-station transfer capacity
ME_GRID = [500, 1000, 2000, 4000, 8000]                     # month-end inventory value, KRW/kg (0 = plain MPC)
S_CHRONO = [(2022, sd) for sd in range(12)] + [(y, sd) for y in (2020, 2021) for sd in range(4)]
MILP_CFGS = [dict(BASE, n_mod=1, stack_min=0.1), dict(BASE, n_mod=3, stack_min=0.2)]
STAGES = ["rev", "monthly", "rev2", "event", "fixedcap", "tiebreak", "tiebreak_monthly", "tiebreak_event",
          "sens", "map", "cr2", "smpcN",
          "windguard", "windguard_monthly", "windguard_bounds", "chrono", "chrono_monthly", "milp", "smpc36",
          "sens_sec", "monthly_aware", "smpc_monthly", "milp_monthly", "complete_months",
          "bounds_ext", "ci_other", "bounds_ci", "fixedcap_monthly", "fixedcap_aware", "smpc_conv", "milp_cum3",
          "fixedcap_tiebreak", "penalty_monthly", "milp_hint", "bounds_fixed", "split_fixed", "smpc_n100", "milp_monthly_me", "milp_pf_bin", "milp_cr_alpha", "milp_pf_long", "milp_cr_alpha_hi", "milp_single_sel", "minload_topup", "ef_sens", "ef_sens_lci", "event_monthly",
          "rb_ext", "eul", "eul_monthly", "eul_tiebreak", "eul_tiebreak_monthly", "eul_aware"]


if __name__ == "__main__":
    stages = sys.argv[1:] or STAGES
    out = ROOT / "outputs"; out.mkdir(exist_ok=True)
    for st in stages:
        jobs = stage_jobs(st)
        # longest jobs first for load balance
        w = {"SMPC": 10, "CR-INV": 5, "MPC-MILP48": 12, "MPC-MILPH": 12, "CR-MILPH": 12, "PF-MILPH": 12, "PF-MILP-LONG": 14, "MPC-MILP-ME": 12, "CR-MILP-ME": 12, "MPC-MILP": 8, "CR-MILP": 8, "PF-MILP": 8, "Offline-MILP": 6, "Offline-LP": 1, "Offline-prefix": 1, "RB-React": 0, "RB-TOU": 0}
        if st in ("sens", "map"):       # group by scenario so workers reuse the built scenario
            jobs.sort(key=lambda j: (json.dumps(j[0], sort_keys=True), j[3], j[4]))
        else:
            jobs.sort(key=lambda j: -w.get(j[1], 2))
        t0 = time.time()
        print(f"[{st}] {len(jobs)} jobs", flush=True)
        r = pd.DataFrame(pmap(jobs))
        r.to_csv(out / f"{st}_results.csv", index=False)
        print(f"[{st}] done in {(time.time() - t0) / 60:.1f} min", flush=True)
