"""
Driver for the round-2 period-aware planner (RMR2, src/mr_mpc2.py).

Same protocol as run_mr.py (identical scenarios, plant, metrics and scoring window); results are
cached per run in outputs/runs_mr2/*.json, so the driver is restartable.  Each JSON additionally
stores the scoring-window dispatch cost per calendar month (month-level analysis).

Controllers
  RMR2     hp = dict(nd, R, b, g, rho, pool, hz, da, tou, guard, dp, cres)
             nd    tail length in days (horizon "fixed") or minimum length (horizon "period")
             R     constant reserve [kg]
             b, g  CVaR weight beta and level gamma
             rho   tail discount per day of lead (1 = none)
             pool  wind tail: "A" round-1 analogs (2 other windows x 5 shifts), "F" all
                   out-of-window years (adds the spliced free year; only its shift 0 exists,
                   so K = 11), "Y" the two other windows and the calendar-mapped free year,
                   each with all five shifts (K = 15, each source year weight 1/3),
                   "C" climatology
             hz    "fixed" or "period" (tail ends da days into the next accounting period)
             tou   tail days at tariff-period resolution; guard: tail carbon rows in guard form
             dp    tail demand with the hour-of-day profile; cres reserve penalty
             ml    minimum-load-aware tail (dead-band wind usable only with grid top-up; value = pieces)
             cw    tail days after which blocks are weekly (0 = daily throughout)
             tie   hourly-block tie-break: +1 defers purchases (base), -1 advances them (as MPC-adv)
             na    tail days with non-anticipative (scenario-shared) grid purchases; -1 = rest of the current month
  PF-MR2   perfect hourly forecasts and perfect tail, hp = dict(nd, hz, da)
  MPC, MPC-adv, CR-MPC, CR-adv, CR-ME, MPC-MILP, CR-MILP   baselines re-run with the reserve-penalty
           grid (parity with RMR2): hp = [R or alpha, c_res] ([me, alpha, c_res] for CR-ME)
  MPC-MILP-L, MPC-MILP-ME-L  hourly MILP-MPC with a long horizon H (48-h forecasts, then climatology):
           hp = [H, R] / [H, me, R]  (attribution control for the minimum-load result)
  MPC-ME   month-aware MPC re-run here (month-level costs; reserve-penalty grid for parity),
           hp = [me, R] or [me, R, c_res]

Usage:  python run_mr2.py STAGE [STAGE ...]
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
from multiprocessing import Pool
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from experiment import build, WARM_DAYS, ROOT
from controllers import MPC, perfect_forecast_matrices, net_error_scores, online_conformal_reserve
from system import Params, Plant, metrics
from mr_mpc import analog_wind
from mr_mpc2 import MRMPC2, analog_wind2, analog_wind3

RUNS = ROOT / "outputs" / "runs_mr2"; RUNS.mkdir(parents=True, exist_ok=True)
(RUNS / "traj").mkdir(exist_ok=True)
SKIP = WARM_DAYS * 24
BUILD_KEYS = ("profile", "wcap", "plant", "fc", "days")
DEF = dict(nd=14, R=0, b=0.5, g=0.2, rho=1.0, pool="A", hz="fixed", da=3, tou=0, guard=0, dp=0, cres=1500, ml=0, cw=0, tie=1.0, na=0)


def norm(hp):
    """RMR2 settings without the entries equal to DEF (DEF values are never changed, so keys of
    earlier runs stay valid when options are added)."""
    return {k: v for k, v in sorted(hp.items()) if DEF.get(k, None) != v}


def hpstr(hp):
    if isinstance(hp, dict):
        h = norm(hp)
        return "-".join(f"{k}{h[k]}" for k in h) or "default"
    return str(hp).replace(" ", "")


def key(cfg, ctrl, hp, y, s):
    c = "_".join(f"{k}{v}" for k, v in sorted(cfg.items()))
    return f"{c}__{ctrl}_{hpstr(hp)}__{y}_{s}"


_SC = {}


def scenario(cfg, y, s):
    bk = (json.dumps(cfg, sort_keys=True), y, s)
    if bk not in _SC:
        _SC.clear()
        p = Params(**{k: v for k, v in cfg.items() if k not in BUILD_KEYS})
        sc = build(y, s, p, wcap=cfg.get("wcap", "matched"))
        _SC[bk] = dict(p=p, sc=sc)
    return _SC[bk]


def pool_of(S, y, name):
    if name not in S:
        sc = S["sc"]
        if name == "A":
            S[name] = analog_wind(sc, y)
        elif name == "F":
            S[name] = analog_wind2(sc, y, free_year=True)[0]
        elif name == "Y":
            S[name] = analog_wind3(sc, y)[0]
        elif name == "C":
            S[name] = sc.W_fc["climatology"][:, 0]
        else:
            raise ValueError(name)
    return S[name]


def job(args):
    cfg, ctrl, hp, y, s = args
    f = RUNS / (key(cfg, ctrl, hp, y, s) + ".json")
    if f.exists():
        return json.loads(f.read_text())
    S = scenario(cfg, y, s)
    p, sc = S["p"], S["sc"]
    t0 = time.time()
    milp = p.h_dead > 0
    K = 1
    if ctrl == "RMR2":
        h = dict(DEF, **hp)
        Wt = pool_of(S, y, h["pool"])
        K = 1 if np.ndim(Wt) == 1 else len(Wt)
        ctl = MRMPC2(p, sc.W_fc["mean"], sc.D_fc, Wt, R=float(h["R"]), n_days=int(h["nd"]), milp=milp, tie=float(h["tie"]),
                     beta=float(h["b"]), gamma=float(h["g"]), rho=float(h["rho"]), c_res=float(h["cres"]),
                     horizon=h["hz"], n_min=int(h["nd"]) if h["hz"] == "period" else 7, d_after=float(h["da"]),
                     tou_days=int(h["tou"]), tail_guard=bool(h["guard"]), demand_profile=bool(h["dp"]),
                     minload_tail=int(h["ml"]), coarse_after=int(h["cw"]), na_days=float(h["na"]))
    elif ctrl == "PF-MR2":
        h = dict(dict(nd=28, hz="fixed", da=3), **hp)
        Wp, Dp = perfect_forecast_matrices(sc)
        ctl = MRMPC2(p, Wp, Dp, sc.W, R=0.0, n_days=int(h["nd"]), D_true=sc.D, milp=milp,
                     horizon=h["hz"], n_min=7, d_after=float(h["da"]))
    elif ctrl == "MPC-ME":                     # hp = [me, R] or [me, R, c_res]
        me, R = hp[:2]
        cres = float(hp[2]) if len(hp) > 2 else 1500.0
        ctl = MPC(p, sc.W_fc["mean"], sc.D_fc, R=float(R), me_val=float(me), milp=milp, H_int=12, c_res=cres)
    elif ctrl in ("MPC", "MPC-adv", "MPC-MILP"):   # parity runs with the reserve penalty: hp = [R, c_res]
        R, cres = hp
        ctl = MPC(p, sc.W_fc["mean"], sc.D_fc, R=float(R), c_res=float(cres), tie=-1.0 if ctrl == "MPC-adv" else 1.0,
                  milp=milp, H_int=12)
    elif ctrl in ("MPC-MILP-L", "MPC-MILP-ME-L"):   # long deterministic hourly MILP-MPC (attribution control):
        # hp = [H, R] or [H, me, R]; hours 1-48 use the 48-h forecasts, hours 49-H the hour-of-day wind
        # climatology and the second-day demand profile (both daily periodic); binaries over the first 12 h
        Hl = int(hp[0]); me = float(hp[1]) if ctrl == "MPC-MILP-ME-L" else 0.0; R = float(hp[-1])
        ext = 24 + (np.arange(Hl - 48) % 24)
        Wl = np.hstack([sc.W_fc["mean"], sc.W_fc["climatology"][:, ext]])
        Dl = np.hstack([sc.D_fc, sc.D_fc[:, ext]])
        ctl = MPC(p, Wl, Dl, R=R, me_val=me, milp=milp, H_int=12, H=Hl)
    elif ctrl in ("CR-MPC", "CR-adv", "CR-ME", "CR-MILP"):   # hp = [alpha, c_res] or for CR-ME [me, alpha, c_res]
        me = float(hp[0]) if ctrl == "CR-ME" else 0.0
        a, cres = hp[-2:]
        sco = net_error_scores(sc.W_fc["mean"], sc.D_fc, sc.W, sc.D, p)
        Rr = online_conformal_reserve(sco, a, warm=7 * 24, cap=0.8 * p.S_max)
        ctl = MPC(p, sc.W_fc["mean"], sc.D_fc, R=Rr, c_res=float(cres), tie=-1.0 if ctrl == "CR-adv" else 1.0,
                  me_val=me, milp=milp, H_int=12)
    else:
        raise ValueError(ctrl)
    plant = Plant(p, sc)
    for t in range(len(sc.D)):
        plant.step(t, ctl(t, plant, sc))
    df = plant.results()
    m = {k: float(v) for k, v in metrics(df, p, SKIP).items()}
    x = df.iloc[SKIP:]
    mc = (x.grid_cost + p.c_unmet * x.u).groupby(x.month, sort=False).sum() / 1e6
    st = np.array(ctl.solve_times) * 1e3
    m.update(cfg=cfg, ctrl=ctrl, hp=hp, year=y, seed=s, runtime_s=time.time() - t0, C_w=float(sc.meta["C_w"]),
             K_tail=int(K), month_cost={str(int(k)): float(v) for k, v in mc.items()},
             solve_ms_mean=float(st.mean()), solve_ms_p99=float(np.percentile(st, 99)),
             solve_ms_max=float(st.max()), n_fail=int(ctl.n_fail), n_solves=int(len(st)),
             sig_used=int(getattr(ctl, "sig_used", 0)), sig_max=float(getattr(ctl, "sig_max", 0.0)))
    f.write_text(json.dumps(m), newline="\n")
    if s == 0 and y in TRAIN and ctrl in ("RMR2", "PF-MR2"):          # trajectories for diagnostics
        df["price"] = sc.price
        df.to_csv(RUNS / "traj" / (key(cfg, ctrl, hp, y, s) + ".csv.gz"), index=False)
    return m


BASE = dict(ratio=1.0, CI_cap=4.0)
MON = dict(BASE, cap_period="monthly")
MOD3 = dict(n_mod=3, stack_min=0.2)
YEARS = [2020, 2021, 2022]
TRAIN = [2020, 2021]           # design-stage pilots use these wind years only (2022 is design-blind)


def rmr2(cfg, years, seeds, grid):
    return [(cfg, "RMR2", norm(hp), y, s) for y in years for s in seeds for hp in grid]


def cart(**kw):
    """Cartesian product of option lists -> list of hp dicts."""
    import itertools
    ks = list(kw)
    return [dict(zip(ks, v)) for v in itertools.product(*[kw[k] for k in ks])]


if __name__ == "__main__":
    import os
    from stages_mr2 import STAGES
    jobs = [j for st in sys.argv[1:] for j in STAGES[st]()]
    seen = set(); uniq = []
    for j in jobs:
        k = key(*j)
        if k not in seen:
            seen.add(k); uniq.append(j)
    todo = [j for j in uniq if not (RUNS / (key(*j) + ".json")).exists()]
    todo.sort(key=lambda j: (j[3], j[4], json.dumps(j[0], sort_keys=True)))
    # H2_ORDER lets a second (third) driver share a stage without duplicating in-flight jobs: "rev" runs
    # the sorted list backwards, "mid" from its middle outwards (cached results are skipped at run time)
    order = os.environ.get("H2_ORDER", "")
    if order == "rev":
        todo = todo[::-1]
    elif order == "mid":
        todo = todo[len(todo) // 2:] + todo[:len(todo) // 2][::-1]
    elif order.startswith("at"):                  # e.g. "at0.25": start a quarter into the list
        i = int(float(order[2:]) * len(todo))
        todo = todo[i:] + todo[:i][::-1]
    nproc = int(os.environ.get("H2_PROCS", 6))
    print(f"{len(uniq)} jobs, {len(todo)} to run on {nproc} processes", flush=True)
    t0 = time.time()
    with Pool(nproc) as pool:
        for i, m in enumerate(pool.imap_unordered(job, todo, chunksize=1)):
            print(f"{i + 1}/{len(todo)}  {time.time() - t0:.0f}s  {m['ctrl']} {hpstr(m['hp'])} {m['year']}_{m['seed']}"
                  f"  cost {m['total_cost_MKRW']:.2f}", flush=True)
