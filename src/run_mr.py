"""
Driver for the multi-resolution, accounting-period-aware MPC (MR-MPC) experiments.

Same protocol as run_experiments.py: identical scenarios (build), plant, metrics and
scoring window; every grid point is run on every scenario and settings are selected
leave-one-resource-year-out in analyze_mr.py.  Results are cached per run in
outputs/runs_mr/*.json, so the driver is restartable.

Controllers (hp in brackets)
  MR-MPC     [n_days, R]       analog-scenario tail (K = 10), constant reserve R   [proposed]
  MR-CR      [n_days, alpha]   analog-scenario tail, rolling conformal reserve
  MR-clim    [n_days, R]       deterministic climatology tail (ablation)
  PF-MR      n_days            perfect hourly forecasts and perfect tail (horizon value)
  MR-MILP    [n_days, R]       MR-MPC with module minimum-load binaries (first 12 h)
  MR-CR-MILP [n_days, alpha]   MR-CR with minimum-load binaries

Usage:  python run_mr.py STAGE [STAGE ...]     (stages defined in STAGES below)
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
from multiprocessing import Pool
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from experiment import build, WARM_DAYS, ROOT
from controllers import perfect_forecast_matrices, net_error_scores, online_conformal_reserve
from system import Params, Plant, metrics
from mr_mpc import MRMPC, analog_wind

RUNS = ROOT / "outputs" / "runs_mr"; RUNS.mkdir(parents=True, exist_ok=True)
SKIP = WARM_DAYS * 24
BUILD_KEYS = ("profile", "wcap", "plant", "fc", "days")


def key(cfg, ctrl, hp, y, s):
    c = "_".join(f"{k}{v}" for k, v in sorted(cfg.items()))
    return f"{c}__{ctrl}_{hp}__{y}_{s}"


_SC = {}


def job(args):
    cfg, ctrl, hp, y, s = args
    f = RUNS / (key(cfg, ctrl, hp, y, s) + ".json")
    if f.exists():
        return json.loads(f.read_text())
    p = Params(**{k: v for k, v in cfg.items() if k not in BUILD_KEYS})
    bk = (json.dumps(cfg, sort_keys=True), y, s)
    if bk not in _SC:
        _SC.clear()
        sc = build(y, s, p, wcap=cfg.get("wcap", "matched"))
        _SC[bk] = (sc, analog_wind(sc, y))
    sc, Wan = _SC[bk]
    t0 = time.time()
    milp = ctrl.endswith("MILP")
    if ctrl in ("MR-MPC", "MR-MILP", "MR-clim"):
        nd, R = hp
        Wt = sc.W_fc["climatology"][:, 0] if ctrl == "MR-clim" else Wan
        ctl = MRMPC(p, sc.W_fc["mean"], sc.D_fc, Wt, R=float(R), n_days=int(nd), milp=milp)
    elif ctrl in ("MR-CR", "MR-CR-MILP"):
        nd, a = hp
        sco = net_error_scores(sc.W_fc["mean"], sc.D_fc, sc.W, sc.D, p)
        R = online_conformal_reserve(sco, a, warm=7 * 24, cap=0.8 * p.S_max)
        ctl = MRMPC(p, sc.W_fc["mean"], sc.D_fc, Wan, R=R, n_days=int(nd), milp=milp)
    elif ctrl in ("RMR-MPC", "RMR-MILP"):          # risk-averse tail: hp = [n_days, R, beta, gamma]
        nd, R, b_, g_ = hp
        ctl = MRMPC(p, sc.W_fc["mean"], sc.D_fc, Wan, R=float(R), n_days=int(nd), milp=milp,
                    beta=float(b_), gamma=float(g_))
    elif ctrl in ("RMR-CR", "RMR-CR-MILP"):         # hp = [n_days, alpha, beta, gamma]
        nd, a, b_, g_ = hp
        sco = net_error_scores(sc.W_fc["mean"], sc.D_fc, sc.W, sc.D, p)
        R = online_conformal_reserve(sco, a, warm=7 * 24, cap=0.8 * p.S_max)
        ctl = MRMPC(p, sc.W_fc["mean"], sc.D_fc, Wan, R=R, n_days=int(nd), milp=milp,
                    beta=float(b_), gamma=float(g_))
    elif ctrl in ("PF-MR", "PF-MR-MILP"):
        Wp, Dp = perfect_forecast_matrices(sc)
        ctl = MRMPC(p, Wp, Dp, sc.W, R=0.0, n_days=int(hp), D_true=sc.D, milp=milp)
    else:
        raise ValueError(ctrl)
    plant = Plant(p, sc)
    for t in range(len(sc.D)):
        plant.step(t, ctl(t, plant, sc))
    df = plant.results()
    m = {k: float(v) for k, v in metrics(df, p, SKIP).items()}
    st = np.array(ctl.solve_times) * 1e3
    m.update(cfg=cfg, ctrl=ctrl, hp=hp, year=y, seed=s, runtime_s=time.time() - t0,
             C_w=float(sc.meta["C_w"]), K_tail=int(len(Wan)) if ctrl not in ("MR-clim", "PF-MR", "PF-MR-MILP") else 1,
             solve_ms_mean=float(st.mean()), solve_ms_p99=float(np.percentile(st, 99)),
             solve_ms_max=float(st.max()), n_fail=int(ctl.n_fail), n_solves=int(len(st)),
             sig_used=int(ctl.sig_used), sig_max=float(ctl.sig_max))
    f.write_text(json.dumps(m), newline="\n")
    if s == 0 and y == 2021:
        df.to_csv(RUNS / (key(cfg, ctrl, hp, y, s) + ".csv.gz"), index=False)
    return m


BASE = dict(ratio=1.0, CI_cap=4.0)
MON = dict(BASE, cap_period="monthly")
MOD3 = dict(n_mod=3, stack_min=0.2)
YEARS = [2020, 2021, 2022]
ND = [7, 14, 28]
RS = [0, 25, 50, 100]
ALPHAS = [0.1, 0.05, 0.01]


RISK = [(0.0, 0.2), (0.5, 0.2), (1.0, 0.2)]      # (beta, gamma); beta = 0: risk-neutral tail


def grid(cfg, seeds, nds=(14, 28), rs=(25, 50, 100), risk=RISK, alphas=(0.05, 0.01),
         cr_risk=((0.5, 0.2), (1.0, 0.2)), clim_rs=(), pf=(28,), milp=False):
    sfx = "-MILP" if milp else ""
    J = []
    for y in YEARS:
        for s in seeds:
            for nd in nds:
                for R in rs:
                    for b_, g_ in risk:
                        J.append((cfg, "RMR" + ("-MILP" if milp else "-MPC"), [nd, R, b_, g_], y, s))
            for a in alphas:
                for b_, g_ in cr_risk:
                    J.append((cfg, "RMR-CR" + sfx, [nds[0], a, b_, g_], y, s))
            for R in clim_rs:
                J.append((cfg, "MR-clim", [nds[0], R], y, s))
            for nd in pf:
                J.append((cfg, "PF-MR" + sfx, nd, y, s))
    return J


STAGES = {
    "pilot": lambda: [(MON, "MR-MPC", [nd, R], 2021, 0) for nd in (14, 28) for R in (0, 25, 50)]
                     + [(MON, "MR-CR", [28, 0.01], 2021, 0)],
    "pilot2": lambda: [(MON, "RMR-MPC", [14, R, b, g], 2021, 0) for R in (0, 25)
                       for b, g in ((1.0, 0.1), (1.0, 0.2), (1.0, 0.3), (0.5, 0.2))],
    # main evaluation, 36 scenarios (12 realizations x 3 years), as in the paper
    "monthly": lambda: grid(MON, range(12), rs=(25, 50), alphas=(0.01,), clim_rs=(25,)),
    "cumulative": lambda: grid(BASE, range(12), nds=(14,), rs=(25, 50), risk=[(0.0, 0.2), (0.5, 0.2)],
                               alphas=(0.05,), cr_risk=((0.5, 0.2),)),
    # fixed contract sized on the training years, monthly accounting, 36 scenarios
    "fixedcap_monthly": lambda: grid(dict(MON, wcap="fixed"), range(12), nds=(14,), rs=(25, 50),
                                     risk=[(0.5, 0.2)], alphas=(0.01,), cr_risk=((0.5, 0.2),), pf=()),
    # minimum load, three 1.1-MW modules at 20 %, 12 scenarios (4 x 3), as in the paper
    "minload_cum": lambda: grid(dict(BASE, **MOD3), range(4), nds=(14,), rs=(0,), risk=[(0.0, 0.2), (0.5, 0.2)],
                                alphas=(0.5,), cr_risk=((0.5, 0.2),), milp=True),
    "minload_mon": lambda: grid(dict(MON, **MOD3), range(4), nds=(14,), rs=(0,), risk=[(0.0, 0.2), (0.5, 0.2)],
                                alphas=(0.5,), cr_risk=((0.5, 0.2),), milp=True),
}


if __name__ == "__main__":
    import os
    jobs = [j for st in sys.argv[1:] for j in STAGES[st]()]
    todo = [j for j in jobs if not (RUNS / (key(*j) + ".json")).exists()]
    # stages run in the order given; within a stage, group by scenario so that a worker
    # usually reuses the scenario it built for the previous job
    order = {id(j): i for i, j in enumerate(jobs)}
    stage_of = {}
    for st in sys.argv[1:]:
        for j in STAGES[st]():
            stage_of.setdefault(key(*j), sys.argv[1:].index(st))
    todo.sort(key=lambda j: (stage_of[key(*j)], j[3], j[4]))
    nproc = int(os.environ.get("H2_PROCS", max(1, (os.cpu_count() or 2) - 4)))
    print(f"{len(jobs)} jobs, {len(todo)} to run on {nproc} processes", flush=True)
    t0 = time.time()
    with Pool(nproc) as pool:
        for i, m in enumerate(pool.imap_unordered(job, todo, chunksize=1)):
            if (i + 1) % 25 == 0 or i + 1 == len(todo):
                print(f"{i + 1}/{len(todo)}  {time.time() - t0:.0f}s", flush=True)
