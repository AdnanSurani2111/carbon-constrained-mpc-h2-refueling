"""Diagnostics for the minimum-load experiment (2021/22, realization 0, one 3.3 MW stack,
10% minimum load): perfect-forecast MILP-MPC with a longer horizon, and with a value of the
carbon budget equal to the dual of the period-total carbon constraint of the relaxed bound
(about 640 KRW/kgCO2e; anticipative, used only to explain the gap to the bound).
Writes outputs/v18_minload_diag.json."""
from __future__ import annotations
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from experiment import build, ROOT
from system import Params, Plant, metrics
from controllers import MPC, perfect_forecast_matrices

def run(H=48, lam=0.0):
    p = Params(ratio=1.0, CI_cap=4.0, n_mod=1, stack_min=0.1); sc = build(2021, 0, p)
    c = MPC(p, *perfect_forecast_matrices(sc, H), R=0.0, milp=True, H_int=12, lam=lam, H=H); pl = Plant(p, sc)
    for t in range(len(sc.D)):
        pl.step(t, c(t, pl, sc))
    m = metrics(pl.results(), p, 28 * 24)
    return dict(H=H, lam=lam, cost=m["total_cost_MKRW"], J=m["J_full_MKRW"], DSR=m["DSR"], grid_MWh=m["grid_MWh"])

if __name__ == "__main__":
    out = [run(48, 640.0), run(120, 0.0)]
    (ROOT / "outputs" / "v18_minload_diag.json").write_text(json.dumps(out, indent=1), newline="\n")
    print(out)
