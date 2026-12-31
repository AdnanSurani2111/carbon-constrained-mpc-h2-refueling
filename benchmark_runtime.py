"""Re-measure the runtimes reported in the paper on the current machine.

    python benchmark_runtime.py            # one scenario (2021/22, seed 0, cap 4)

Prints and saves outputs/benchmark_<hostname>.json with machine information,
the wall time of one 257-day closed-loop run for MPC (R=0), CR-MPC (alpha=0.1)
and SMPC (N=10), and LP solve-time statistics.  The pipeline is CPU-only; the
GPU is not used.
"""
from __future__ import annotations
import json
import os
import platform
import socket
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import scipy  # noqa: E402
import lightgbm  # noqa: E402
from experiment import build  # noqa: E402
from controllers import (MPC, ScenarioMPC, net_error_scores,  # noqa: E402
                         online_conformal_reserve, run)
from system import Params  # noqa: E402


def stats(ctl):
    st = np.array(ctl.solve_times) * 1e3
    return dict(mean_ms=float(st.mean()), p99_ms=float(np.percentile(st, 99)),
                max_ms=float(st.max()), n_solves=int(len(st)), n_fail=int(ctl.n_fail))


def main():
    p = Params(ratio=1.0, CI_cap=4.0)
    t0 = time.perf_counter(); sc = build(2021, 0, p); t_build = time.perf_counter() - t0
    out = dict(machine=dict(host=socket.gethostname(), platform=platform.platform(),
                            processor=platform.processor(), cpu_count=os.cpu_count(),
                            python=sys.version.split()[0], numpy=np.__version__,
                            scipy=scipy.__version__, lightgbm=lightgbm.__version__),
               scenario_build_s=t_build)
    ctl = MPC(p, sc.W_fc["mean"], sc.D_fc, R=0.0)
    t0 = time.perf_counter(); run(ctl, p, sc); out["MPC_R0"] = dict(run_s=time.perf_counter() - t0, **stats(ctl))
    sco = net_error_scores(sc.W_fc["mean"], sc.D_fc, sc.W, sc.D, p)
    R = online_conformal_reserve(sco, 0.1, warm=7 * 24, cap=0.8 * p.S_max)
    ctl = MPC(p, sc.W_fc["mean"], sc.D_fc, R=R)
    t0 = time.perf_counter(); run(ctl, p, sc); out["CR_MPC"] = dict(run_s=time.perf_counter() - t0, **stats(ctl))
    ctl = ScenarioMPC(p, sc.W_fc["mean"], sc.D_fc, sc.W, sc.D, n_scen=10, window=24 * 56, seed=0)
    t0 = time.perf_counter(); run(ctl, p, sc); out["SMPC_N10"] = dict(run_s=time.perf_counter() - t0, **stats(ctl))
    print(json.dumps(out, indent=1))
    f = ROOT / "outputs" / f"benchmark_{socket.gethostname()}.json"
    f.parent.mkdir(exist_ok=True); f.write_text(json.dumps(out, indent=1))
    print("saved", f)


if __name__ == "__main__":
    main()
