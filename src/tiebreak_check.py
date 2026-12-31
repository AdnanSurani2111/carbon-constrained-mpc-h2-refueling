"""Does the tie-break perturbation preserve the primary optimum?
For planning problems sampled along closed-loop trajectories, solve the LP with the
tie-break (tie = +1 defer, -1 advance) and without it (tie = 0), and evaluate every
solution on the UNPERTURBED objective.  Reports the largest excess of a perturbed
solution's primary objective over the unperturbed optimum, in KRW and relative."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from experiment import build, ROOT
from system import Params, Plant
from controllers import MPC, _LP, online_conformal_reserve, net_error_scores


class _Rec(MPC):
    def __init__(self, *a, every=7, **k):
        super().__init__(*a, **k); self.every = every; self.inputs = []
    def __call__(self, t, plant, sc):
        if t % self.every == 0:
            Wh, Dh, pr, m = self._inputs(t, sc); Hp, Gp = plant.budget_state(t)
            self.inputs.append((plant.S, Wh, Dh, pr, np.array(self.reserve(t), float), Hp, Gp, m))
        return super().__call__(t, plant, sc)


def check(cfg, ctrl, years=(2020, 2021, 2022), seed=0):
    out = []
    for y in years:
        p = Params(**cfg); sc = build(y, seed, p)
        if ctrl == "MPC0":
            c = _Rec(p, sc.W_fc["mean"], sc.D_fc, R=0.0)
        else:
            R = online_conformal_reserve(net_error_scores(sc.W_fc["mean"], sc.D_fc, sc.W, sc.D, p), 0.05,
                                         warm=7 * 24, cap=0.8 * p.S_max)
            c = _Rec(p, sc.W_fc["mean"], sc.D_fc, R=R)
        pl = Plant(p, sc)
        for t in range(len(sc.D)):
            pl.step(t, c(t, pl, sc))
        lps = {tb: _LP(p, 48, tie=tb) for tb in (1.0, -1.0, 0.0)}
        for (S0, Wh, Dh, pr, R, Hp, Gp, m) in c.inputs:
            c0 = lps[0.0].cost(pr)
            x = {tb: lps[tb].solve(S0, Wh, Dh, pr, R, Hp, Gp, m) for tb in lps}
            f0 = c0 @ x[0.0]
            for tb in (1.0, -1.0):
                d = c0 @ x[tb] - f0
                out.append(dict(year=y, tie=tb, excess_KRW=float(d), rel=float(d / max(abs(f0), 1.0)),
                                g0_diff=float(abs(x[tb][lps[tb].idx["g"][0]] - x[0.0][lps[0.0].idx["g"][0]]))))
    return out


if __name__ == "__main__":
    res = {}
    for name, cfg in (("cumulative", dict(ratio=1.0, CI_cap=4.0)),
                      ("monthly", dict(ratio=1.0, CI_cap=4.0, cap_period="monthly"))):
        for ctrl in ("MPC0", "CR"):
            r = check(cfg, ctrl)
            ex = np.array([q["excess_KRW"] for q in r]); rel = np.array([q["rel"] for q in r])
            gd = np.array([q["g0_diff"] for q in r])
            res[f"{name}_{ctrl}"] = dict(n=len(r), max_excess_KRW=float(ex.max()), mean_excess_KRW=float(ex.mean()),
                                         max_rel=float(rel.max()), share_g0_differs=float((gd > 1.0).mean()),
                                         max_g0_diff_kWh=float(gd.max()))
            print(name, ctrl, res[f"{name}_{ctrl}"], flush=True)
    (ROOT / "outputs" / "tiebreak_check.json").write_text(json.dumps(res, indent=1), newline="\n")
