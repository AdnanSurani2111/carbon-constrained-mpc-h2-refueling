"""
Does conditioning the wind analogs on the current state add skill beyond lead 48 h?
Analog-ensemble weighting.  Offline check on the TRAINING wind
years only (2020, 2021; 2022 is design-blind).

At every issue time t (daily at 00:00 after the warm-up) the target is the per-unit wind energy
min(W, x_max) summed over tail windows that start at lead 48 h:  days 3-5 and days 3-14.
Ensembles: the analog pool of analog_wind2 (other resource windows + free year) with daily shifts
in +-21 days, weighted
  * uniformly,
  * by a Gaussian kernel on the distance between the analog's hours [t-24, t) and the observed
    last 24 h, plus the distance between its hours [t, t+48) and the LightGBM 48-h mean forecast
    (Delle Monache et al. 2013), bandwidth h in {0.5, 1, 2} x median distance,
  * k nearest neighbours (k = 10, 20).
Scores: CRPS of the weighted ensemble and absolute error of its mean, averaged over issue times.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from experiment import build, WARM_DAYS
from system import Params
from mr_mpc2 import analog_wind2


def crps(x, w, y):
    """CRPS of a weighted ensemble (members x, weights w summing to 1) at observation y."""
    i = np.argsort(x); x, w = x[i], w[i]
    F = np.cumsum(w)
    # integral of (F(z) - 1{z >= y})^2 over z, piecewise constant between members
    grid = np.r_[x, y]; grid.sort()
    tot = 0.0
    for a, b in zip(grid[:-1], grid[1:]):
        if b <= a:
            continue
        m = 0.5 * (a + b)
        Fm = F[np.searchsorted(x, m, side="right") - 1] if m >= x[0] else 0.0
        tot += (Fm - (1.0 if m >= y else 0.0)) ** 2 * (b - a)
    return tot


def main():
    p = Params(ratio=1.0, CI_cap=4.0, cap_period="monthly")
    shifts = tuple(range(-21, 22))
    res = {}
    for y in (2020, 2021):
        sc = build(y, 0, p)
        A, src = analog_wind2(sc, y, shifts=shifts)
        A = np.minimum(A, p.x_max) / sc.meta["C_w"]          # per-unit, clipped
        Wt = np.minimum(sc.W, p.x_max) / sc.meta["C_w"]
        F = sc.W_fc["mean"] / sc.meta["C_w"]
        T = len(Wt)
        for t in range(WARM_DAYS * 24, T - 14 * 24 - 48, 24):
            past = A[:, t - 24:t]; fut = A[:, t:t + 48]
            d = np.sqrt(((past - Wt[t - 24:t]) ** 2).mean(1) + ((fut - F[t, :48]) ** 2).mean(1))
            med = np.median(d)
            for lab, (a, b) in (("d3-5", (48, 120)), ("d3-14", (48, 48 + 12 * 24))):
                e = A[:, t + a:t + b].mean(1); obs = Wt[t + a:t + b].mean()
                ws = {"uniform": np.full(len(e), 1 / len(e))}
                for hb in (0.5, 1.0, 2.0):
                    k = np.exp(-0.5 * (d / (hb * med)) ** 2); ws[f"kernel{hb}"] = k / k.sum()
                for kk in (10, 20):
                    w = np.zeros(len(e)); w[np.argsort(d)[:kk]] = 1 / kk; ws[f"knn{kk}"] = w
                for nm, w in ws.items():
                    r = res.setdefault((y, lab, nm), [[], []])
                    r[0].append(crps(e, w, obs)); r[1].append(abs((w * e).sum() - obs))
    print(f"{'year':5s} {'target':6s} {'weights':10s} {'CRPS':>8s} {'MAE':>8s}  (per-unit mean wind)")
    for (y, lab, nm), (c, m) in sorted(res.items()):
        print(f"{y:5d} {lab:6s} {nm:10s} {np.mean(c):8.4f} {np.mean(m):8.4f}")


if __name__ == "__main__":
    main()
