"""Tests of the round-2 period-aware planner (src/mr_mpc2.py)."""
import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from experiment import build                     # noqa: E402
from system import Params, Plant                 # noqa: E402
from controllers import MPC                      # noqa: E402
from mr_mpc import MRMPC, analog_wind            # noqa: E402
from mr_mpc2 import MRMPC2, analog_wind2         # noqa: E402


@pytest.mark.parametrize("cap_period", ["cumulative", "monthly"])
def test_no_tail_reproduces_48h_planner(cap_period):
    """N_d = 0: the round-2 planner commits exactly the base MPC's import (any rho)."""
    p = Params(ratio=1.0, CI_cap=4.0, cap_period=cap_period)
    sc = build(2021, 0, p)
    a = MPC(p, sc.W_fc["mean"], sc.D_fc, R=50.0)
    b = MRMPC2(p, sc.W_fc["mean"], sc.D_fc, sc.W_fc["climatology"][:, 0], R=50.0, n_days=0, rho=0.9)
    pl = Plant(p, sc)
    for t in range(0, 24 * 35):
        ga, gb = a(t, pl, sc), b(t, pl, sc)
        assert abs(ga - gb) < 1e-6
        pl.step(t, ga)


def test_rho_one_reproduces_round1_planner():
    """rho = 1 with uniform weights is the round-1 RMR-MPC (same committed imports)."""
    p = Params(ratio=1.0, CI_cap=4.0, cap_period="monthly")
    sc = build(2021, 0, p)
    Wan = analog_wind(sc, 2021)
    a = MRMPC(p, sc.W_fc["mean"], sc.D_fc, Wan, R=25.0, n_days=14, beta=0.5, gamma=0.2)
    b = MRMPC2(p, sc.W_fc["mean"], sc.D_fc, Wan, R=25.0, n_days=14, beta=0.5, gamma=0.2, rho=1.0)
    pl = Plant(p, sc)
    for t in range(0, 24 * 33):                       # spans the Nov/Dec boundary
        ga, gb = a(t, pl, sc), b(t, pl, sc)
        assert abs(ga - gb) < 1e-5 * max(1.0, abs(ga))
        pl.step(t, ga)


def test_free_year_analogs_are_out_of_window():
    """The analog pool uses only the other resource windows and the spliced free year
    (Nov-Dec 2023 + Jan-Jul 2020), never the scenario's own window."""
    import pandas as pd
    from data import load_kpx
    p = Params(ratio=1.0, CI_cap=4.0, cap_period="monthly")
    for y in (2020, 2021, 2022):
        sc = build(y, 0, p)
        W, src = analog_wind2(sc, y, shifts=(0,))
        assert W.shape == (3, len(sc.D)) and y not in src and 0 in src
        own = sc.W
        for row in W:
            assert not np.allclose(row, own)
        # the free-year row starts on 1 Nov 2023 and continues on 1 Jan 2020
        pu = load_kpx("wind")
        fy = W[list(src).index(0)] / sc.meta["C_w"]
        assert np.allclose(fy[:24], pu["2023-11-01"].values)
        assert np.allclose(fy[61 * 24: 62 * 24], pu["2020-01-01"].values)


def test_discounted_tail_closed_loop_feasible_and_guard_holds():
    p = Params(ratio=1.0, CI_cap=4.0, cap_period="monthly")
    sc = build(2021, 0, p)
    W, _ = analog_wind2(sc, 2021)
    c = MRMPC2(p, sc.W_fc["mean"], sc.D_fc, W, R=0.0, n_days=14, beta=0.5, gamma=0.2, rho=0.97)
    pl = Plant(p, sc)
    for t in range(0, 24 * 33):
        pl.step(t, c(t, pl, sc))
    df = pl.results()
    assert c.n_fail == 0 and c.sig_used == 0
    for _, g in df.groupby("month"):
        assert p.EF * g.g.sum() <= p.CI_cap * g.h.sum() + 1e-6


def test_period_horizon_reaches_next_month_and_tou_blocks():
    """horizon='period': the tail always reaches d_after days into the next month; tou_days splits
    the first tail days at tariff changes (one price level per block) and never crosses midnight."""
    p = Params(ratio=1.0, CI_cap=4.0, cap_period="monthly")
    sc = build(2021, 0, p)
    c = MRMPC2(p, sc.W_fc["mean"], sc.D_fc, sc.W_fc["climatology"][:, 0], R=25.0, n_days=7,
               horizon="period", n_min=7, d_after=3, tou_days=2)
    mo = sc.ts.month.values
    for t in (0, 100, 500, 700, 1000):
        bl = c.blocks(sc, t)
        nxt = np.nonzero(mo[t:] != mo[t])[0]
        end_month = t + int(nxt[0]) if len(nxt) else len(mo)
        assert bl[-1][1] >= min(end_month + 72, len(mo)) and bl[-1][1] >= t + 48 + 7 * 24
        for a, b in bl:
            assert len(np.unique(sc.price[a:b])) == 1 or (a - t - 48) >= 48
            assert (sc.ts[0].hour + a) // 24 == (sc.ts[0].hour + b - 1) // 24


def test_minload_tail_reduces_usable_wind_and_stays_feasible():
    """With the dead band, the minimum-load tail adds the top-up rows; without dead band it is inert."""
    from mr_mpc2 import MRPlanner2
    p0 = Params(ratio=1.0, CI_cap=4.0)
    p1 = Params(ratio=1.0, CI_cap=4.0, n_mod=3, stack_min=0.2)
    sc = build(2021, 0, p0)
    for p, expect in ((p0, False), (p1, True)):
        W, _ = analog_wind2(sc, 2021, shifts=(0,))
        c = MRMPC2(p, sc.W_fc["mean"], sc.D_fc, W, R=0.0, n_days=3, minload_tail=True)
        tails = c._tails(sc, 200, [0] * 48, 180.0)
        assert any("W_lo" in b for b in tails[0]) == expect
        pl = Plant(p, sc)
        for t in range(200, 230):
            pl.step(t, c(t, pl, sc))
        assert c.n_fail == 0


def test_pool_Y_has_all_shifts_and_no_leak():
    """Pool Y: 3 source years x 5 shifts; the free year is calendar-mapped (Aug-Dec 2023,
    Jan-Jul 2020) and no row coincides with the test-year wind over any 48-h stretch."""
    import pandas as pd
    from data import load_kpx
    from mr_mpc2 import analog_wind3
    pu = load_kpx("wind")
    p = Params(ratio=1.0, CI_cap=4.0, cap_period="monthly")
    for y in (2020, 2021, 2022):
        sc = build(y, 0, p)
        W, src = analog_wind3(sc, y)
        assert W.shape == (15, len(sc.D)) and list(src).count(0) == 5 and y not in src
        f0 = W[list(src).index(0) + 2] / sc.meta["C_w"]          # free year, shift 0
        assert np.allclose(f0[:24], pu["2023-11-01"].values)
        jan = int((pd.Timestamp(f"{y + 1}-01-01") - pd.Timestamp(f"{y}-11-01")) / pd.Timedelta(hours=1))
        assert np.allclose(f0[jan:jan + 24], pu["2020-01-01"].values)
        own = sc.W
        for row in W:
            for a in range(0, len(own) - 48, 24 * 7):
                assert not np.allclose(row[a:a + 48], own[a:a + 48])


def test_cumulative_period_horizon_reaches_run_end_with_coarse_blocks():
    """Cumulative accounting, horizon='period': the tail ends at the run end; with coarse_after the far
    blocks are longer than a day but never cross a month start or a midnight boundary."""
    p = Params(ratio=1.0, CI_cap=4.0)
    sc = build(2021, 0, p)
    c = MRMPC2(p, sc.W_fc["mean"], sc.D_fc, sc.W_fc["climatology"][:, 0], R=0.0, n_days=14,
               horizon="period", coarse_after=14)
    mo = sc.ts.month.values; T = len(mo); hr0 = sc.ts[0].hour
    for t in (0, 1234, 3000, 5000):
        bl = c.blocks(sc, t)
        assert bl[-1][1] == T and bl[0][0] == t + 48
        assert all(b0 == a1 for (_, b0), (a1, _) in zip(bl[:-1], bl[1:]))
        for a, b in bl:
            assert len(set(mo[a:b])) == 1
            assert (hr0 + a) % 24 == 0 or a == t + 48
        assert max(b - a for a, b in bl) > 24 or T - t < 24 * 20


def test_nonanticipative_tail_shares_purchases_and_is_more_cautious():
    """na_days: the tail grid purchases of the first na_days are identical across scenarios;
    with one scenario the option changes nothing; the closed loop stays feasible."""
    p = Params(ratio=1.0, CI_cap=4.0, cap_period="monthly")
    sc = build(2021, 0, p)
    Wan = analog_wind(sc, 2021)
    one = Wan[:1]
    a = MRMPC2(p, sc.W_fc["mean"], sc.D_fc, one, R=25.0, n_days=14, beta=0.5, gamma=0.2)
    b = MRMPC2(p, sc.W_fc["mean"], sc.D_fc, one, R=25.0, n_days=14, beta=0.5, gamma=0.2, na_days=7)
    pl = Plant(p, sc)
    for t in range(0, 24 * 5):
        ga, gb = a(t, pl, sc), b(t, pl, sc)
        assert abs(ga - gb) < 1e-6 * max(1.0, abs(ga))
        pl.step(t, ga)
    c = MRMPC2(p, sc.W_fc["mean"], sc.D_fc, Wan, R=25.0, n_days=7, beta=0.0, na_days=-1, horizon="period")
    pl = Plant(p, sc)
    t = 24 * 3
    for k in range(t):
        pl.step(k, c(k, pl, sc))
    pid_h = [0] * c.H
    tails = c._tails(sc, t, pid_h, 180.0)
    assert any(b_["na"] for b_ in tails[0]) and not all(b_["na"] for b_ in tails[0])
    Hp, Gp = pl.budget_state(t)
    x, I = c.planner.solve(pl.S, c.W_fc[t][:c.H], c.D_fc[t][:c.H], sc.price[t:t + c.H], c.reserve(t),
                           p.EF * Gp - p.CI_cap * Hp, pid_h, tails)
    nh, nb = I["nh"], len(tails[0])
    # recover the per-scenario grid columns: blocks are laid out scenario by scenario
    cols, j = [], nh
    for tl in tails:
        cs = []
        for blk in tl:
            nl = len(blk["levels"])
            cs.append(list(range(j + 6, j + 6 + nl)))
            j += 6 + nl + (len(blk.get("lo") or []) if blk.get("lo") else (1 if blk.get("W_lo", 0) > 0 else 0))
        cols.append(cs)
    for ib in range(nb):
        if tails[0][ib]["na"]:
            for k in range(1, len(tails)):
                assert np.allclose(x[cols[k][ib]], x[cols[0][ib]], atol=1e-6)
    for k in range(t, t + 24 * 3):
        pl.step(k, c(k, pl, sc))
    assert c.n_fail == 0
