"""Tests of the period-aware multi-resolution planner (RMR-MPC, src/mr_mpc.py)."""
import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from experiment import build                     # noqa: E402
from system import Params, Plant                 # noqa: E402
from controllers import MPC                      # noqa: E402
from mr_mpc import MRMPC, analog_wind, tail_blocks   # noqa: E402


@pytest.mark.parametrize("cap_period", ["cumulative", "monthly"])
def test_no_tail_reproduces_48h_planner(cap_period):
    """With N_d = 0 the multi-resolution planner commits exactly the base MPC's import,
    including across a month boundary (hours 0-840 contain 1 Dec)."""
    p = Params(ratio=1.0, CI_cap=4.0, cap_period=cap_period)
    sc = build(2021, 0, p)
    a = MPC(p, sc.W_fc["mean"], sc.D_fc, R=50.0)
    b = MRMPC(p, sc.W_fc["mean"], sc.D_fc, sc.W_fc["climatology"][:, 0], R=50.0, n_days=0)
    pl = Plant(p, sc)
    for t in range(0, 24 * 35):
        ga, gb = a(t, pl, sc), b(t, pl, sc)
        assert abs(ga - gb) < 1e-6
        pl.step(t, ga)


def test_tail_blocks_align_to_midnight_and_truncate():
    p = Params(ratio=1.0, CI_cap=4.0, cap_period="monthly")
    sc = build(2021, 0, p)
    T = len(sc.D)
    bl = tail_blocks(sc, 5, 48, 14)
    assert bl[0][0] == 53 and all((b0 % 24) == 0 for b0, _ in bl[1:])
    assert sum(b - a for a, b in bl) == 24 * 14
    assert tail_blocks(sc, T - 10, 48, 14) == []          # nothing beyond the run end


def test_scenario_tail_is_feasible_and_guard_holds():
    """Closed loop with K analog tails and CVaR: no solver failure, no carbon slack, and the
    executed imports respect the monthly carbon limit in every month."""
    p = Params(ratio=1.0, CI_cap=4.0, cap_period="monthly")
    sc = build(2021, 0, p)
    Wan = analog_wind(sc, 2021)
    assert Wan.shape == (10, len(sc.D))
    c = MRMPC(p, sc.W_fc["mean"], sc.D_fc, Wan, R=25.0, n_days=14, beta=0.5, gamma=0.2)
    pl = Plant(p, sc)
    for t in range(0, 24 * 40):                        # spans the Nov/Dec boundary
        pl.step(t, c(t, pl, sc))
    df = pl.results()
    assert c.n_fail == 0 and c.sig_used == 0
    for _, g in df.groupby("month"):
        assert p.EF * g.g.sum() <= p.CI_cap * g.h.sum() + 1e-6
