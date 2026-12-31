"""Unit tests for the reconstruction, plant model, carbon guard and planner,
bounds and conformal reserve.

Run from the repository root:  python -m pytest -q
The tests use a 30-day slice of one scenario and take about a minute
(the first run also trains the wind forecaster for that resource-year).
"""
from __future__ import annotations
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from system import Params, Scenario, EventPlant  # noqa: E402
from controllers import (RBReact, MPC, perfect_forecast_matrices, offline_lp,  # noqa: E402
                         offline_lp_prefix, conformal_reserve, run)
from data import load_hamdeok, sample_events, P_FILL_MAX, C_FILL_MIN  # noqa: E402
from experiment import build  # noqa: E402

DAYS = 30


def _slice(sc, T):
    return Scenario(W=sc.W[:T].copy(), D=sc.D[:T].copy(), price=sc.price[:T].copy(), ts=sc.ts[:T],
                    W_fc={k: v[:T] for k, v in sc.W_fc.items()}, D_fc=sc.D_fc[:T],
                    meta=dict(events=sc.meta["events"][sc.meta["events"].hour < T].reset_index(drop=True)))


@pytest.fixture(scope="module")
def short_scenario():
    p = Params(ratio=1.0, CI_cap=4.0)
    sc = build(2021, 0, p)
    return p, _slice(sc, DAYS * 24)


def test_reconstruction_preserves_daily_records_and_classes():
    d = load_hamdeok()
    ev = sample_events(d, "bimodal", seed=7)
    g = ev.groupby("day")
    days = d.kg.values > 0
    assert np.allclose(g.kg.sum().values, d.kg.values[days], atol=1e-8)
    assert (g.commercial.sum().values == d.n_c.values[days]).all()
    assert ((~ev.commercial).groupby(ev.day).sum().values == d.n_p.values[days]).all()
    assert (ev.kg[~ev.commercial] <= P_FILL_MAX + 1e-9).all()
    assert (ev.kg[ev.commercial] >= C_FILL_MIN - 1e-9).all()


def test_storage_balance_and_bounds(short_scenario):
    p, sc = short_scenario
    df = run(RBReact(p, S_on=100, S_off=200), p, sc)
    S_prev = np.r_[p.S0, df.S.values[:-1]]
    assert np.allclose(df.S.values, S_prev + df.h.values - df.d.values, atol=1e-9)
    assert (df.S >= p.S_min - 1e-9).all() and (df.S <= p.S_max + 1e-9).all()
    assert (df.d <= df.D + 1e-9).all() and (df.w <= df.W + 1e-9).all()
    assert np.allclose(df.w + df.g, p.k_e * df.h, atol=1e-6)


@pytest.mark.parametrize("cap_period", ["cumulative", "monthly"])
def test_carbon_guard_holds_every_hour(short_scenario, cap_period):
    p0, sc = short_scenario
    p = Params(ratio=1.0, CI_cap=4.0, cap_period=cap_period)
    df = run(RBReact(p, S_on=900, S_off=1000), p, sc)       # aggressive grid buyer
    key = df.month if cap_period == "monthly" else np.zeros(len(df))
    for _, g in df.groupby(key):
        G, Hc = np.cumsum(g.g.values), np.cumsum(g.h.values)
        assert np.all(p.EF * G <= p.CI_cap * Hc + 1e-6)


@pytest.mark.parametrize("cap_period", ["cumulative", "monthly"])
def test_planner_commitment_passes_guard(short_scenario, cap_period):
    """The planner's k=0 carbon row is the guard itself: no commitment is clipped."""
    p0, sc = short_scenario
    p = Params(ratio=1.0, CI_cap=4.0, cap_period=cap_period)
    ctl = MPC(p, sc.W_fc["mean"], sc.D_fc, R=50.0)
    df = run(ctl, p, sc)
    assert (df.g_req - df.g_plan).max() < 1e-6
    assert ctl.sig_used == 0


def test_bounds_are_valid_on_common_objective(short_scenario):
    p, sc = short_scenario
    J = lambda o: float((o["grid_cost"] + p.c_unmet * o["u"]).sum() - p.V_T * (o["S"][-1] - p.S0))
    relaxed, feasible = offline_lp(p, sc), offline_lp_prefix(p, sc)
    Wf, Df = perfect_forecast_matrices(sc)
    for ctl in (MPC(p, Wf, Df, R=0.0), MPC(p, sc.W_fc["mean"], sc.D_fc, R=50.0), RBReact(p)):
        df = run(ctl, p, sc)
        o = dict(grid_cost=df.grid_cost.values, u=df.u.values, S=df.S.values)
        assert J(feasible) <= J(o) + 1e-3
    assert J(relaxed) <= J(feasible) + 1e-3


def test_event_plant_conserves_mass(short_scenario):
    p, sc = short_scenario
    plant = EventPlant(p, sc, sc.meta["events"])
    ctl = MPC(p, sc.W_fc["mean"], sc.D_fc, R=50.0)
    for t in range(len(sc.D)):
        plant.step(t, ctl(t, plant, sc))
    df = plant.results()
    S_prev = np.r_[p.S0, df.S.values[:-1]]
    assert np.allclose(df.S.values, S_prev + df.h.values - df.d.values, atol=1e-8)
    assert abs(plant.fill.sum() - df.d.sum()) < 1e-6
    assert (df.S >= p.S_min - 1e-9).all() and (df.S <= p.S_max + 1e-9).all()


def test_conformal_quantile_coverage():
    rng = np.random.default_rng(0)
    cal = rng.normal(size=(2000, 4)); test = rng.normal(size=(20000, 4))
    for a in (0.3, 0.1, 0.05):
        R = conformal_reserve(cal, a)
        cov = (test <= R).mean(axis=0)
        assert np.all(np.abs(cov - (1 - a)) < 0.02)


@pytest.fixture(scope="module")
def two_month_scenario():
    p = Params(ratio=1.0, CI_cap=4.0, cap_period="monthly")
    sc = build(2021, 0, p)
    return p, _slice(sc, 40 * 24)                          # 1 Nov - 10 Dec: one month boundary


def test_month_boundary_resets_account(two_month_scenario):
    p, sc = two_month_scenario
    df = run(RBReact(p, S_on=900, S_off=1000), p, sc)
    t0 = int(np.nonzero(np.diff(df.month.values))[0][0]) + 1   # first hour of December
    assert df.g.values[t0] == 0.0                            # empty account: the guard allows no import
    for _, g in df.groupby(df.month):
        assert np.all(p.EF * np.cumsum(g.g.values) <= p.CI_cap * np.cumsum(g.h.values) + 1e-6)
    ctl = MPC(p, sc.W_fc["mean"], sc.D_fc, R=50.0)
    d2 = run(ctl, p, sc)
    assert (d2.g_req - d2.g_plan).max() < 1e-6 and ctl.sig_used == 0


@pytest.mark.parametrize("cap_period", ["cumulative", "monthly"])
def test_wind_guard_enforces_eq1_every_hour(short_scenario, cap_period):
    p0, sc = short_scenario
    p = Params(ratio=1.0, CI_cap=4.0, cap_period=cap_period, guard_mode="wind")
    for ctl in (RBReact(p, S_on=900, S_off=1000), MPC(p, sc.W_fc["mean"], sc.D_fc, R=50.0)):
        df = run(ctl, p, sc)
        key = df.month if cap_period == "monthly" else np.zeros(len(df))
        for _, g in df.groupby(key):
            assert np.all(p.EF * np.cumsum(g.g.values) <= p.CI_cap * np.cumsum(g.h.values) + 1e-6)
        J = float(df.grid_cost.sum() + p.c_unmet * df.u.sum() - p.V_T * (df.S.values[-1] - p.S0))
        o = offline_lp_prefix(p, sc)
        Jb = float((o["grid_cost"] + p.c_unmet * o["u"]).sum() - p.V_T * (o["S"][-1] - p.S0))
        assert Jb <= J + 1e-3


def test_min_load_dead_band_and_milp_bound(short_scenario):
    from controllers import offline_milp
    p0, sc = short_scenario
    p = Params(ratio=1.0, CI_cap=4.0, n_mod=3, stack_min=0.2)
    assert abs(p.h_dead - 0.2 * p.h_max / 3) < 1e-12
    o = offline_milp(p, sc, time_limit=60)
    for ctl in (RBReact(p, S_on=100, S_off=200), MPC(p, sc.W_fc["mean"], sc.D_fc, R=50.0, milp=True, H_int=12),
                MPC(p, sc.W_fc["mean"], sc.D_fc, R=50.0)):
        df = run(ctl, p, sc)
        h = df.h.values
        assert not np.any((h > 1e-9) & (h < p.h_dead - 1e-6))   # no production in the dead band
        J = float(df.grid_cost.sum() + p.c_unmet * df.u.sum() - p.V_T * (df.S.values[-1] - p.S0)) / 1e6
        assert o["_J_dual"] <= J + 1e-6


def test_tiebreak_preserves_primary_optimum(short_scenario):
    from controllers import _LP
    p, sc = short_scenario
    t = 100; H = 48
    args = (300.0, sc.W_fc["mean"][t], sc.D_fc[t], sc.price[t:t + H], np.zeros(H), 500.0, 0.0, H)
    lp0, lp1 = _LP(p, H, tie=0.0), _LP(p, H, tie=1.0)
    c0 = lp0.cost(sc.price[t:t + H])
    assert c0 @ lp1.solve(*args) <= c0 @ lp0.solve(*args) + 1.0


def test_conformal_reserve_exact_rank():
    """The reserve is the r-th smallest score, r = ceil((n+1)(1-alpha)); +inf if r > n."""
    s = np.arange(1.0, 10.0)[:, None] * np.array([1.0, 2.0])     # n = 9 scores, two leads
    assert np.allclose(conformal_reserve(s, 0.1), [9.0, 18.0])     # r = ceil(10*0.9) = 9
    assert np.allclose(conformal_reserve(s, 0.2), [8.0, 16.0])     # r = 8
    assert np.allclose(conformal_reserve(s, 0.5), [5.0, 10.0])     # r = 5
    assert np.all(np.isinf(conformal_reserve(s, 0.05)))            # r = 10 > n
    assert np.allclose(conformal_reserve(-s, 0.5), [0.0, 0.0])     # floored at zero


def test_maximum_service_bound_is_lexicographic(short_scenario):
    """The maximum-service bound serves at least as much as the cost-optimal bound,
    keeps at least the cost-optimal final inventory, and costs at least as much."""
    from controllers import _offline
    p, sc = short_scenario
    q = Params(ratio=1.0, CI_cap=1.0)                    # tight budget so that demand goes unmet
    ref = _offline(q, sc, prefix=True)
    ms = _offline(q, sc, prefix=True, obj="maxserv", S_final_min=float(ref["S"][-1]))
    assert ms["u"].sum() <= ref["u"].sum() + 1e-3
    assert ms["S"][-1] >= ref["S"][-1] - 1e-6
    J = lambda o: float((o["g"] * sc.price).sum() + q.c_unmet * o["u"].sum() - q.V_T * (o["S"][-1] - q.S0))
    assert J(ms) >= J(ref) - 1e-6 * abs(J(ref))


def test_split_inventory_bound_respects_total_capacity(short_scenario):
    """Plant tank + station tank + hydrogen in transit never exceed the pooled capacity,
    and splitting the inventory cannot lower the cost-optimal objective."""
    from controllers import offline_split
    p, sc = short_scenario
    q = Params(ratio=1.0, CI_cap=4.0, split_cap=12.5, split_delay=6)
    sp = offline_split(q, sc)
    assert np.all(sp["S"] <= q.S_max + 1e-6)
    pooled = offline_lp_prefix(p, sc)
    J = lambda o, r: float((o["g"] * sc.price).sum() + r.c_unmet * o["u"].sum() - r.V_T * (o["S"][-1] - r.S0))
    assert J(sp, q) >= J(pooled, p) - 1e-6 * abs(J(pooled, p))


def test_tariff_schedules():
    """Base case uses the industrial (Gap) II rates; tariff="eul" switches to industrial (Eul) rates."""
    import pandas as pd
    from system import tou_tariff
    ts = pd.DatetimeIndex(["2025-07-02 14:00", "2025-07-02 03:00", "2025-01-08 10:00"])   # summer peak, night, winter peak
    assert np.allclose(tou_tariff(ts, Params()), [141.6 + 14, 82.3 + 14, 136.0 + 14])
    assert np.allclose(tou_tariff(ts, Params(tariff="eul")), [222.3 + 14, 87.3 + 14, 197.9 + 14])
    with pytest.raises(ValueError):
        tou_tariff(ts, Params(tariff="other"))
