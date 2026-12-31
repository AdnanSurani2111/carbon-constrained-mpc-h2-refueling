"""
Physical / economic system model and the common real-time execution layer.

Plant:  renewable (wind) -> 3.3 MW electrolyzer -> compressor -> HSS -> dispenser
        grid import available to the electrolyzer at the KEPCO TOU tariff,
        limited by a clean-hydrogen carbon-intensity cap accounted cumulatively
        or per calendar month (Params.cap_period).

Execution layer (identical for every controller):
  * the controller commits a grid import g0 [kWh] for hour t;
  * during hour t the electrolyzer absorbs all available renewable power
    within its rating and the free tank volume (renewable energy is free);
  * produced H2 is compressed into the tank (never 'curtailed' after
    production); renewable that cannot be absorbed is curtailed;
  * if the tank is full the committed grid import is reduced first;
  * demand is served from the tank down to S_min; the rest is unmet.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
import pandas as pd


@dataclass
class Params:
    P_el: float = 3300.0          # electrolyzer rating [kW]
    SEC: float = 55.6             # stack + BoP specific consumption [kWh/kg]
    e_comp: float = 2.5           # compression to storage pressure [kWh/kg]
    S_min: float = 50.0           # tank heel [kg]
    S_max: float = 1000.0         # usable tank capacity [kg]
    S0: float = 500.0             # initial inventory [kg]
    ratio: float = 1.2            # renewable-H2 potential / demand (sizing); every
                                  # experiment sets it explicitly (base case 1.0)
    EF: float = 0.4567            # grid emission factor [kgCO2/kWh]: CO2 component of the national factor
                                  # for purchased electricity (GIR 2018, 2014-2016 average), against a CO2e limit
    CI_cap: float = 4.0           # clean-H2 cap [kgCO2e/kgH2]
    c_unmet: float = 20000.0      # value of an unserved kg [KRW/kg]
    tariff_adder: float = 14.0    # energy-proportional surcharges [KRW/kWh]
    tariff_mult: float = 1.0      # sensitivity multiplier on TOU energy charge
    tariff: str = "gap2"          # TOU schedule: "gap2" (industrial (Gap) II, base case) or "eul"
                                  # (industrial (Eul), contracts of 300 kW or more; sensitivity)
    cap_period: str = "cumulative"  # carbon accounting: "cumulative" or "monthly"
    fill_cv: float = 0.35         # coefficient of variation of fill sizes
    h_min_frac: float = 0.0       # electrolyser minimum stable load (fraction of rating);
                                  # execution-layer only (controllers plan without it)
    h_min_mode: str = "idle"      # below minimum load: "idle" (curtail wind) or "topup"
                                  # (add grid up to minimum load if the carbon guard allows)
    V_T: float = 4000.0           # terminal inventory value [KRW/kg] (planning and
                                  # bound-comparable objective)
    guard_mode: str = "conservative"  # carbon guard: "conservative" (same-hour wind
                                  # production ignored) or "wind" (realised same-hour wind
                                  # production counted, i.e. Eq. (1) at every hour)
    split_cap: float = 0.0        # split-inventory bound (sensitivity): transfer capacity from the
                                  # plant tank to the station tank [kg/h]; 0 = pooled inventory
    split_delay: int = 6          # transfer delay [h] in the split-inventory bound
    split_tank: float = 0.0       # if > 0: each split tank holds this much (kg), overriding the derived size
    n_mod: int = 1                # electrolyser modules (equal rating P_el / n_mod)
    stack_min: float = 0.0        # per-module minimum stable load (fraction of module
    topup_wind: bool = False      # min-load sensitivity: also top up wind-only hours whose wind falls in the dead band
                                  # rating), enforced strictly in the plant; planners may
                                  # or may not represent it (MILP vs LP)

    @property
    def k_e(self):                # total electricity per kg [kWh/kg]
        return self.SEC + self.e_comp

    @property
    def h_max(self):              # max production [kg/h]
        return self.P_el / self.SEC

    @property
    def x_max(self):              # max electrical draw incl. compression [kW]
        return self.h_max * self.k_e

    @property
    def h_dead(self):             # production dead band (0, h_dead) [kg/h]: with n_mod
        # modules of minimum load m <= 1/2 the feasible set is {0} U [m h_max/n, h_max]
        if self.stack_min <= 0:
            return 0.0
        assert self.n_mod == 1 or self.stack_min <= 0.5, "union of module ranges not contiguous"
        return self.stack_min * self.h_max / self.n_mod

    @property
    def grid_per_kg(self):        # grid kWh allowed per kg under the cap
        return self.CI_cap / self.EF


# KEPCO industrial (Gap) II high-voltage A, option II energy charges (KRW/kWh),
# tariff schedule effective 2023-05-16.
_TOU = {"summer": (82.3, 108.1, 141.6), "springfall": (82.3, 87.1, 106.3),
        "winter": (89.7, 106.6, 136.0)}
# KEPCO industrial (Eul) high-voltage A, option II energy charges (KRW/kWh), same schedule date and
# time-of-use periods; used in the tariff sensitivity (stages eul*).
_TOU_EUL = {"summer": (87.3, 140.2, 222.3), "springfall": (87.3, 109.8, 140.5),
            "winter": (94.3, 140.4, 197.9)}


def tou_tariff(ts: pd.DatetimeIndex, p: Params) -> np.ndarray:
    if p.tariff not in ("gap2", "eul"):
        raise ValueError(f"unknown tariff {p.tariff!r}")
    m, h, wd = ts.month.values, ts.hour.values, ts.dayofweek.values
    out = np.zeros(len(ts))
    for i in range(len(ts)):
        if m[i] in (6, 7, 8):
            s = "summer"
        elif m[i] in (11, 12, 1, 2):
            s = "winter"
        else:
            s = "springfall"
        off, mid, peak = (_TOU_EUL if p.tariff == "eul" else _TOU)[s]
        hh = h[i]
        if hh >= 22 or hh < 8:
            band = "off"
        elif s == "winter":
            band = "peak" if (9 <= hh < 12 or 16 <= hh < 19) else "mid"
        else:
            band = "peak" if (hh == 11 or 13 <= hh < 18) else "mid"
        if wd[i] == 6:                    # Sunday metered as light-load
            band = "off"
        elif wd[i] == 5 and band == "peak":   # Saturday peak metered as mid
            band = "mid"
        out[i] = {"off": off, "mid": mid, "peak": peak}[band]
    return out * p.tariff_mult + p.tariff_adder


@dataclass
class Scenario:
    """One evaluation scenario: renewable year x demand realization."""
    W: np.ndarray                 # available renewable power [kW] (hourly energy kWh)
    D: np.ndarray                 # hourly demand [kg]
    price: np.ndarray             # KRW/kWh
    ts: pd.DatetimeIndex          # demand calendar (2024-11-01 ...)
    W_fc: dict = field(default_factory=dict)   # forecast matrices (per-unit x C_w)
    D_fc: np.ndarray | None = None
    meta: dict = field(default_factory=dict)


def size_wind(pu_mean: float, D_mean: float, p: Params) -> float:
    """Wind capacity C_w [kW] s.t. mean renewable-H2 potential = ratio * demand
    (potential ignores electrolyzer clipping; clipping is small for C_w < P_el)."""
    return p.ratio * D_mean * p.k_e / pu_mean


class Plant:
    def __init__(self, p: Params, sc: Scenario):
        self.p, self.sc = p, sc
        self.S = p.S0
        self.G_cum = 0.0; self.H_cum = 0.0      # accounting-period totals
        self.month = None
        self.rec = []
        self.on_req = None       # controller's planned on/off state for the hour (min-load cases)

    def budget_state(self, t: int):
        """(H, G) of the accounting period that hour t belongs to, as seen at the
        start of hour t (a new month starts with an empty account)."""
        if self.p.cap_period == "monthly" and self.sc.ts[t].month != self.month:
            return 0.0, 0.0
        return self.H_cum, self.G_cum

    def g_allow(self, t: int) -> float:
        p = self.p
        Hc, Gc = self.budget_state(t)
        if p.guard_mode == "wind":
            # hydrogen from same-hour wind counts (wind is used before grid energy and
            # is not displaced by tank limits, which reduce the grid import first)
            W = self.sc.W[t]; room = p.S_max - self.S + self.sc.D[t]
            Hc = Hc + min(W, p.x_max, p.k_e * max(room, 0.0)) / p.k_e
        return max(0.0, (p.CI_cap * Hc - p.EF * Gc) / (p.EF - p.CI_cap / p.k_e))

    def guard(self, t: int, g0: float) -> float:
        return min(g0, self.g_allow(t))

    def strict_min_load(self, t, W, g0, h, D):
        """Per-module minimum stable load (stack_min > 0): production in the dead band
        (0, h_dead) is not possible.  If a grid import was committed (or on_req is set),
        the plant tops the import up to the minimum load when the carbon guard and the
        tank allow; otherwise the stack idles and the wind is curtailed.  A wind-only plan
        (no committed grid import) is not topped up, because the planner chose not to buy grid
        energy in that hour; topup_wind=True tests the alternative rule."""
        p = self.p; hm = p.h_dead
        if hm <= 0 or h <= 0 or h >= hm - 1e-9:
            return g0, h
        room = p.S_max - self.S + D
        extra = hm * p.k_e - min(W, hm * p.k_e) - g0
        want_on = (g0 > 1e-9) if self.on_req is None else bool(self.on_req)
        if p.topup_wind and W > 1e-9:          # sensitivity: treat a wind shortfall like a grid request
            want_on = True
        if want_on and room >= hm and g0 + max(extra, 0.0) <= self.g_allow(t) + 1e-9:
            return g0 + max(extra, 0.0), hm
        return 0.0, 0.0

    def min_load(self, t, W, g0):
        """Apply the minimum stable load; returns the (possibly topped-up) grid
        import and the production rate target [kg/h]."""
        p = self.p
        h_target = min((g0 + W) / p.k_e, p.h_max)
        hm = p.h_min_frac * p.h_max
        if p.h_min_frac > 0 and h_target < hm:
            extra = hm * p.k_e - W - g0
            if p.h_min_mode == "topup" and g0 + extra <= self.g_allow(t) + 1e-9 \
                    and self.S + hm <= p.S_max:
                g0 += extra; h_target = hm
            else:
                h_target = 0.0                # stack idles, wind curtailed
        return g0, h_target

    def _produce(self, t, W, g0, D):
        p = self.p
        g0, h_target = self.min_load(t, W, g0)
        room = p.S_max - self.S + D           # tank room incl. same-hour dispensing
        h = max(0.0, min(h_target, room))
        return self.strict_min_load(t, W, g0, h, D)

    def _open(self, t):
        p = self.p
        if p.cap_period == "monthly":
            m = self.sc.ts[t].month
            if m != self.month:
                self.month = m; self.G_cum = 0.0; self.H_cum = 0.0

    def step(self, t: int, g_req: float):
        p, W, D = self.p, self.sc.W[t], self.sc.D[t]
        g_req = float(np.clip(g_req, 0.0, p.x_max))
        g0 = self.guard(t, g_req)             # carbon guard (identical for all controllers)
        g0, h = self._produce(t, W, g0, D)
        self._open(t)
        w = min(W, p.k_e * h)
        g = p.k_e * h - w
        avail = self.S + h - p.S_min
        d = min(D, max(0.0, avail))
        u = D - d
        self.S = self.S + h - d
        self.G_cum += g; self.H_cum += h
        self.rec.append((t, W, D, g_req, g0, g, w, W - w, h, d, u, self.S,
                         g * self.sc.price[t]))
        self.on_req = None
        return self.S

    COLS = ["t", "W", "D", "g_req", "g_plan", "g", "w", "curt", "h", "d", "u", "S", "grid_cost"]

    def results(self) -> pd.DataFrame:
        df = pd.DataFrame(self.rec, columns=self.COLS)
        df["month"] = self.sc.ts[df.t.values].month
        return df


class EventPlant(Plant):
    """Same hourly decisions and carbon guard, but within each hour production
    accrues minute by minute and each filling event is served at its arrival
    minute from the inventory available at that moment.  A fill that finds less
    than its size above the heel is served partially (incomplete fill)."""
    def __init__(self, p: Params, sc: Scenario, events: pd.DataFrame):
        super().__init__(p, sc)
        self.ev = events
        hrs = events.hour.values
        self.ptr = np.searchsorted(hrs, np.arange(len(sc.D) + 1))
        self.fill = np.zeros(len(events))          # kg delivered per event
        self.short_min = np.zeros(len(sc.D))       # minutes with an unserved queue

    def step(self, t: int, g_req: float):
        p, W = self.p, self.sc.W[t]
        g_req = float(np.clip(g_req, 0.0, p.x_max))
        g0 = self.guard(t, g_req)
        g0, h_rate = self.min_load(t, W, g0)
        self._open(t)
        a, b = self.ptr[t], self.ptr[t + 1]
        mins = self.ev.minute.values[a:b]; kgs = self.ev.kg.values[a:b]
        S = self.S; h = 0.0; d = 0.0; j = 0; n = b - a
        for m in range(60):
            # production during minute m (limited by free tank volume)
            dh = min(h_rate / 60.0, max(0.0, p.S_max - S))
            S += dh; h += dh
            while j < n and mins[j] < m + 1:
                served = min(kgs[j], max(0.0, S - p.S_min))
                S -= served; d += served; self.fill[a + j] = served
                if served < kgs[j] - 1e-6:
                    self.short_min[t] += 1
                j += 1
        D = kgs.sum()
        w = min(W, p.k_e * h); g = p.k_e * h - w
        self.S = S; self.G_cum += g; self.H_cum += h
        self.rec.append((t, W, D, g_req, g0, g, w, W - w, h, d, D - d, S, g * self.sc.price[t]))
        return S

    def event_metrics(self, skip_hours: int = 0) -> dict:
        ev = self.ev; m = ev.hour.values >= skip_hours
        kg, got, com = ev.kg.values[m], self.fill[m], ev.commercial.values[m]
        inc = got < kg - 1e-6; fail = got < 1e-6
        u = self.results().iloc[skip_hours:]
        sh = (u.u.values > 1e-6).astype(int)
        # shortage episodes = runs of consecutive hours with unserved fills
        runs = np.diff(np.r_[0, sh, 0]); starts = np.where(runs == 1)[0]; ends = np.where(runs == -1)[0]
        dur = ends - starts
        return dict(ev_fills=int(m.sum()), ev_incomplete_pct=100 * inc.mean(),
                    ev_failed_pct=100 * fail.mean(),
                    ev_incomplete_bus_pct=100 * inc[com].mean() if com.any() else float("nan"),
                    ev_incomplete_car_pct=100 * inc[~com].mean() if (~com).any() else float("nan"),
                    ev_mass_DSR=got.sum() / kg.sum(),
                    ev_bus_mass_DSR=got[com].sum() / kg[com].sum(),
                    ev_episodes=int(len(dur)), ev_episode_mean_h=float(dur.mean()) if len(dur) else 0.0,
                    ev_episode_max_h=int(dur.max()) if len(dur) else 0)


def _monthly_ci(df, p):
    g = df.groupby("month")
    return p.EF * g.g.sum() / g.h.sum().clip(lower=1e-9)


def metrics(df: pd.DataFrame, p: Params, skip_hours: int = 0) -> dict:
    x = df.iloc[skip_hours:]
    Dtot = x.D.sum()
    unmet_hours = (x.u > 1e-6).sum()
    out = dict(
        DSR=x.d.sum() / Dtot,
        unmet_kg=x.u.sum(),
        unmet_hours=int(unmet_hours),
        grid_MWh=x.g.sum() / 1e3,
        grid_cost_MKRW=x.grid_cost.sum() / 1e6,
        total_cost_MKRW=(x.grid_cost.sum() + p.c_unmet * x.u.sum()) / 1e6,
        cost_per_kg=(x.grid_cost.sum() + p.c_unmet * x.u.sum()) / max(x.d.sum(), 1e-9),
        curtail_pct=100 * x.curt.sum() / max(x.W.sum(), 1e-9),
        renew_share=100 * x.w.sum() / max((x.w + x.g).sum(), 1e-9),
        # certification accounting period = whole run (incl. warm-up)
        CI=p.EF * df.g.sum() / max(df.h.sum(), 1e-9),
        CI_month_max=float(_monthly_ci(df, p).max()) if "month" in df else float("nan"),
        mean_S=x.S.mean(),
        pct_low=100 * (x.S <= p.S_min + 1e-6).mean(),
        # inventory bookkeeping (scoring-window start and end)
        S_warm=float(df.S.iloc[skip_hours - 1]) if skip_hours > 0 else p.S0,
        S_T=float(df.S.iloc[-1]),
        # bound-comparable objective over the whole run with terminal inventory valued
        J_full_MKRW=(df.grid_cost.sum() + p.c_unmet * df.u.sum() - p.V_T * (df.S.iloc[-1] - p.S0)) / 1e6,
        # scoring-window objective with the inventory change valued at V_T
        J_adj_MKRW=(x.grid_cost.sum() + p.c_unmet * x.u.sum()
                    - p.V_T * (df.S.iloc[-1] - (df.S.iloc[skip_hours - 1] if skip_hours > 0 else p.S0))) / 1e6,
    )
    if "g_req" in df:
        cg = (df.g_req - df.g_plan).values; tg = (df.g_plan - df.g).values
        out.update(clip_carbon_h=int((cg > 1e-3).sum()), clip_carbon_MWh=float(cg.sum() / 1e3),
                   clip_tank_h=int((tg > 1e-3).sum()), clip_tank_MWh=float(np.clip(tg, 0, None).sum() / 1e3),
                   req_h=int((df.g_req > 1e-3).sum()), req_MWh=float(df.g_req.sum() / 1e3))
    return out
