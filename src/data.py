"""
Data layer
==========
* Hamdeok Green Hydrogen Refueling Station daily sales (kg) and daily fill
  counts by vehicle class (Nov 2024 - Jul 2025, 257 days, 1 missing day).
* KPX hourly Jeju wind / solar generation (2020-2023), used as measured
  hourly renewable *resource shapes* (per-unit of the series' nameplate proxy).
* Event-based stochastic hourly demand: the real daily fill counts and the
  real daily kg are preserved exactly; only the timing and the split of the
  daily kg across fills are sampled.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
H = [f"H{i:02d}" for i in range(24)]

# Mean fill sizes estimated by least squares on the Hamdeok data
# (kg_day ~ a*n_commercial + b*n_passenger; a=12.1, b=2.9, R2=0.70)
FILL_KG = {"c": 12.1, "p": 2.9}
P_FILL_MAX = 6.0          # passenger class definition (<= 6 kg)


# ----------------------------------------------------------------------------
# Hamdeok daily data
# ----------------------------------------------------------------------------
def load_hamdeok() -> pd.DataFrame:
    d = pd.read_excel(DATA / "hamdeok_sales.xlsx")
    d = d.rename(columns={"Sale Date": "date", "H2 Sold (kg)": "kg",
                          "Commercial Vehicles (>6 kg)": "n_c",
                          "Passenger Vehicles (<=6 kg)": "n_p"})
    d["date"] = pd.to_datetime(d["date"])
    d = d.set_index("date")[["kg", "n_c", "n_p"]]
    full = pd.date_range(d.index.min(), d.index.max(), freq="D")
    d = d.reindex(full)
    d["imputed"] = d["kg"].isna()
    d["kg"] = d["kg"].interpolate()
    for c in ("n_c", "n_p"):
        d[c] = d[c].interpolate().round().astype(int)
    # Consistency repair: if the passenger class cannot carry the kg that the
    # commercial count leaves over (passenger fills are <= 6 kg), add the
    # minimum number of commercial fills needed.
    d["n_c_added"] = 0
    for t, r in d.iterrows():
        cap = r.n_c * 40.0 + r.n_p * P_FILL_MAX       # 40 kg ~ bus tank
        if r.kg > cap:
            extra = int(np.ceil((r.kg - cap) / FILL_KG["c"]))
            d.loc[t, "n_c"] += extra; d.loc[t, "n_c_added"] = extra
        if r.n_c == 0 and r.kg > r.n_p * P_FILL_MAX:
            extra = int(np.ceil((r.kg - r.n_p * P_FILL_MAX) / FILL_KG["c"]))
            d.loc[t, "n_c"] = extra; d.loc[t, "n_c_added"] = extra
    d.index.name = "date"
    return d


# ----------------------------------------------------------------------------
# Arrival-time profiles (hour-of-day intensity of fill events)
# ----------------------------------------------------------------------------
def arrival_profile(name: str) -> np.ndarray:
    if name == "bimodal":      # morning and evening peaks
        v = np.array([0.005,0.003,0.002,0.002,0.003,0.005,0.050,0.075,0.080,
                      0.065,0.050,0.045,0.045,0.045,0.050,0.055,0.070,0.080,
                      0.075,0.065,0.050,0.035,0.020,0.010])
    elif name == "uniform":    # flat over 08:00-20:00 opening hours
        v = np.zeros(24); v[8:20] = 1.0
    elif name == "depot":      # bus depot pattern: pre-service + late evening
        v = np.full(24, 0.005)
        v[5:8] = [0.06, 0.12, 0.10]; v[11:14] = 0.05; v[20:24] = [0.10, 0.12, 0.10, 0.06]
    else:
        raise ValueError(name)
    return v / v.sum()


C_FILL_MIN, C_FILL_MAX = 6.01, 40.0   # commercial class (> 6 kg; 40 kg ~ bus tank)
P_FILL_MIN = 0.5                       # smallest passenger top-up [kg]


def _trunc_gamma(rng, mean, cv, lo, hi, n):
    """Gamma(mean, cv) truncated to [lo, hi] by inverse-CDF sampling."""
    from scipy.stats import gamma
    k = 1 / cv**2; th = mean * cv**2
    a, b = gamma.cdf(lo, k, scale=th), gamma.cdf(hi, k, scale=th)
    return gamma.ppf(rng.uniform(a, b, n), k, scale=th)


def _bounded_rescale(x, lo, hi, total, tol=1e-9):
    """Find lam with sum(clip(lam*x, lo, hi)) == total (monotone, bisection).
    Requires sum(lo) <= total <= sum(hi)."""
    if total <= lo.sum() + tol:
        return lo.copy()
    if total >= hi.sum() - tol:
        return hi.copy()
    a, b = 0.0, 1.0
    while np.clip(b * x, lo, hi).sum() < total:
        b *= 2
    for _ in range(200):
        m = 0.5 * (a + b)
        if np.clip(m * x, lo, hi).sum() < total: a = m
        else: b = m
        if b - a < 1e-12 * b: break
    y = np.clip(b * x, lo, hi)
    # distribute the residual (< tol) over interior fills
    free = (y > lo + 1e-9) & (y < hi - 1e-9)
    if free.any():
        y[free] += (total - y.sum()) / free.sum()
    return y


def sample_events(daily: pd.DataFrame, profile: str, seed: int, cv: float = 0.35) -> pd.DataFrame:
    """Discrete filling events preserving, for every day, the measured kg, the
    commercial and passenger fill counts, and the class limits jointly:
    passenger fills in [0.5, 6] kg, commercial fills in (6, 40] kg.
    Sizes are drawn from class-truncated gamma laws and rescaled by a single
    daily factor under the class bounds (bisection), so no fill leaves its class.
    Arrival hours follow the profile; minutes are uniform within the hour."""
    rng = np.random.default_rng(seed)
    v = arrival_profile(profile)
    rows = []
    for k, (_, r) in enumerate(daily.iterrows()):
        nc, npass, kg = int(r.n_c), int(r.n_p), float(r.kg)
        if nc + npass == 0 or kg <= 0:
            continue
        sz = np.r_[_trunc_gamma(rng, FILL_KG["c"], cv, C_FILL_MIN, C_FILL_MAX, nc),
                   _trunc_gamma(rng, FILL_KG["p"], cv, P_FILL_MIN, P_FILL_MAX, npass)]
        lo = np.r_[np.full(nc, C_FILL_MIN), np.full(npass, P_FILL_MIN)]
        hi = np.r_[np.full(nc, C_FILL_MAX), np.full(npass, P_FILL_MAX)]
        sz = _bounded_rescale(sz, lo, hi, kg)
        hrs = rng.choice(24, size=len(sz), p=v)
        mins = rng.uniform(0, 60, len(sz))
        cls = np.r_[np.ones(nc, bool), np.zeros(npass, bool)]
        rows.append(pd.DataFrame(dict(day=k, hour=k * 24 + hrs, minute=mins, kg=sz, commercial=cls)))
    ev = pd.concat(rows, ignore_index=True)
    return ev.sort_values(["hour", "minute"]).reset_index(drop=True)


def events_to_hourly(ev: pd.DataFrame, n_days: int) -> np.ndarray:
    out = np.zeros(n_days * 24)
    np.add.at(out, ev.hour.values, ev.kg.values)
    return out


def sample_hourly_demand(daily: pd.DataFrame, profile: str, seed: int, cv: float = 0.35) -> np.ndarray:
    """Hourly demand (kg/h) from the class-preserving event reconstruction."""
    return events_to_hourly(sample_events(daily, profile, seed, cv), len(daily))


def sample_hourly_demand_v14(daily, profile, seed, cv=0.35):
    """Simpler reconstruction (rescaling after truncation), kept to quantify its class violations."""
    rng = np.random.default_rng(seed)
    v = arrival_profile(profile)
    out = np.zeros(len(daily) * 24); viol = [0, 0, 0, 0]
    for k, (_, r) in enumerate(daily.iterrows()):
        nc, npass, kg = int(r.n_c), int(r.n_p), float(r.kg)
        if nc + npass == 0 or kg <= 0:
            continue
        sz_c = rng.gamma(1 / cv**2, FILL_KG["c"] * cv**2, nc)
        sz_p = np.minimum(rng.gamma(1 / cv**2, FILL_KG["p"] * cv**2, npass), P_FILL_MAX)
        sizes = np.concatenate([sz_c, sz_p]); f = kg / sizes.sum(); sizes *= f
        viol[0] += (sizes[:nc] <= 6).sum(); viol[1] += nc
        viol[2] += (sizes[nc:] > 6).sum(); viol[3] += npass
        hrs = rng.choice(24, size=len(sizes), p=v)
        np.add.at(out, k * 24 + hrs, sizes)
    return out, viol


# ----------------------------------------------------------------------------
# KPX hourly renewable resource
# ----------------------------------------------------------------------------
def load_kpx(kind: str = "wind") -> pd.Series:
    f = DATA / ("kpx_wind.csv" if kind == "wind" else "kpx_solar.csv")
    w = pd.read_csv(f)
    idx = pd.to_datetime(w[["Year", "Month", "Day"]])
    X = w[H].values.astype(float)
    ts = pd.date_range(idx.min(), periods=len(idx) * 24, freq="h")
    s = pd.Series(X.ravel(), index=ts, name=kind)
    # per-unit: nameplate proxy = 99.9th percentile of hourly output
    return (s / np.quantile(s.values, 0.999)).clip(0, 1.0)


def resource_window(pu: pd.Series, start_year: int, n_days: int) -> np.ndarray:
    """Hourly per-unit resource for Nov-1 of start_year onward (n_days)."""
    t0 = pd.Timestamp(f"{start_year}-11-01")
    seg = pu[t0: t0 + pd.Timedelta(days=n_days) - pd.Timedelta(hours=1)]
    assert len(seg) == n_days * 24, (start_year, len(seg))
    return seg.values


RESOURCE_YEARS = [2020, 2021, 2022]   # windows Nov(y) - Jul(y+1)


if __name__ == "__main__":
    d = load_hamdeok()
    print(d.describe().round(2))
    print("imputed:", list(d.index[d.imputed].date), " commercial fills added:",
          d.n_c_added.sum(), "on", (d.n_c_added > 0).sum(), "days")
    pu = load_kpx("wind")
    for y in RESOURCE_YEARS:
        r = resource_window(pu, y, len(d))
        print(y, "wind CF %.3f" % r.mean())
    D = sample_hourly_demand(d, "bimodal", 0)
    print("hourly demand: mean %.2f max %.1f zero-share %.2f, daily err %.2e" %
          (D.mean(), D.max(), (D == 0).mean(),
           np.abs(D.reshape(-1, 24).sum(1) - d.kg.values).max()))
