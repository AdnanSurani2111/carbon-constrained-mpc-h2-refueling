"""Scenario construction with cached forecasts."""
from __future__ import annotations
import numpy as np
import pandas as pd
from data import (load_hamdeok, load_kpx, resource_window, sample_events, events_to_hourly,
                  RESOURCE_YEARS, ROOT)
from forecast import (WindForecaster, daily_demand_models, hourly_demand_forecast)
from system import Params, Scenario, tou_tariff, size_wind

CACHE = ROOT / "outputs" / "cache"; CACHE.mkdir(parents=True, exist_ok=True)
WARM_DAYS = 28                      # demand-model warm-up, excluded from scoring
_daily = None


def daily():
    global _daily
    if _daily is None:
        _daily = load_hamdeok()
    return _daily


CHRONO_END = pd.Timestamp("2022-11-01")   # chronological test: train before the last window


def wind_forecasts(year: int, fc: str = "loyo") -> dict:
    """fc = "loyo": models trained on all data outside the evaluation window (+-3 days);
    fc = "chrono": trained only on data before CHRONO_END (start of the last resource
    year), so no model or climatology uses information from after the held-out window."""
    f = CACHE / (f"wind_fc_{year}.npz" if fc == "loyo" else f"wind_fc_{year}_{fc}.npz")
    if f.exists():
        return dict(np.load(f))
    d = daily(); pu = load_kpx("wind")
    start = pd.Timestamp(f"{year}-11-01")
    wf = WindForecaster(pu, start, len(d), train_end=CHRONO_END if fc == "chrono" else None)
    o = wf.forecast_window(start, len(d) * 24)
    o["pu"] = resource_window(pu, year, len(d))
    np.savez_compressed(f, **o)
    return o


def build(year: int, seed: int, p: Params, profile="bimodal",
          wind_model="mean", demand_model="ewma", wcap="matched", fc="loyo", days=None) -> Scenario:
    """wcap = "matched": contracted wind capacity sized so that the year's own mean
    renewable-H2 potential equals ratio x demand (equal-supply comparison);
    wcap = "fixed": capacity sized on the two OTHER resource-years (training data)
    and kept for the held-out year, as an installed system would be."""
    d = d_full = daily()
    if days is not None:                    # truncated evaluation (e.g. complete months only);
        d = d.iloc[:int(days)]              # contract sizing still uses the full window
    ts = pd.date_range(d.index[0], periods=len(d) * 24, freq="h")
    ev = sample_events(d, profile, seed=1000 * year + seed, cv=p.fill_cv)
    D = events_to_hourly(ev, len(d))
    wf = wind_forecasts(year, fc)
    if wcap == "fixed":
        pu_mean = np.mean([wind_forecasts(y)["pu"].mean() for y in RESOURCE_YEARS if y != year])
    else:
        pu_mean = wf["pu"].mean()
    C_w = size_wind(pu_mean, d_full.kg.mean() / 24, p)
    if days is not None:
        wf = {k: v[:len(d) * 24] for k, v in wf.items()}
    dow = d.index.dayofweek.values
    dm = daily_demand_models(d.kg.values, dow)[demand_model]
    D_fc = hourly_demand_forecast(dm, dow, D)
    sc = Scenario(W=C_w * wf["pu"], D=D, price=tou_tariff(ts, p), ts=ts,
                  W_fc={k: C_w * wf[k] for k in ("mean", "q10", "q90", "blend",
                                                  "persistence", "climatology")},
                  D_fc=D_fc,
                  meta=dict(year=year, seed=seed, profile=profile, C_w=C_w, events=ev,
                            wcap=wcap))
    return sc
