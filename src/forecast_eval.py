"""Forecast evaluation tables + the disaggregation diagnostic."""
from __future__ import annotations
import sys, json
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from data import load_hamdeok, arrival_profile, sample_hourly_demand, RESOURCE_YEARS, ROOT
from experiment import wind_forecasts, WARM_DAYS
from forecast import daily_demand_models, day_ahead_series, hourly_demand_forecast

OUT = ROOT / "outputs"
rmse = lambda a, b: float(np.sqrt(np.mean((a - b) ** 2)))


def wind_table():
    rows = []
    for y in RESOURCE_YEARS:
        o = wind_forecasts(y)
        sl = slice(WARM_DAYS * 24, None)
        for k in (0, 5, 11, 23, 47):
            r = {"year": y, "lead_h": k + 1}
            for m in ("persistence", "climatology", "blend", "mean"):
                r[m] = rmse(o[m][sl, k], o["truth"][sl, k])
            r["cov80"] = float(np.mean((o["truth"][sl, k] >= o["q10"][sl, k]) &
                                       (o["truth"][sl, k] <= o["q90"][sl, k])))
            rows.append(r)
    df = pd.DataFrame(rows)
    g = df.groupby("lead_h").mean(numeric_only=True).drop(columns="year")
    g["skill_vs_pers_%"] = 100 * (1 - g["mean"] / g["persistence"])
    g["skill_vs_blend_%"] = 100 * (1 - g["mean"] / g["blend"])
    return g.round(4)


def demand_table():
    d = load_hamdeok(); kg = d.kg.values; dow = d.index.dayofweek.values
    M = daily_demand_models(kg, dow)
    rows = []
    for nm, m in M.items():
        f = day_ahead_series(m, dow)[WARM_DAYS:]; y = kg[WARM_DAYS:]
        rows.append(dict(model=nm, MAE=np.mean(np.abs(f - y)), RMSE=rmse(f, y),
                         MAPE_median=100 * np.median(np.abs(f - y) / y)))
    daily = pd.DataFrame(rows).round(2)
    # hourly, averaged over 5 realizations (bimodal arrivals), lead 1 and 24
    hr = []
    for s in range(5):
        D = sample_hourly_demand(d, "bimodal", seed=1000 * 2021 + s)
        F = hourly_demand_forecast(M["ewma"], dow, D)
        T = len(D); sl = np.arange(WARM_DAYS * 24, T - 48)
        for k in (0, 23):
            hr.append(dict(seed=s, lead=k + 1, RMSE=rmse(F[sl, k], D[sl + k]),
                           RMSE_pers=rmse(D[sl - 1], D[sl + k]),
                           RMSE_seasonal=rmse(D[sl + k - 24 if k < 24 else sl + k - 48], D[sl + k])))
    hourly = pd.DataFrame(hr).groupby("lead").mean().drop(columns="seed").round(3)
    return daily, hourly


def disaggregation_diagnostic():
    """Shows that profile-based disaggregation makes hourly demand trivially
    predictable: a profile-ratio naive forecaster vs persistence on the
    deterministic series, and the same forecasters on event-based demand."""
    d = load_hamdeok(); v = arrival_profile("bimodal")
    Ddet = np.concatenate([x * v for x in d.kg.values]); N = len(Ddet)
    n0 = int(N * .7) + int(N * .15); h = np.arange(N) % 24
    def prof_naive(D, vv):
        pr = np.empty(N - n0)
        for i, t in enumerate(range(n0, N)):
            pr[i] = D[t - 24] if h[t] == 0 else D[t - 1] * vv[h[t]] / max(vv[h[t] - 1], 1e-9)
        return pr
    out = dict(det_persistence=rmse(Ddet[n0 - 1:N - 1], Ddet[n0:]),
               det_profile_naive=rmse(prof_naive(Ddet, v), Ddet[n0:]),
               prior_GRU_reported=1.492)
    # event-level demand: the 36 scenario realizations (3 resource-years x 12 seeds)
    dow = d.index.dayofweek.values
    M = daily_demand_models(d.kg.values, dow)["ewma"]
    acc = {"event_persistence": [], "event_profile_naive": [], "event_ewma_profile": []}
    for y in RESOURCE_YEARS:
        for sd in range(12):
            De = sample_hourly_demand(d, "bimodal", seed=1000 * y + sd)
            acc["event_persistence"].append(rmse(De[n0 - 1:N - 1], De[n0:]))
            acc["event_profile_naive"].append(rmse(prof_naive(De, v), De[n0:]))
            F = hourly_demand_forecast(M, dow, De)
            acc["event_ewma_profile"].append(rmse(F[n0:, 0], De[n0:]))
    for k, a in acc.items():
        out[k] = float(np.mean(a)); out[k + "_min"] = float(np.min(a)); out[k + "_max"] = float(np.max(a))
    return {k: round(v, 3) for k, v in out.items()}


if __name__ == "__main__":
    w = wind_table(); print(w)
    dd, hh = demand_table(); print(dd); print(hh)
    dg = disaggregation_diagnostic(); print(dg)
    w.to_csv(OUT / "tab_wind_forecast.csv")
    dd.to_csv(OUT / "tab_demand_daily.csv", index=False)
    hh.to_csv(OUT / "tab_demand_hourly.csv")
    (OUT / "disagg_diagnostic.json").write_text(json.dumps(dg, indent=1), newline="\n")
