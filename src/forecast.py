"""
Forecasting layer
=================
Wind (per-unit) : multi-horizon (1..48 h) LightGBM models (mean, q10, q90)
                  trained leave-one-window-out on KPX hourly data, against
                  persistence, climatology and an optimal persistence/climatology
                  blend.  No NWP input is used (stated limitation).
Demand          : daily-kg models using only past days (naive, 7-day mean,
                  EWMA, weekday-adjusted EWMA) x an hour-of-day profile that is
                  estimated online from realized hourly demand.
All forecasts are causal: the forecast issued at the start of hour t uses
information up to hour t-1 only.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import lightgbm as lgb

HZ = 48                      # forecast horizon (h)
LAGS = [1, 2, 3, 4, 6, 12, 24]


# ----------------------------------------------------------------------------
# Wind
# ----------------------------------------------------------------------------
def _climatology(pu: pd.Series, exclude: pd.DatetimeIndex | None) -> np.ndarray:
    s = pu if exclude is None else pu.drop(exclude, errors="ignore")
    c = s.groupby([s.index.month, s.index.hour]).mean()
    return c                                    # MultiIndex (month, hour)


def _features(y: np.ndarray, ts: pd.DatetimeIndex, origins: np.ndarray):
    """Rows = (origin t, lead k).  Observed info: y[:t]."""
    rows = []
    for k in range(HZ):
        tgt = origins + k
        f = {f"lag{l}": y[origins - l] for l in LAGS}
        f["mean24"] = np.array([y[t - 24:t].mean() for t in origins])
        f["mean6"] = np.array([y[t - 6:t].mean() for t in origins])
        f["lead"] = np.full(len(origins), k + 1)
        hh = ts[tgt].hour.values
        f["h_sin"], f["h_cos"] = np.sin(2*np.pi*hh/24), np.cos(2*np.pi*hh/24)
        dd = ts[tgt].dayofyear.values
        f["d_sin"], f["d_cos"] = np.sin(2*np.pi*dd/365.25), np.cos(2*np.pi*dd/365.25)
        df = pd.DataFrame(f); df["_t"] = origins; df["_k"] = k
        df["y"] = y[tgt]
        rows.append(df)
    return pd.concat(rows, ignore_index=True)


FEATS = [f"lag{l}" for l in LAGS] + ["mean24", "mean6", "lead",
                                      "h_sin", "h_cos", "d_sin", "d_cos"]


class WindForecaster:
    def __init__(self, pu: pd.Series, eval_start: pd.Timestamp, n_days: int,
                 buffer_days: int = 3, stride: int = 3, seed: int = 0, train_end=None):
        self.pu = pu
        t0 = eval_start - pd.Timedelta(days=buffer_days)
        t1 = eval_start + pd.Timedelta(days=n_days + buffer_days)
        self.excl = pu[t0:t1].index
        if train_end is not None:          # chronological: nothing at or after train_end
            self.excl = self.excl.union(pu[train_end - pd.Timedelta(days=buffer_days):].index)
        y = pu.values; ts = pu.index
        mask = ~ts.isin(self.excl)
        origins = np.arange(48, len(y) - HZ, stride)
        # keep origins whose whole [t-48, t+HZ) window is outside the exclusion
        ok = np.array([mask[t - 48:t + HZ].all() for t in origins])
        tr = _features(y, ts, origins[ok])
        self.clim = _climatology(pu, self.excl)
        cl = self._clim_at(ts[tr._t.values + tr._k.values])
        # optimal persistence/climatology blend weight per lead (training only)
        self.blend_w = np.zeros(HZ)
        for k in range(HZ):
            m = tr._k.values == k
            p, c, t = tr.lag1.values[m], cl[m], tr.y.values[m]
            self.blend_w[k] = np.clip(np.dot(t - c, p - c) / max(np.dot(p - c, p - c), 1e-9), 0, 1)
        tr["clim"] = cl
        tr["base"] = self.blend_w[tr._k.values] * tr.lag1.values + (1 - self.blend_w[tr._k.values]) * cl
        r = tr.y - tr.base                    # LightGBM learns the residual of the blend
        # one model per lead, so that the decay of persistence with lead is captured
        params = dict(n_estimators=200, learning_rate=0.05, num_leaves=15,
                      min_child_samples=50, subsample=0.8, subsample_freq=1,
                      colsample_bytree=0.9, verbose=-1, random_state=seed, n_jobs=2)
        F = [f for f in FEATS if f != "lead"] + ["clim", "base"]
        self.models = {nm: [] for nm in ("mean", "q10", "q90")}
        for k in range(HZ):
            m = tr._k.values == k
            Xk, rk = tr.loc[m, F], r[m]
            self.models["mean"].append(lgb.LGBMRegressor(objective="l2", **params).fit(Xk, rk))
            self.models["q10"].append(lgb.LGBMRegressor(objective="quantile", alpha=0.1, **params).fit(Xk, rk))
            self.models["q90"].append(lgb.LGBMRegressor(objective="quantile", alpha=0.9, **params).fit(Xk, rk))
        self.F = F

    def _clim_at(self, tt: pd.DatetimeIndex) -> np.ndarray:
        return self.clim.reindex(list(zip(tt.month, tt.hour))).values

    def forecast_window(self, start: pd.Timestamp, n_hours: int) -> dict:
        """All forecasts issued at every hour of [start, start+n_hours)."""
        y = self.pu.values; ts = self.pu.index
        i0 = ts.get_loc(start)
        origins = np.arange(i0, i0 + n_hours)
        X = _features(y, ts, origins)        # target may run past the window
        tt = ts[X._t.values + X._k.values]
        X["clim"] = self._clim_at(tt)
        X["base"] = self.blend_w[X._k.values] * X.lag1.values + (1 - self.blend_w[X._k.values]) * X.clim.values
        out = {}
        kk = X._k.values
        for nm, ms in self.models.items():
            pred = np.zeros(len(X))
            for k in range(HZ):
                m = kk == k
                pred[m] = ms[k].predict(X.loc[m, self.F])
            out[nm] = np.clip(X.base.values + pred, 0, 1).reshape(HZ, -1).T
        out["persistence"] = np.repeat(y[origins - 1][:, None], HZ, 1)
        out["climatology"] = X.clim.values.reshape(HZ, -1).T
        out["blend"] = X.base.values.reshape(HZ, -1).T
        out["truth"] = X.y.values.reshape(HZ, -1).T
        out["q10"] = np.minimum(out["q10"], out["mean"])
        out["q90"] = np.maximum(out["q90"], out["mean"])
        return out          # arrays [n_hours, HZ]


# ----------------------------------------------------------------------------
# Demand
# ----------------------------------------------------------------------------
def daily_demand_models(kg: np.ndarray, dow: np.ndarray, alpha: float = 0.15,
                        warm: int = 14) -> dict:
    """For each model returns (level[d], fac[d, 7]) computed from days < d only.
    A forecast issued during day d for target day j >= d is level[d]*fac[d, dow[j]]."""
    n = len(kg)
    res = {}
    for name in ("naive", "mean7", "ewma", "ewma_dow"):
        lev = np.zeros(n); fac = np.ones((n, 7))
        ew = kg[0]; ssum = np.zeros(7); cnt = np.zeros(7)
        for d in range(n):
            if d == 0:
                lev[d] = kg[0]
            elif name == "naive":
                lev[d] = kg[d - 1]
            elif name == "mean7":
                lev[d] = kg[max(0, d - 7):d].mean()
            else:
                lev[d] = ew
                if name == "ewma_dow":
                    fac[d] = np.where(cnt >= 3, ssum / np.maximum(cnt, 1), 1.0)
            # observe day d
            if d >= warm and name == "ewma_dow":
                ssum[dow[d]] += kg[d] / max(ew, 1e-6); cnt[dow[d]] += 1
            ew = kg[d] if d == 0 else alpha * kg[d] + (1 - alpha) * ew
        res[name] = (lev, fac)
    return res


def day_ahead_series(model, dow):
    """1-day-ahead forecast of day d issued at the start of day d."""
    lev, fac = model
    return lev * fac[np.arange(len(lev)), dow]


def hourly_demand_forecast(model, dow: np.ndarray, D_real: np.ndarray,
                           prior_days: float = 7.0) -> np.ndarray:
    """F[t, k] = forecast of demand in hour t+k issued at the start of hour t.
    Hour-of-day profile: empirical share of realized demand on fully observed
    past days, shrunk toward a flat prior (no knowledge of arrival pattern)."""
    lev, fac = model
    n_days = len(lev); T = n_days * 24
    Dd = D_real.reshape(n_days, 24)
    flat = np.full(24, 1 / 24); cum = np.zeros(24); prof = flat.copy()
    F = np.zeros((T, HZ))
    kk = np.arange(HZ)
    for t in range(T):
        d, h = divmod(t, 24)
        if h == 0 and d > 0:
            day = Dd[d - 1]
            if day.sum() > 0:
                cum += day / day.sum()
            prof = (cum + prior_days * flat) / (d + prior_days)
        dk = np.minimum((t + kk) // 24, n_days - 1); hk = (t + kk) % 24
        F[t] = lev[d] * fac[d, dow[dk]] * prof[hk]
    return F
