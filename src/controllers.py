"""
Controllers.  Every controller only decides the grid import g0 for the
current hour; the plant executes it through the common execution layer.

  RB-React   : buy at full rate whenever S < S_on, stop when S >= S_off
  RB-TOU     : buy off-peak when S < S_tou; emergency buy any hour when S < S_on
  MPC        : receding-horizon LP (48 h) on point forecasts, fixed reserve R
  CR-MPC     : MPC with lead-dependent reserve R_k from rolling split-conformal
               quantiles (fixed alpha, no coverage guarantee for these dependent
               scores) of cumulative net-supply forecast error
  RMR-MPC    : period-aware multi-resolution planner, see mr_mpc.py
  PF-MPC     : MPC with perfect forecasts (isolates horizon from forecast error)
  Offline LP : whole-window perfect-information LP (lower bound on cost)
"""
from __future__ import annotations
import os
import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog
try:
    import highspy
except ImportError:          # fall back to scipy.optimize.linprog (same HiGHS solver)
    highspy = None
from system import Params, Plant, Scenario

# penalty on the carbon-row slack sigma (KRW per kgCO2e)
C_SIGMA = float(os.environ.get("H2_CSIG", 1e5))

HZ = 48


# ----------------------------------------------------------------------------
# Rule-based
# ----------------------------------------------------------------------------
class RBReact:
    name = "RB-React"
    def __init__(self, p, S_on=150.0, S_off=300.0):
        self.p, self.S_on, self.S_off, self.on = p, S_on, S_off, False
    def __call__(self, t, plant, sc):
        S = plant.S
        if S < self.S_on: self.on = True
        if S >= self.S_off: self.on = False
        return self.p.x_max if self.on else 0.0


class RBTOU:
    name = "RB-TOU"
    def __init__(self, p, S_on=100.0, S_tou=400.0):
        self.p, self.S_on, self.S_tou = p, S_on, S_tou
    def __call__(self, t, plant, sc):
        S, hr = plant.S, sc.ts[t].hour
        offpeak = sc.price[t] <= np.min(sc.price) + 1e-9 or hr >= 22 or hr < 8
        if S < self.S_on: return self.p.x_max
        if offpeak and S < self.S_tou: return self.p.x_max
        return 0.0


# ----------------------------------------------------------------------------
# LP-MPC
# ----------------------------------------------------------------------------
class _LP:
    """min  sum pi g + cu u + cs s + csig sig - VT S_end - eps w
       s.t. w + g - ke h = 0 ; d + u = Dhat ; S_k - S_{k-1} - h + d = 0
            S_k + s_k >= Smin + R_k
            carbon, at EVERY horizon prefix k and mirroring the plant guard:
              EF (Gp + sum_{j<=k} g_j) <= CI (Hp + sum_{j<k} h_j + g_k / ke) + sig
            where the sums run over the accounting period of step k: with monthly
            accounting the steps after a month boundary m start an empty account
            (Hp = Gp = 0).  g = 0 is always feasible, so sig is only a numerical
            safeguard; its use is logged."""
    def __init__(self, p: Params, H: int, c_res=1500.0, V_T=None, eps=1e-3, tie=1.0, milp=False, H_int=None,
                 lam=0.0):
        self.p, self.H, self.tie = p, H, tie
        self.lam = lam            # optional value of the carbon budget [KRW/kgCO2e] (diagnostic)
        self.H_int = H if H_int is None else H_int   # leads with integer on/off (rest relaxed)
        self.c_res, self.V_T, self.eps = c_res, (p.V_T if V_T is None else V_T), eps
        # milp: represent the module minimum stable load with on/off binaries z_k,
        #   h_dead z_k <= h_k <= h_max z_k
        self.milp = bool(milp) and p.h_dead > 0
        n = 7 * H + 1 + (H if self.milp else 0)
        iw, ig, ih, id_, iu, iS, is_ = (np.arange(H) * 7 + j for j in range(7))
        self.idx = dict(w=iw, g=ig, h=ih, d=id_, u=iu, S=iS, s=is_, sig=7 * H)
        if self.milp:
            self.idx["z"] = 7 * H + 1 + np.arange(H)
        r, c, v = [], [], []
        row = 0
        for k in range(H):                     # energy balance
            r += [row]*3; c += [iw[k], ig[k], ih[k]]; v += [1, 1, -p.k_e]; row += 1
        for k in range(H):                     # demand split
            r += [row]*2; c += [id_[k], iu[k]]; v += [1, 1]; row += 1
        for k in range(H):                     # storage dynamics
            r += [row, row, row]; c += [iS[k], ih[k], id_[k]]; v += [1, -1, 1]
            if k > 0: r.append(row); c.append(iS[k-1]); v.append(-1)
            row += 1
        self.Aeq = sp.csr_matrix((v, (r, c)), shape=(row, n))
        self.n = n
        self._aub = {}

    def aub(self, m: int):
        """Inequality matrix for a month boundary at horizon step m (m = H: none)."""
        if m in self._aub:
            return self._aub[m]
        p, H, I = self.p, self.H, self.idx
        r, c, v = [], [], []
        for k in range(H):                     # reserve
            r += [k, k]; c += [I["S"][k], I["s"][k]]; v += [-1, -1]
        wind = p.guard_mode == "wind"
        for k in range(H):                     # carbon prefix rows
            row = H + k
            j0 = 0 if k < m else m
            for j in range(j0, k + 1):
                if wind:                       # Eq. (1) at every prefix (same-hour wind counted)
                    r += [row, row]; c += [I["g"][j], I["h"][j]]; v += [p.EF, -p.CI_cap]
                else:                          # guard-identical (same-hour wind ignored)
                    r.append(row); c.append(I["g"][j]); v.append(p.EF - (p.CI_cap / p.k_e if j == k else 0.0))
                    if j < k:
                        r.append(row); c.append(I["h"][j]); v.append(-p.CI_cap)
            r.append(row); c.append(I["sig"]); v.append(-1)
        nrow = 2 * H
        if self.milp:                          # min load: -h + hd z <= 0 ; h - hmax z <= 0
            for k in range(H):
                r += [nrow, nrow]; c += [I["h"][k], I["z"][k]]; v += [-1.0, p.h_dead]; nrow += 1
                r += [nrow, nrow]; c += [I["h"][k], I["z"][k]]; v += [1.0, -p.h_max]; nrow += 1
        A = sp.csr_matrix((v, (r, c)), shape=(nrow, self.n))
        self._aub[m] = A
        return A

    def bub(self, R, Hp, Gp, m):
        p, H = self.p, self.H
        bc = np.where(np.arange(H) < m, p.CI_cap * Hp - p.EF * Gp, 0.0)
        return np.r_[-(p.S_min + R), bc, np.zeros(2 * H if self.milp else 0)]

    def cost(self, price):
        p, I = self.p, self.idx
        cvec = np.zeros(self.n)
        # tie-break between equal-price hours (1e-3 KRW/kWh per lead step): tie=+1 defers
        # purchases (base case), tie=-1 advances them; the committed first-hour action
        # then does not depend on the solver path
        cvec[I["g"]] = price - self.tie * 1e-3 * np.arange(self.H); cvec[I["u"]] = p.c_unmet; cvec[I["s"]] = self.c_res
        cvec[I["sig"]] = C_SIGMA; cvec[I["S"][-1]] -= self.V_T; cvec[I["w"]] = -self.eps
        if self.lam:
            cvec[I["g"]] += self.lam * p.EF; cvec[I["h"]] -= self.lam * p.CI_cap
        if getattr(self, "me_step", None) is not None:     # value of inventory carried into a new month
            cvec[I["S"][self.me_step]] -= self.me_val
        return cvec

    def bounds(self, W_hat):
        p, I = self.p, self.idx
        lb = np.zeros(self.n); ub = np.full(self.n, np.inf)
        ub[I["w"]] = W_hat; ub[I["g"]] = p.x_max; ub[I["h"]] = p.h_max
        lb[I["S"]] = p.S_min; ub[I["S"]] = p.S_max
        if self.milp:
            ub[I["z"]] = 1.0
        return lb, ub

    def _highs(self, m):
        """Persistent HiGHS model per boundary position (same matrix; costs, bounds
        and right-hand sides are updated in place, so the simplex warm-starts)."""
        if not hasattr(self, "_hs"):
            self._hs = {}
        if m in self._hs:
            return self._hs[m]
        A = sp.vstack([self.Aeq, self.aub(m)], format="csc")
        lp = highspy.HighsLp()
        lp.num_col_, lp.num_row_ = self.n, A.shape[0]
        lp.col_cost_ = np.zeros(self.n)
        lb, ub = self.bounds(np.zeros(self.H))
        lp.col_lower_, lp.col_upper_ = lb, np.where(np.isinf(ub), highspy.kHighsInf, ub)
        lp.row_lower_ = np.zeros(A.shape[0]); lp.row_upper_ = np.zeros(A.shape[0])
        lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
        lp.a_matrix_.start_ = A.indptr; lp.a_matrix_.index_ = A.indices; lp.a_matrix_.value_ = A.data
        h = highspy.Highs(); h.setOptionValue("output_flag", False)
        if self.milp:
            iv = [highspy.HighsVarType.kContinuous] * self.n
            for j in self.idx["z"][:self.H_int]:
                iv[j] = highspy.HighsVarType.kInteger
            lp.integrality_ = iv
            h.setOptionValue("mip_rel_gap", 1e-4)
            h.setOptionValue("time_limit", 5.0)
        h.passModel(lp)
        self._hs[m] = h
        return h

    def solve(self, S0, W_hat, D_hat, price, R, Hp, Gp, m=None):
        H = self.H
        m = H if m is None else m
        beq = np.concatenate([np.zeros(H), D_hat, np.r_[S0, np.zeros(H - 1)]])
        bub = self.bub(R, Hp, Gp, m)
        if highspy is None:
            if self.milp:
                raise RuntimeError("MILP planner requires highspy")
            lb, ub = self.bounds(W_hat)
            res = linprog(self.cost(price), A_ub=self.aub(m), b_ub=bub,
                          A_eq=self.Aeq, b_eq=beq, bounds=np.c_[lb, ub], method="highs")
            if res.status != 0:
                raise RuntimeError(res.message)
            return res.x
        h = self._highs(m)
        n, nr = self.n, len(beq) + len(bub)
        h.changeColsCost(n, np.arange(n, dtype=np.int32), self.cost(price))
        iw = self.idx["w"].astype(np.int32)
        h.changeColsBounds(len(iw), iw, np.zeros(len(iw)), np.asarray(W_hat, float))
        lo = np.r_[beq, np.full(len(bub), -highspy.kHighsInf)]; up = np.r_[beq, bub]
        h.changeRowsBounds(nr, np.arange(nr, dtype=np.int32), lo, up)
        h.run()
        st = h.getModelStatus()
        self.last_timelimit = False
        if self.milp and st == highspy.HighsModelStatus.kTimeLimit and h.getInfo().primal_solution_status == 2:
            self.last_timelimit = True
            return np.asarray(h.getSolution().col_value)     # incumbent at the time limit
        if st != highspy.HighsModelStatus.kOptimal:
            h.clearSolver()
            h.run()
            if h.getModelStatus() != highspy.HighsModelStatus.kOptimal:
                raise RuntimeError(str(h.getModelStatus()))
        return np.asarray(h.getSolution().col_value)


def month_boundary(sc, t, H):
    """First horizon step whose calendar month differs from hour t's (H if none)."""
    mo = sc.ts.month.values
    seg = mo[t:t + H]
    k = np.nonzero(seg != mo[t])[0]
    return int(k[0]) if len(k) else H


class MPC:
    def __init__(self, p: Params, W_fc: np.ndarray, D_fc: np.ndarray,
                 R: np.ndarray | float = 0.0, name="MPC", H=HZ, keep_plans=False, me_val=0.0, **lpkw):
        self.p, self.W_fc, self.D_fc, self.H = p, W_fc, D_fc, H
        # month-aware layer (monthly accounting): inventory held at the last hour of a month is
        # worth me_val [KRW/kg] extra, because the next month starts with an empty carbon
        # account; budget that would expire is thereby turned into stored hydrogen.  Causal,
        # and tuned on the training years like any other setting.
        self.me_val = float(me_val)
        self.R = np.broadcast_to(np.asarray(R, float), (H,)).copy() if np.ndim(R) <= 1 else R
        self.lp = _LP(p, H, **lpkw)
        self.name = name
        self.solve_times = []; self.n_fail = 0; self.sig_used = 0
        self.keep_plans = keep_plans; self.plans = {}

    def reserve(self, t):
        return self.R if self.R.ndim == 1 else self.R[t]

    def _inputs(self, t, sc):
        T = len(sc.D); H = min(self.H, T - t)
        if H < self.H:                 # end of window: pad forecasts
            pad = lambda a: np.r_[a[:H], np.repeat(a[H-1:H], self.H - H)]
        else:
            pad = lambda a: a[:self.H]
        pr = sc.price[t:t + self.H]
        pr = np.r_[pr, np.repeat(pr[-1:], self.H - len(pr))]
        m = month_boundary(sc, t, self.H) if self.p.cap_period == "monthly" else self.H
        return pad(self.W_fc[t]), pad(self.D_fc[t]), pr, m

    def __call__(self, t, plant, sc):
        import time as _time
        Wh, Dh, pr, m = self._inputs(t, sc)
        Hp, Gp = plant.budget_state(t)
        if self.me_val:
            mb = month_boundary(sc, t, self.H)
            self.lp.me_step = mb - 1 if 0 < mb < self.H else None
            self.lp.me_val = self.me_val
        t0 = _time.perf_counter()
        try:
            x = self.lp.solve(plant.S, Wh, Dh, pr, self.reserve(t), Hp, Gp, m)
        except RuntimeError:
            self.n_fail += 1                    # fall back to no grid purchase
            self.solve_times.append(_time.perf_counter() - t0)
            return 0.0
        self.solve_times.append(_time.perf_counter() - t0)
        I = self.lp.idx
        if x[I["sig"]] > 1e-6:
            self.sig_used += 1
            self.sig_tl = getattr(self, "sig_tl", 0) + int(getattr(self.lp, "last_timelimit", False))
        self.n_tl = getattr(self, "n_tl", 0) + int(getattr(self.lp, "last_timelimit", False))
        self.sig_max = max(getattr(self, "sig_max", 0.0), float(x[I["sig"]]))
        if self.keep_plans:
            self.plans[t] = (x[I["g"]].copy(), x[I["S"]].copy())
        self.last = x
        return x[I["g"][0]]



class PersistentLP:
    """HiGHS model with a fixed constraint matrix whose costs, column bounds and
    row bounds are updated in place between solves (warm-started simplex)."""
    def __init__(self, Aeq, Aub):
        A = sp.vstack([Aeq, Aub], format="csc")
        self.neq, self.nub, self.n = Aeq.shape[0], Aub.shape[0], A.shape[1]
        lp = highspy.HighsLp()
        lp.num_col_, lp.num_row_ = self.n, A.shape[0]
        lp.col_cost_ = np.zeros(self.n)
        lp.col_lower_ = np.zeros(self.n); lp.col_upper_ = np.zeros(self.n)
        lp.row_lower_ = np.zeros(A.shape[0]); lp.row_upper_ = np.zeros(A.shape[0])
        lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
        lp.a_matrix_.start_ = A.indptr; lp.a_matrix_.index_ = A.indices; lp.a_matrix_.value_ = A.data
        self.h = highspy.Highs(); self.h.setOptionValue("output_flag", False)
        self.h.passModel(lp)
        self.ic = np.arange(self.n, dtype=np.int32)
        self.ir = np.arange(A.shape[0], dtype=np.int32)

    def solve(self, c, lb, ub, beq, bub):
        h, inf = self.h, highspy.kHighsInf
        h.changeColsCost(self.n, self.ic, c)
        h.changeColsBounds(self.n, self.ic, lb, np.where(np.isinf(ub), inf, ub))
        h.changeRowsBounds(len(self.ir), self.ir, np.r_[beq, np.full(self.nub, -inf)], np.r_[beq, bub])
        h.run()
        if h.getModelStatus() != highspy.HighsModelStatus.kOptimal:
            h.clearSolver(); h.run()
            if h.getModelStatus() != highspy.HighsModelStatus.kOptimal:
                return None
        return np.asarray(h.getSolution().col_value)


class ScenarioMPC:
    """Two-stage scenario MPC.  Scenarios = point forecast + jointly sampled
    *historical* forecast-error trajectories (wind and demand errors from the
    same past issue time, preserving their temporal correlation).  Only error
    trajectories whose horizon is fully realized (issue time <= t-H) are used,
    so the controller is causal.  Non-anticipativity: the grid import of the
    current hour is shared by all scenarios; later hours are recourse."""
    def __init__(self, p: Params, W_fc, D_fc, W, D, n_scen=10, window=24*28,
                 warm=24*7, H=HZ, seed=0, name="SMPC", **lpkw):
        self.p, self.W_fc, self.D_fc, self.H, self.N = p, W_fc, D_fc, H, n_scen
        Wt, Dt = perfect_forecast_matrices(Scenario(W=W, D=D, price=None, ts=None), H)
        self.eW = Wt - W_fc[:, :H]; self.eD = Dt - D_fc[:, :H]
        self.window, self.warm = window, warm
        self.rng = np.random.default_rng(seed)
        self.name = name
        self.solve_times = []; self.n_fail = 0
        base = _LP(p, H, **lpkw); self.base = base
        N, n = n_scen, base.n
        self.Aeq0 = sp.block_diag([base.Aeq] * N, format="csr")
        self._aubN = {}
        ig0 = base.idx["g"][0]
        rows = [];
        for s_ in range(1, N):
            r = sp.csr_matrix(([1.0, -1.0], ([0, 0], [ig0, s_ * n + ig0])), shape=(1, N * n))
            rows.append(r)
        self.Aeq = sp.vstack([self.Aeq0] + rows, format="csr") if rows else self.Aeq0
        self.n = N * n

    def _scen(self, t):
        hi = t - self.H
        if hi < self.warm:
            return np.zeros((self.N, self.H)), np.zeros((self.N, self.H))
        lo = max(0, hi - self.window)
        pick = self.rng.integers(lo, hi, self.N)
        return self.eW[pick], self.eD[pick]

    def __call__(self, t, plant, sc):
        p, H, N, b = self.p, self.H, self.N, self.base
        def pad(a):
            a = a[:H]
            return np.r_[a, np.repeat(a[-1:], H - len(a))] if len(a) < H else a
        Wh, Dh = pad(self.W_fc[t]), pad(self.D_fc[t])
        pr = pad(sc.price[t:t + H])
        eW, eD = self._scen(t)
        I = b.idx
        m = month_boundary(sc, t, H) if p.cap_period == "monthly" else H
        if m not in self._aubN:
            self._aubN[m] = sp.block_diag([b.aub(m)] * N, format="csr")
        Hp, Gp = plant.budget_state(t)
        c = []; beq = []; bub = []; lbs = []; ubs = []
        for s_ in range(N):
            W_s = np.clip(Wh + eW[s_], 0, None); D_s = np.clip(Dh + eD[s_], 0, None)
            c.append(b.cost(pr) / N)
            beq.append(np.concatenate([np.zeros(H), D_s, np.r_[plant.S, np.zeros(H - 1)]]))
            bub.append(b.bub(np.zeros(H), Hp, Gp, m))
            lb, ub = b.bounds(W_s)
            lbs.append(lb); ubs.append(ub)
        beq = np.concatenate(beq + [np.zeros(N - 1)])
        import time as _time
        t0 = _time.perf_counter()
        if highspy is not None:
            if not hasattr(self, "_pl"): self._pl = {}
            if m not in self._pl: self._pl[m] = PersistentLP(self.Aeq, self._aubN[m])
            x = self._pl[m].solve(np.concatenate(c), np.concatenate(lbs), np.concatenate(ubs),
                                  beq, np.concatenate(bub))
        else:
            res = linprog(np.concatenate(c), A_ub=self._aubN[m], b_ub=np.concatenate(bub),
                          A_eq=self.Aeq, b_eq=beq,
                          bounds=np.c_[np.concatenate(lbs), np.concatenate(ubs)], method="highs")
            x = res.x if res.status == 0 else None
        self.solve_times.append(_time.perf_counter() - t0)
        if x is None:
            self.n_fail += 1
            return 0.0
        return x[I["g"][0]]


def perfect_forecast_matrices(sc: Scenario, H=HZ):
    T = len(sc.D)
    Wp = np.r_[sc.W, np.repeat(sc.W[-1:], H)]; Dp = np.r_[sc.D, np.repeat(sc.D[-1:], H)]
    Wf = np.lib.stride_tricks.sliding_window_view(Wp, H)[:T]
    Df = np.lib.stride_tricks.sliding_window_view(Dp, H)[:T]
    return Wf.copy(), Df.copy()


# ----------------------------------------------------------------------------
# Conformal reserve
# ----------------------------------------------------------------------------
def net_error_scores(W_fc, D_fc, W, D, p: Params, H=HZ):
    """Score[t, k] = cumulative shortfall over leads 0..k of
       (realized demand - forecast demand) + (forecast H2 potential - realized),
       in kg.  Positive = the forecast was optimistic."""
    Wtrue, Dtrue = perfect_forecast_matrices(Scenario(W=W, D=D, price=None, ts=None), H)
    pot = lambda X: np.minimum(X, p.x_max) / p.k_e
    e = (Dtrue - D_fc[:, :H]) + (pot(W_fc[:, :H]) - pot(Wtrue))
    return np.cumsum(e, axis=1)


def conformal_reserve(scores_cal: np.ndarray, alpha: float) -> np.ndarray:
    """Split-conformal reserve per lead: the r-th smallest of the n calibration scores,
    r = ceil((n + 1)(1 - alpha)), floored at 0.  If r > n the conformal quantile is
    +infinity (in practice the reserve cap applies)."""
    n = scores_cal.shape[0]
    r = int(np.ceil((n + 1) * (1 - alpha) - 1e-12))
    if r > n:
        return np.full(scores_cal.shape[1:], np.inf)
    return np.maximum(np.sort(scores_cal, axis=0)[r - 1], 0.0)


def online_conformal_reserve(scores: np.ndarray, alpha: float, warm: int,
                             window: int = 24 * 28, H=HZ, cap: float | None = None,
                             tau: int | None = None):
    """Causal rolling split-conformal reserve.  At hour t only scores whose
    whole horizon has been realized are used (issue times tau < t-H, i.e. the
    slice scores[t-H-window : t-H]).  Returns R[t, k].  Before calibration starts
    (t - H < warm) the reserve is zero.  Refreshed once a day (t = 1 mod 24)."""
    T = scores.shape[0]
    R = np.zeros((T, H))
    last = None
    for t in range(T):
        hi = t - H
        if hi >= warm:
            lo = max(0, hi - window)
            if (t - 1) % 24 == 0 or last is None:      # refresh daily
                last = conformal_reserve(scores[lo:hi], alpha)
        R[t] = last if last is not None else 0.0
    if tau is not None and tau < H:
        # recourse horizon: errors beyond tau hours are corrected by re-planning,
        # so the reserve saturates at the tau-hour cumulative-error quantile
        R[:, tau:] = R[:, tau - 1:tau]
    if cap is not None:
        R = np.minimum(R, cap)
    return R


# ----------------------------------------------------------------------------
# Offline perfect-information bounds
# ----------------------------------------------------------------------------
# Both bounds minimise the bound-comparable objective used for every controller:
#   J = sum_t (pi_t g_t + c_u u_t) - V_T (S_T - S_0)
# over the WHOLE run (warm-up included) from the same initial inventory S_0 and
# empty carbon account.  Every executed controller trajectory is feasible for
# the prefix bound (same physics, guard-identical carbon rows), so J_prefix is a
# lower bound on each controller's J; the relaxed bound only enforces the
# accounting-period totals and is lower still.

def _periods(p, sc):
    T = len(sc.D)
    if p.cap_period != "monthly":
        return [np.arange(T)]
    mo = sc.ts.month.values
    cut = np.r_[0, np.nonzero(np.diff(mo))[0] + 1, T]
    return [np.arange(cut[i], cut[i + 1]) for i in range(len(cut) - 1)]


def _objective(p, sc, n, ig, iu, iw, iS_end):
    """The bound-comparable objective J: grid cost + unmet penalty - V_T x final inventory
    (iS_end: indices whose sum is the final inventory)."""
    cv = np.zeros(n)
    cv[ig] = sc.price; cv[iu] = p.c_unmet; cv[iw] = -1e-3
    for i in np.atleast_1d(iS_end):
        cv[i] -= p.V_T
    return cv


SERV_TOL = 1e-6          # relative tolerance on the maximum served quantity (lexicographic solve)


def _solve_bound(cv, Aub, bub, Aeq, beq, lb, ub, obj, iu_score, iS_end, S_final_min=None):
    """obj = 'cost': minimise J.  obj = 'maxserv': lexicographic solve -- (1) minimise unmet
    demand in the scoring window, (2) minimise J subject to unmet <= u*(1+SERV_TOL)+1e-3 kg.
    In both stages the final inventory (sum over iS_end) must be at least S_final_min, so
    service cannot be raised by draining the initial stock.  Returns (x, u_star)."""
    n = len(cv)
    rows, rhs = [], []
    if Aub is not None:
        rows.append(Aub); rhs.append(bub)
    if S_final_min is not None:
        r = sp.csr_matrix((-np.ones(len(iS_end)), (np.zeros(len(iS_end), int), np.asarray(iS_end))), shape=(1, n))
        rows.append(r); rhs.append(np.array([-float(S_final_min)]))
    A = sp.vstack(rows, format="csr") if rows else None
    b = np.concatenate(rhs) if rhs else None
    bnds = np.c_[lb, ub]
    if obj == "cost":
        res = linprog(cv, A_ub=A, b_ub=b, A_eq=Aeq, b_eq=beq, bounds=bnds, method="highs")
        if res.status != 0:
            raise RuntimeError(res.message)
        return res.x, None
    c1 = np.zeros(n); c1[iu_score] = 1.0
    r1 = linprog(c1, A_ub=A, b_ub=b, A_eq=Aeq, b_eq=beq, bounds=bnds, method="highs")
    if r1.status != 0:
        raise RuntimeError(r1.message)
    u_star = float(r1.fun)
    ru = sp.csr_matrix((np.ones(len(iu_score)), (np.zeros(len(iu_score), int), np.asarray(iu_score))), shape=(1, n))
    A2 = sp.vstack([A, ru], format="csr") if A is not None else ru
    b2 = np.r_[b if b is not None else [], u_star * (1 + SERV_TOL) + 1e-3]
    r2 = linprog(cv, A_ub=A2, b_ub=b2, A_eq=Aeq, b_eq=beq, bounds=bnds, method="highs")
    if r2.status != 0:
        raise RuntimeError(r2.message)
    return r2.x, u_star


def _offline(p: Params, sc: Scenario, prefix: bool, milp: bool = False, time_limit=600.0, obj="cost",
             S_final_min=None, skip=0):
    T = len(sc.D); nv = 7          # w g h d u S C
    n = nv * T
    milp = milp and p.h_dead > 0
    iw, ig, ih, id_, iu, iS, iC = (np.arange(T) * nv + j for j in range(nv))
    per = _periods(p, sc)
    start = np.zeros(T, bool); start[[q[0] for q in per]] = True
    r, c, v = [], [], []; b = []; row = 0
    for t in range(T):
        r += [row]*3; c += [iw[t], ig[t], ih[t]]; v += [1, 1, -p.k_e]; b.append(0); row += 1
        r += [row]*2; c += [id_[t], iu[t]]; v += [1, 1]; b.append(sc.D[t]); row += 1
        r += [row]*3; c += [iS[t], ih[t], id_[t]]; v += [1, -1, 1]
        if t > 0: r.append(row); c.append(iS[t-1]); v.append(-1); b.append(0)
        else: b.append(p.S0)
        row += 1
        # carbon state C_t = C_{t-1} + EF g_t - CI h_t   (reset at period start)
        r += [row]*3; c += [iC[t], ig[t], ih[t]]; v += [1, -p.EF, p.CI_cap]
        if not start[t]: r.append(row); c.append(iC[t-1]); v.append(-1)
        b.append(0); row += 1
    Aeq = sp.csr_matrix((v, (r, c)), shape=(row, n))
    lb = np.zeros(n); ub = np.full(n, np.inf)
    ub[iw] = sc.W; ub[ig] = p.x_max; ub[ih] = p.h_max
    lb[iS] = p.S_min; ub[iS] = p.S_max; lb[iC] = -np.inf
    if prefix and p.guard_mode == "wind":
        # Eq. (1) at every hour: C_t <= 0 (same-hour production counted)
        ub[iC] = 0.0
        Aub, bub = None, None
    elif prefix:
        # guard-identical rows: C_{t-1} + (EF - CI/ke) g_t <= 0
        r, c, v = [], [], []
        for t in range(T):
            r.append(t); c.append(ig[t]); v.append(p.EF - p.CI_cap / p.k_e)
            if not start[t]: r.append(t); c.append(iC[t-1]); v.append(1.0)
        Aub = sp.csr_matrix((v, (r, c)), shape=(T, n)); bub = np.zeros(T)
        ub[iC] = 0.0
    else:
        ends = [q[-1] for q in per]
        ub[iC[ends]] = 0.0                     # period totals only
        Aub, bub = None, None
    cv = _objective(p, sc, n, ig, iu, iw, iS[-1])
    if milp:
        return _offline_milp(p, sc, cv, Aeq, np.array(b), Aub, bub, lb, ub, T, nv,
                             (ig, ih, id_, iu, iw, iS), time_limit)
    x, u_star = _solve_bound(cv, Aub, bub, Aeq, np.array(b), lb, ub, obj, iu[skip:], [iS[-1]], S_final_min)
    g, h, d, u, w, S = (x[k] for k in (ig, ih, id_, iu, iw, iS))
    return dict(g=g, h=h, d=d, u=u, w=w, S=S, curt=sc.W - w, grid_cost=g * sc.price)


def _offline_milp(p, sc, cv, Aeq, beq, Aub, bub, lb, ub, T, nv, ix, time_limit):
    """Offline bound with the module minimum load (binaries z_t).  HiGHS returns the
    MIP dual bound, which is a valid lower bound on J even if the time limit stops
    the search before optimality; it is stored as J_dual (M KRW, whole run)."""
    ig, ih, id_, iu, iw, iS = ix
    n0 = nv * T; n = n0 + T; iz = n0 + np.arange(T)
    rows = [sp.hstack([Aeq, sp.csr_matrix((Aeq.shape[0], T))])]
    lo = [beq]; up = [beq]
    if Aub is not None:
        rows.append(sp.hstack([Aub, sp.csr_matrix((Aub.shape[0], T))]))
        lo.append(np.full(len(bub), -np.inf)); up.append(bub)
    r = np.r_[np.arange(T), np.arange(T), T + np.arange(T), T + np.arange(T)]
    c = np.r_[ih, iz, ih, iz]
    v = np.r_[-np.ones(T), np.full(T, p.h_dead), np.ones(T), np.full(T, -p.h_max)]
    rows.append(sp.csr_matrix((v, (r, c)), shape=(2 * T, n)))
    lo.append(np.full(2 * T, -np.inf)); up.append(np.zeros(2 * T))
    A = sp.vstack(rows, format="csc")
    inf = highspy.kHighsInf
    fix = lambda a: np.nan_to_num(np.asarray(a, float), posinf=inf, neginf=-inf)
    lp = highspy.HighsLp(); lp.num_col_, lp.num_row_ = n, A.shape[0]
    lp.col_cost_ = np.r_[cv, np.zeros(T)]
    lp.col_lower_ = fix(np.r_[lb, np.zeros(T)]); lp.col_upper_ = fix(np.r_[ub, np.ones(T)])
    lp.row_lower_ = fix(np.concatenate(lo)); lp.row_upper_ = fix(np.concatenate(up))
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_ = A.indptr; lp.a_matrix_.index_ = A.indices; lp.a_matrix_.value_ = A.data
    lp.integrality_ = [highspy.HighsVarType.kContinuous] * n0 + [highspy.HighsVarType.kInteger] * T
    h = highspy.Highs(); h.setOptionValue("output_flag", False)
    h.setOptionValue("time_limit", float(time_limit)); h.setOptionValue("mip_rel_gap", 1e-4)
    h.passModel(lp); h.run()
    info = h.getInfo()
    x = np.asarray(h.getSolution().col_value)
    g, hh, d, u, w, S = (x[k] for k in (ig, ih, id_, iu, iw, iS))
    out = dict(g=g, h=hh, d=d, u=u, w=w, S=S, curt=sc.W - w, grid_cost=g * sc.price)
    # MIP objective = J - V_T S0 - eps sum(w); the eps term only lowers the bound
    out["_J_dual"] = float(info.mip_dual_bound) / 1e6 + p.V_T * p.S0 / 1e6
    out["_mip_gap"] = float(info.mip_gap)
    return out


def offline_split(p: Params, sc: Scenario, obj="cost", S_final_min=None, skip=0):
    """Split-inventory bound (sensitivity): plant tank and station tank sharing the usable
    capacity with the hydrogen in transit (heel split equally), hydrogen moved from the plant to the station at
    most p.split_cap kg/h and arriving p.split_delay hours later; demand is served only
    from the station tank.  Carbon rows as in the guard bound."""
    T = len(sc.D); nv = 9          # w g h x d u Sp Ss C
    n = nv * T; L = int(p.split_delay)
    iw, ig, ih, ix, id_, iu, iP, iQ, iC = (np.arange(T) * nv + j for j in range(nv))
    per = _periods(p, sc)
    start = np.zeros(T, bool); start[[q[0] for q in per]] = True
    r, c, v = [], [], []; b = []; row = 0
    for t in range(T):
        r += [row]*3; c += [iw[t], ig[t], ih[t]]; v += [1, 1, -p.k_e]; b.append(0); row += 1
        r += [row]*2; c += [id_[t], iu[t]]; v += [1, 1]; b.append(sc.D[t]); row += 1
        r += [row]*3; c += [iP[t], ih[t], ix[t]]; v += [1, -1, 1]            # plant tank
        if t > 0: r.append(row); c.append(iP[t-1]); v.append(-1); b.append(0)
        else: b.append(p.S0 / 2)
        row += 1
        r += [row]*2; c += [iQ[t], id_[t]]; v += [1, 1]                       # station tank
        if t >= L: r.append(row); c.append(ix[t-L]); v.append(-1)
        if t > 0: r.append(row); c.append(iQ[t-1]); v.append(-1); b.append(0)
        else: b.append(p.S0 / 2)
        row += 1
        r += [row]*3; c += [iC[t], ig[t], ih[t]]; v += [1, -p.EF, p.CI_cap]
        if not start[t]: r.append(row); c.append(iC[t-1]); v.append(-1)
        b.append(0); row += 1
    Aeq = sp.csr_matrix((v, (r, c)), shape=(row, n))
    lb = np.zeros(n); ub = np.full(n, np.inf)
    ub[iw] = sc.W; ub[ig] = p.x_max; ub[ih] = p.h_max; ub[ix] = p.split_cap
    # hydrogen in transit (up to split_cap * delay) counts towards the usable capacity, so the
    # total storage equals that of the pooled case: each tank holds (S_max - cap*L)/2
    cap_tank = max(p.S_min, (p.S_max - p.split_cap * L) / 2)
    if getattr(p, "split_tank", 0.0) > 0:      # sensitivity: tank size held fixed
        cap_tank = float(p.split_tank)
    lb[iP] = lb[iQ] = p.S_min / 2; ub[iP] = ub[iQ] = cap_tank
    lb[iC] = -np.inf; ub[iC] = 0.0
    r, c, v = [], [], []
    for t in range(T):
        r.append(t); c.append(ig[t]); v.append(p.EF - p.CI_cap / p.k_e)
        if not start[t]: r.append(t); c.append(iC[t-1]); v.append(1.0)
    Aub = sp.csr_matrix((v, (r, c)), shape=(T, n))
    # final inventory = both tanks + hydrogen still in transit (valued and constrained alike)
    iend = [iP[-1], iQ[-1]] + list(ix[T - L:]) if L > 0 else [iP[-1], iQ[-1]]
    cv = _objective(p, sc, n, ig, iu, iw, iend)
    x, _ = _solve_bound(cv, Aub, np.zeros(T), Aeq, np.array(b), lb, ub, obj, iu[skip:], iend, S_final_min)
    g, h, d, u, w = (x[k] for k in (ig, ih, id_, iu, iw))
    xt = x[ix]
    transit = np.convolve(xt, np.ones(L), mode="full")[:T] if L > 0 else np.zeros(T)
    S = x[iP] + x[iQ] + transit                       # stock incl. hydrogen in transit
    return dict(g=g, h=h, d=d, u=u, w=w, S=S, curt=sc.W - w, grid_cost=g * sc.price)


def offline_milp(p: Params, sc: Scenario, time_limit=600.0):
    return _offline(p, sc, prefix=True, milp=True, time_limit=time_limit)


def offline_lp(p: Params, sc: Scenario, skip=0):
    """Relaxed bound: carbon enforced on accounting-period totals only."""
    return _offline(p, sc, prefix=False)


def offline_lp_prefix(p: Params, sc: Scenario):
    """Constraint-feasible bound: carbon rows of the plant guard at every hour
    (conservative guard rows, or Eq. (1) at every hour when guard_mode == 'wind')."""
    return _offline(p, sc, prefix=True)


def run(controller, p: Params, sc: Scenario):
    plant = Plant(p, sc)
    for t in range(len(sc.D)):
        g0 = controller(t, plant, sc)
        plant.step(t, g0)
    return plant.results()


# ----------------------------------------------------------------------------
# Open-loop replay of a plan against realised data (inventory-error diagnostics)
# ----------------------------------------------------------------------------
def replay_plan(p: Params, sc: Scenario, t: int, g_plan, S0, Hp, Gp, m=None):
    """Execute the grid commitments planned at hour t for hours t..t+H-1 with the
    REALISED wind and demand through the plant physics (rating, tank limits,
    curtailment, carbon guard, heel).  Returns realised inventory and unmet kg
    per lead.  This is what the plan's inventory would have been without
    re-planning, so S_plan - S_real is the physically realised inventory error."""
    T = len(sc.D); H = len(g_plan); m = H if m is None else m
    S, Hc, Gc = S0, Hp, Gp
    Sr = np.full(H, np.nan); ur = np.zeros(H)
    for k in range(min(H, T - t)):
        if k == m:
            Hc = Gc = 0.0
        W, D = sc.W[t + k], sc.D[t + k]
        g_allow = max(0.0, (p.CI_cap * Hc - p.EF * Gc) / (p.EF - p.CI_cap / p.k_e))
        g0 = min(max(g_plan[k], 0.0), p.x_max, g_allow)
        h = max(0.0, min(min((g0 + W) / p.k_e, p.h_max), p.S_max - S + D))
        w = min(W, p.k_e * h); g = p.k_e * h - w
        d = min(D, max(0.0, S + h - p.S_min))
        S = S + h - d; Hc += h; Gc += g
        Sr[k] = S; ur[k] = D - d
    return Sr, ur


class InventoryCRMPC(MPC):
    """Production-aware conformal reserve: the score is the realised open-loop
    inventory error of the controller's own past plans, e_{tau,k} = S_plan -
    S_real (replay_plan), so tank saturation, curtailment, rating limits and the
    carbon guard are reflected in the score.  Rolling split-conformal quantile
    over the last `window` hours of fully realised plans, refreshed daily; until
    `warm` hours of such scores exist, the supply-demand score reserve R0 is used."""
    def __init__(self, p, W_fc, D_fc, alpha, R0, window=24 * 28, warm=24 * 7,
                 cap=None, **kw):
        super().__init__(p, W_fc, D_fc, R=0.0, keep_plans=True, **kw)
        self.alpha, self.R0, self.window, self.warm, self.cap = alpha, R0, window, warm, cap
        self.scores = {}; self.Rcur = None; self.Rlog = []; self.allplans = {}

    def reserve(self, t):
        return self.Rcur if self.Rcur is not None else self.R0[t]

    def __call__(self, t, plant, sc):
        tau = t - self.H
        if tau in self.plans:
            g, Sp, S0, Hp, Gp, m = self.plans.pop(tau)
            Sr, _ = replay_plan(self.p, sc, tau, g, S0, Hp, Gp, m)
            self.scores[tau] = Sp - Sr
        if (t - 1) % 24 == 0:
            ks = [k for k in self.scores if k > tau - self.window]
            if len(ks) >= self.warm:
                R = conformal_reserve(np.array([self.scores[k] for k in ks]), self.alpha)
                self.Rcur = np.minimum(R, self.cap) if self.cap is not None else R
            for k in [k for k in self.scores if k <= tau - self.window]:
                del self.scores[k]
        self.Rlog.append(self.reserve(t).copy())
        Hp, Gp = plant.budget_state(t)
        S0 = plant.S
        gnow = super().__call__(t, plant, sc)
        if t in self.plans:                      # store replay inputs with the plan
            gp, Sp = self.plans[t]
            m = month_boundary(sc, t, self.H) if self.p.cap_period == "monthly" else self.H
            self.plans[t] = (gp, Sp, S0, Hp, Gp, m)
            self.allplans[t] = self.plans[t]
        return gnow
