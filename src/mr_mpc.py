"""
Multi-resolution, accounting-period-aware MPC (MR-MPC).

Motivation (paper, Sections 6.2 and 6.7): a 48-h planner cannot see the end of a
monthly carbon-accounting period, nor the value of carbon budget and inventory
beyond its horizon.  Perfect-forecast 48-h MPC is 7.3 % above the offline bound
under monthly accounting, and with an electrolyzer dead band a longer horizon
halves the perfect-forecast gap.

MR-MPC keeps the hourly 48-h block of the base planner (identical guard rows,
reserve, tie-break, optional on/off binaries) and appends a *coarse tail* of
daily blocks that reaches N_d days further, aligned to calendar midnights so
that every month boundary inside the tail is represented exactly.  The tail
uses only causal information:

  * wind: month-by-hour climatology trained outside the evaluation window
    (the same climatology the LightGBM forecaster uses, already in
    sc.W_fc["climatology"]; the 48-h mean forecast converges to it);
  * demand: the current EWMA daily level (mean of the 48-h hourly forecast);
  * tariff: the known TOU calendar; grid energy in a block is split by price
    level with capacity (hours at that level) x x_max.

Carbon accounting is written with an explicit carbon state per accounting
period, C = EF*G - CI*H, which is reset at every period start:
  hourly block (guard form, identical to the plant guard and to _LP):
        C_{k-1} + (EF - CI/k_e) g_k <= sigma
  tail blocks (period-total form at each block end):
        C_b <= sigma
so the tail lets the planner ration the budget of the current month up to its
end and value the hydrogen carried into a month that starts with an empty
account -- without any hand-tuned month-end value.  The terminal value V_T is
applied at the end of the tail instead of hour 48.

Only the first-hour grid import is committed; the plant guard is unchanged.
"""
from __future__ import annotations
import numpy as np
import scipy.sparse as sp
import highspy
from system import Params, Scenario
from controllers import C_SIGMA, HZ


def tail_blocks(sc: Scenario, t: int, H: int, n_days: int):
    """Hour index ranges of the tail blocks starting at t+H: the first block runs to
    the next calendar midnight, the rest are whole days; total about n_days*24 h.
    The tail is truncated at the end of the run, so that the planner's terminal value
    applies to the final inventory exactly as in the bound-comparable objective J."""
    T = len(sc.D)
    start = t + H
    end = min(start + 24 * n_days, T)       # the run ends at T, where J values S_T at V_T
    hr0 = sc.ts[0].hour
    blocks = []
    a = start
    while a < end:
        hod = (hr0 + a) % 24
        b = min(a + (24 - hod), end)
        blocks.append((a, b))
        a = b
    return blocks


class MRPlanner:
    """Builds and solves the multi-resolution LP/MILP at one issue time."""

    def __init__(self, p: Params, H: int = HZ, n_days: int = 14, c_res: float = 1500.0,
                 eps: float = 1e-3, tie: float = 1.0, milp: bool = False, H_int: int = 12,
                 beta: float = 0.0, gamma: float = 0.3):
        # risk aversion over the scenario tails: objective weight beta on CVaR_gamma of the
        # tail cost (mean of the worst gamma-fraction of scenarios), 1 - beta on its mean
        self.beta, self.gamma = float(beta), float(gamma)
        self.p, self.H, self.n_days = p, H, int(n_days)
        self.c_res, self.eps, self.tie = c_res, eps, tie
        self.milp = bool(milp) and p.h_dead > 0
        self.H_int = H_int
        self.h = highspy.Highs(); self.h.setOptionValue("output_flag", False)
        if self.milp:
            self.h.setOptionValue("mip_rel_gap", 1e-4)
            self.h.setOptionValue("time_limit", 5.0)

    def solve(self, S0, W_hat, D_hat, price_h, R, c0, pid_h, tails, weights=None):
        """S0: inventory; W_hat, D_hat, price_h: hourly block inputs (length H);
        R: reserve per lead; c0: carbon state of the current period (EF G - CI H);
        pid_h: accounting-period id of each hourly step (0 = current period);
        tails: list of K scenario tails, each a list of blocks (dicts with keys W [kWh],
        D [kg], levels [(price, n_hours)], pid, n); the hourly block is shared by all
        scenarios (non-anticipative), each scenario has its own tail decisions, and the
        tail costs are weighted by `weights` (default 1/K).  K = 1 is the deterministic
        tail; an empty tail list reproduces the 48-h planner exactly."""
        p, H = self.p, self.H
        EF, CI, ke = p.EF, p.CI_cap, p.k_e
        tails = [t_ for t_ in tails if len(t_)]
        K = len(tails)
        wts = np.full(K, 1.0 / K) if (weights is None and K) else np.asarray(weights if weights is not None else [], float)
        # ---- hourly block -----------------------------------------------------
        nv_h = 8                                    # w g h d u S s C
        iw, ig, ih, id_, iu, iS, is_, iC = (np.arange(H) * nv_h + j for j in range(nv_h))
        n = nv_h * H
        iz = None
        if self.milp:
            iz = n + np.arange(H); n += H
        isig = n; n += 1
        lbL, ubL, cvL = [], [], []                  # tail column data, appended later
        r, c, v, beq = [], [], [], []
        ri, ci, vi, rhs = [], [], [], []            # inequality rows (built separately)
        row = 0; irow = 0
        last_C = {}
        for k in range(H):
            r += [row] * 3; c += [iw[k], ig[k], ih[k]]; v += [1, 1, -ke]; beq.append(0.0); row += 1
            r += [row] * 2; c += [id_[k], iu[k]]; v += [1, 1]; beq.append(D_hat[k]); row += 1
            r += [row] * 3; c += [iS[k], ih[k], id_[k]]; v += [1, -1, 1]
            if k > 0:
                r.append(row); c.append(iS[k - 1]); v.append(-1); beq.append(0.0)
            else:
                beq.append(S0)
            row += 1
            q = pid_h[k]                            # carbon state C_k = C_prev + EF g_k - CI h_k
            r += [row] * 3; c += [iC[k], ig[k], ih[k]]; v += [1, -EF, CI]
            if q in last_C:
                r.append(row); c.append(last_C[q]); v.append(-1); beq.append(0.0)
            else:
                beq.append(c0 if q == 0 else 0.0)
            last_C[q] = iC[k]
            row += 1
        for k in range(H):                          # reserve
            ri += [irow, irow]; ci += [iS[k], is_[k]]; vi += [-1, -1]; rhs.append(-(p.S_min + R[k])); irow += 1
        seen = {}
        for k in range(H):                          # guard rows (identical to the plant guard)
            q = pid_h[k]
            ri.append(irow); ci.append(ig[k]); vi.append(EF - CI / ke)
            if q in seen:
                ri.append(irow); ci.append(seen[q]); vi.append(1.0); rhs.append(0.0)
            else:
                rhs.append(-c0 if q == 0 else 0.0)
            seen[q] = iC[k]
            ri.append(irow); ci.append(isig); vi.append(-1.0); irow += 1
        if self.milp:
            for k in range(H):
                ri += [irow, irow]; ci += [ih[k], iz[k]]; vi += [-1.0, p.h_dead]; rhs.append(0.0); irow += 1
                ri += [irow, irow]; ci += [ih[k], iz[k]]; vi += [1.0, -p.h_max]; rhs.append(0.0); irow += 1
        # ---- scenario tails ---------------------------------------------------
        nh = n
        tS_last = []
        risk = self.beta > 0 and K > 1
        scen_cost = []                              # per scenario: (indices, unweighted costs)
        for sk, tail in enumerate(tails):
            wk = wts[sk]
            lc = dict(last_C)
            sc_idx, sc_val = [], []
            prevS = iS[H - 1]
            for blk in tail:
                lv = blk["levels"]
                jw, jh, jd, ju, jS, jC = n, n + 1, n + 2, n + 3, n + 4, n + 5
                jg = list(range(n + 6, n + 6 + len(lv)))
                n += 6 + len(lv)
                lbL += [0, 0, 0, 0, p.S_min, -np.inf] + [0] * len(lv)
                ubL += [blk["W"], blk["n"] * p.h_max, np.inf, np.inf, p.S_max, np.inf] + [nh_ * p.x_max for _, nh_ in lv]
                cvL += [-self.eps * wk, 0, 0, p.c_unmet * wk, 0, 0] + [pr * wk for pr, _ in lv]
                sc_idx += [jw, ju] + jg; sc_val += [-self.eps, p.c_unmet] + [pr for pr, _ in lv]
                r += [row] * (2 + len(jg)); c += [jw, jh] + jg; v += [1, -ke] + [1] * len(jg); beq.append(0.0); row += 1
                r += [row] * 2; c += [jd, ju]; v += [1, 1]; beq.append(blk["D"]); row += 1
                r += [row] * 4; c += [jS, jh, jd, prevS]; v += [1, -1, 1, -1]; beq.append(0.0); row += 1
                prevS = jS
                q = blk["pid"]
                r += [row] * (2 + len(jg)); c += [jC, jh] + jg; v += [1, CI] + [-EF] * len(jg)
                if q in lc:
                    r.append(row); c.append(lc[q]); v.append(-1); beq.append(0.0)
                else:
                    beq.append(c0 if q == 0 else 0.0)
                lc[q] = jC
                row += 1
                ri += [irow, irow]; ci += [jC, isig]; vi += [1.0, -1.0]; rhs.append(0.0); irow += 1
            tS_last.append((prevS, wk))
            sc_idx.append(prevS); sc_val.append(-p.V_T)
            scen_cost.append((sc_idx, sc_val))
        if risk:
            # CVaR (Rockafellar-Uryasev): eta + 1/gamma sum_k w_k xi_k,
            #   xi_k >= cost_k - eta, xi_k >= 0
            jeta = n; n += 1
            jxi = list(range(n, n + K)); n += K
            lbL += [-np.inf] + [0.0] * K; ubL += [np.inf] * (1 + K)
            cvL += [self.beta] + [self.beta * wts[k] / self.gamma for k in range(K)]
            for k, (ix_, vx_) in enumerate(scen_cost):
                ri += [irow] * (len(ix_) + 2); ci += list(ix_) + [jeta, jxi[k]]
                vi += list(vx_) + [-1.0, -1.0]; rhs.append(0.0); irow += 1
        neq = row
        Aeq = sp.coo_matrix((v, (r, c)), shape=(neq, n))
        Aub = sp.coo_matrix((vi, (ri, ci)), shape=(irow, n))
        A = sp.vstack([Aeq, Aub], format="csc")
        # ---- bounds and objective -----------------------------------------------
        lb = np.zeros(n); ub = np.full(n, np.inf); cv = np.zeros(n)
        ub[iw] = W_hat; ub[ig] = p.x_max; ub[ih] = p.h_max
        lb[iS] = p.S_min; ub[iS] = p.S_max; lb[iC] = -np.inf
        if self.milp:
            ub[iz] = 1.0
        if n > nh:
            lb[nh:] = lbL; ub[nh:] = ubL; cv[nh:] = cvL
        cv[ig] = price_h - self.tie * 1e-3 * np.arange(H)
        cv[iu] = p.c_unmet; cv[is_] = self.c_res; cv[iw] = -self.eps
        if K:
            for j, wk in tS_last:
                cv[j] -= p.V_T * wk
            if risk:                                # mean part carries weight 1 - beta
                cv[nh:jeta] *= (1.0 - self.beta)
        else:
            cv[iS[H - 1]] -= p.V_T
        cv[isig] = C_SIGMA
        # ---- solve ----------------------------------------------------------------
        inf = highspy.kHighsInf
        lp = highspy.HighsLp(); lp.num_col_, lp.num_row_ = n, A.shape[0]
        lp.col_cost_ = cv
        lp.col_lower_ = np.where(np.isinf(lb), -inf, lb)
        lp.col_upper_ = np.where(np.isinf(ub), inf, ub)
        lp.row_lower_ = np.r_[np.asarray(beq, float), np.full(irow, -inf)]
        lp.row_upper_ = np.r_[np.asarray(beq, float), np.asarray(rhs, float)]
        lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
        lp.a_matrix_.start_ = A.indptr; lp.a_matrix_.index_ = A.indices; lp.a_matrix_.value_ = A.data
        if self.milp:
            iv = [highspy.HighsVarType.kContinuous] * n
            for j in iz[:self.H_int]:
                iv[j] = highspy.HighsVarType.kInteger
            lp.integrality_ = iv
        h = self.h
        h.clearModel()
        h.passModel(lp)
        h.run()
        st = h.getModelStatus()
        if st != highspy.HighsModelStatus.kOptimal:
            ok = self.milp and st == highspy.HighsModelStatus.kTimeLimit and \
                h.getInfo().primal_solution_status == 2
            if not ok:
                raise RuntimeError(str(st))
        x = np.asarray(h.getSolution().col_value)
        return x, dict(g=ig, S=iS, sig=isig)


class MRMPC:
    """Closed-loop controller around MRPlanner.

    W_fc, D_fc: hourly-block forecast matrices [T, H] (point or perfect).
    W_tail: wind used in the tail, hourly and aligned with the scenario's hours:
            shape [T] (one deterministic tail: climatology, or the truth for PF-MR)
            or [K, T] (K equally weighted scenario tails, e.g. historical analogs).
    D_true: if given, the tail uses realized demand (perfect-information variant);
            otherwise the current EWMA daily level."""

    def __init__(self, p: Params, W_fc, D_fc, W_tail, R=0.0, n_days=14, name="MR-MPC",
                 H=HZ, D_true=None, milp=False, H_int=12, tie=1.0, beta=0.0, gamma=0.3):
        self.p, self.W_fc, self.D_fc, self.H = p, W_fc, D_fc, H
        Wt = np.asarray(W_tail, float)
        self.W_tail = Wt[None, :] if Wt.ndim == 1 else Wt
        self.D_true = None if D_true is None else np.asarray(D_true, float)
        self.R = np.broadcast_to(np.asarray(R, float), (H,)).copy() if np.ndim(R) <= 1 else R
        self.planner = MRPlanner(p, H=H, n_days=n_days, milp=milp, H_int=H_int, tie=tie,
                                 beta=beta, gamma=gamma)
        self.name = name
        self.solve_times = []; self.n_fail = 0; self.sig_used = 0; self.sig_max = 0.0

    def reserve(self, t):
        return self.R if self.R.ndim == 1 else self.R[t]

    def _tails(self, sc, t, pid_h, D_level):
        """Scenario tails with aggregated inputs.  The accounting-period id of a block equals
        that of the hourly steps in the same calendar month (0 = current period); later
        months get new ids, each starting with an empty account."""
        p = self.p
        blocks = tail_blocks(sc, t, self.H, self.planner.n_days)
        if not blocks:
            return []
        ts0 = sc.ts[0]
        monthly = p.cap_period == "monthly"
        mkey = lambda i: (lambda d: d.year * 12 + d.month)(ts0 + np.timedelta64(int(i), "h"))
        pid_of = {}
        if monthly:
            for k in range(self.H):
                pid_of.setdefault(mkey(t + k), pid_h[k])
        nxt = max(pid_h) + 1
        common = []
        for a, b in blocks:
            hrs = np.arange(a, b)
            Db = float(self.D_true[hrs].sum()) if self.D_true is not None else D_level * len(hrs) / 24.0
            pr = sc.price[hrs]
            lv = [(float(u), int((pr == u).sum())) for u in np.unique(pr)]
            if monthly:                       # blocks never straddle midnight
                key = mkey(a)
                if key not in pid_of:
                    pid_of[key] = nxt; nxt += 1
                pid = pid_of[key]
            else:
                pid = 0
            common.append((hrs, Db, lv, pid))
        tails = []
        for Wk in self.W_tail:
            tails.append([dict(W=float(np.minimum(Wk[hrs], p.x_max).sum()), D=Db, levels=lv,
                               pid=pid, n=len(hrs)) for hrs, Db, lv, pid in common])
        return tails

    def __call__(self, t, plant, sc):
        import time as _time
        p, H = self.p, self.H
        T = len(sc.D); Hh = min(H, T - t)
        pad = (lambda a: np.r_[a[:Hh], np.repeat(a[Hh - 1:Hh], H - Hh)]) if Hh < H else (lambda a: a[:H])
        Wh, Dh = pad(self.W_fc[t]), pad(self.D_fc[t])
        pr = sc.price[t:t + H]; pr = np.r_[pr, np.repeat(pr[-1:], H - len(pr))]
        if p.cap_period == "monthly":
            mo = np.asarray([(sc.ts[0] + np.timedelta64(int(t + k), "h")).month for k in range(H)])
            pid_h = [int(x) for x in np.r_[0, np.cumsum(mo[1:] != mo[:-1])]]
        else:
            pid_h = [0] * H
        Hp, Gp = plant.budget_state(t)
        c0 = p.EF * Gp - p.CI_cap * Hp            # carbon state of the current period
        D_level = float(np.mean(self.D_fc[t][:H])) * 24.0
        tails = self._tails(sc, t, pid_h, D_level)
        t0 = _time.perf_counter()
        try:
            x, I = self.planner.solve(plant.S, Wh, Dh, pr, self.reserve(t), c0, pid_h, tails)
        except RuntimeError:
            self.n_fail += 1
            self.solve_times.append(_time.perf_counter() - t0)
            return 0.0
        self.solve_times.append(_time.perf_counter() - t0)
        if x[I["sig"]] > 1e-6:
            self.sig_used += 1
        self.sig_max = max(self.sig_max, float(x[I["sig"]]))
        return float(x[I["g"][0]])


def analog_wind(sc: Scenario, year: int, shifts=(-14, -7, 0, 7, 14), years=None):
    """Historical wind analogs for the tail: per-unit KPX wind of the OTHER resource
    years at the same calendar position (optionally shifted by whole days), scaled by
    the scenario's contracted capacity.  Shape [K, T].  Uses the same out-of-window
    data as the climatology and the LightGBM forecaster (Section 4.2)."""
    import pandas as pd
    from data import load_kpx, RESOURCE_YEARS
    pu = load_kpx("wind")
    T = len(sc.D)
    out = []
    for y2 in (years if years is not None else [y for y in RESOURCE_YEARS if y != year]):
        for sh in shifts:
            t0 = pd.Timestamp(f"{y2}-11-01") + pd.Timedelta(days=sh)
            seg = pu[t0: t0 + pd.Timedelta(hours=T - 1)].values
            if len(seg) == T:
                out.append(sc.meta["C_w"] * seg)
    return np.asarray(out)
