"""
Round-2 extensions of the period-aware multi-resolution planner (RMR-MPC).

Round-1 code (mr_mpc.py) is imported unchanged; this module adds

  * MRPlanner2 -- the round-1 LP with three optional, individually switchable changes:
      rho      lead discount of the tail: the cost of a tail block (grid, unmet, wind credit)
               and the terminal value are weighted by rho**(lead in days).  With an
               anticipative scenario tail the LP is indifferent between using carbon budget
               (and serving demand) now or later in the same accounting period, because every
               scenario 'knows' it will be able to buy at the cheapest hours later.  Receding-
               horizon re-planning then defers purchases repeatedly and budget expires unused
               at the period end (diagnosed in review/round2/improvement_log.md).  rho < 1
               breaks this tie in favour of serving demand now (and of buying late, when the
               purchase only builds stock), the standard discounting of receding-horizon plans
               whose later parts are less likely to be executed.  rho = 1: round-1 planner.
      weights  non-uniform scenario weights (default uniform).
      c_res    reserve-shortfall penalty (round-1 constant 1500 KRW/kg/h by default).
  * analog_wind2 -- historical wind analogs from every out-of-window calendar year: the two
      other resource windows plus a 'free' year spliced from Nov-Dec 2023 and Jan-Jul 2020,
      which lie outside all three evaluation windows and are already used by the climatology
      and the wind forecaster.  Returns the analog matrix and the source-year label of each row.
  * MRMPC2 -- closed-loop controller around MRPlanner2 (same interface as MRMPC).

With n_days = 0 MRPlanner2 is the round-1 planner without tail, i.e. the base 48-h MPC.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import scipy.sparse as sp
import highspy
from system import Params, Scenario
from controllers import C_SIGMA, HZ, perfect_forecast_matrices
from mr_mpc import MRMPC, analog_wind, tail_blocks


class MRPlanner2:
    """Multi-resolution LP (see mr_mpc.MRPlanner) with tail discount rho, scenario weights
    and an adjustable reserve penalty.  rho = 1, uniform weights and c_res = 1500 give the
    round-1 planner exactly (tested in tests/test_mr2.py)."""

    def __init__(self, p: Params, H: int = HZ, n_days: int = 14, c_res: float = 1500.0,
                 eps: float = 1e-3, tie: float = 1.0, milp: bool = False, H_int: int = 12,
                 beta: float = 0.0, gamma: float = 0.3, rho: float = 1.0, warm: bool = False):
        self.beta, self.gamma, self.rho = float(beta), float(gamma), float(rho)
        self.warm = bool(warm)
        self.p, self.H, self.n_days = p, H, int(n_days)
        self.c_res, self.eps, self.tie = c_res, eps, tie
        self.milp = bool(milp) and p.h_dead > 0
        self.H_int = H_int
        self.h = highspy.Highs(); self.h.setOptionValue("output_flag", False)
        if self.milp:
            self.h.setOptionValue("mip_rel_gap", 1e-4)
            self.h.setOptionValue("time_limit", 5.0)

    def solve(self, S0, W_hat, D_hat, price_h, R, c0, pid_h, tails, weights=None):
        """As mr_mpc.MRPlanner.solve; each tail block dict may carry 'lead' (days from the
        issue time to the block start), used by the discount rho."""
        p, H = self.p, self.H
        EF, CI, ke = p.EF, p.CI_cap, p.k_e
        keep = [i for i, t_ in enumerate(tails) if len(t_)]
        tails = [tails[i] for i in keep]
        K = len(tails)
        if K:
            wts = np.full(K, 1.0 / K) if weights is None else np.asarray(weights, float)[keep]
            wts = wts / wts.sum()
        else:
            wts = np.zeros(0)
        nv_h = 8                                    # w g h d u S s C
        iw, ig, ih, id_, iu, iS, is_, iC = (np.arange(H) * nv_h + j for j in range(nv_h))
        n = nv_h * H
        iz = None
        if self.milp:
            iz = n + np.arange(H); n += H
        isig = n; n += 1
        lbL, ubL, cvL = [], [], []
        r, c, v, beq = [], [], [], []
        ri, ci, vi, rhs = [], [], [], []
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
            q = pid_h[k]
            r += [row] * 3; c += [iC[k], ig[k], ih[k]]; v += [1, -EF, CI]
            if q in last_C:
                r.append(row); c.append(last_C[q]); v.append(-1); beq.append(0.0)
            else:
                beq.append(c0 if q == 0 else 0.0)
            last_C[q] = iC[k]
            row += 1
        for k in range(H):
            ri += [irow, irow]; ci += [iS[k], is_[k]]; vi += [-1, -1]; rhs.append(-(p.S_min + R[k])); irow += 1
        seen = {}
        for k in range(H):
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
        nh = n
        tS_last = []
        risk = self.beta > 0 and K > 1
        scen_cost = []
        na_ref = {}                                   # block index -> grid columns of scenario 0
        for sk, tail in enumerate(tails):
            wk = wts[sk]
            lc = dict(last_C)
            sc_idx, sc_val = [], []
            prevS = iS[H - 1]
            dB = 1.0
            for ib, blk in enumerate(tail):
                lv = blk["levels"]
                dB = self.rho ** float(blk.get("lead", 0.0)) if self.rho != 1.0 else 1.0
                jw, jh, jd, ju, jS, jC = n, n + 1, n + 2, n + 3, n + 4, n + 5
                jg = list(range(n + 6, n + 6 + len(lv)))
                n += 6 + len(lv)
                lbL += [0, 0, 0, 0, p.S_min, -np.inf] + [0] * len(lv)
                ubL += [blk["W"], blk["n"] * p.h_max, np.inf, np.inf, p.S_max, np.inf] + [nh_ * p.x_max for _, nh_ in lv]
                cvL += [-self.eps * wk * dB, 0, 0, p.c_unmet * wk * dB, 0, 0] + [pr * wk * dB for pr, _ in lv]
                sc_idx += [jw, ju] + jg; sc_val += [-self.eps * dB, p.c_unmet * dB] + [pr * dB for pr, _ in lv]
                r += [row] * (2 + len(jg)); c += [jw, jh] + jg; v += [1, -ke] + [1] * len(jg); beq.append(0.0); row += 1
                r += [row] * 2; c += [jd, ju]; v += [1, 1]; beq.append(blk["D"]); row += 1
                r += [row] * 4; c += [jS, jh, jd, prevS]; v += [1, -1, 1, -1]; beq.append(0.0); row += 1
                prevS = jS
                if blk.get("na", False):
                    # non-anticipative tail purchases: the grid energy of this block, per
                    # price level, is one decision shared by all wind scenarios; storage, unmet and
                    # curtailment remain scenario recourse
                    if ib in na_ref:
                        for j0, j1 in zip(na_ref[ib], jg):
                            r += [row, row]; c += [j1, j0]; v += [1.0, -1.0]; beq.append(0.0); row += 1
                    else:
                        na_ref[ib] = list(jg)
                pieces = blk.get("lo") or ([(blk["W_lo"], blk["G_lo"])] if blk.get("W_lo", 0.0) > 0.0 else [])
                if pieces:
                    # minimum load: wind of hours below the dead band is usable only in the
                    # fraction f_i of those hours that are topped up to the minimum load with grid;
                    # pieces i group the low-wind hours by top-up need (sorted-deficit curve)
                    #   w_b <= W_hi + sum_i f_i W_lo,i ,  sum_l g_bl >= sum_i f_i G_lo,i ,  0 <= f_i <= 1
                    jf = list(range(n, n + len(pieces))); n += len(pieces)
                    lbL += [0.0] * len(pieces); ubL += [1.0] * len(pieces); cvL += [0.0] * len(pieces)
                    ri += [irow] * (1 + len(pieces)); ci += [jw] + jf; vi += [1.0] + [-wl for wl, _ in pieces]
                    rhs.append(blk["W_hi"]); irow += 1
                    ri += [irow] * (len(pieces) + len(jg)); ci += jf + jg; vi += [gl for _, gl in pieces] + [-1.0] * len(jg)
                    rhs.append(0.0); irow += 1
                q = blk["pid"]
                r += [row] * (2 + len(jg)); c += [jC, jh] + jg; v += [1, CI] + [-EF] * len(jg)
                if q in lc:
                    r.append(row); c.append(lc[q]); v.append(-1); beq.append(0.0)
                else:
                    beq.append(c0 if q == 0 else 0.0)
                prevC = lc.get(q)
                lc[q] = jC
                row += 1
                if blk.get("guard", False):
                    # guard form against the state before the block (as the plant guard):
                    #   C_prev + (EF - CI/k_e) g_b <= sigma ; implies C_b <= sigma
                    ri += [irow] * len(jg); ci += jg; vi += [EF - CI / ke] * len(jg)
                    if prevC is not None:
                        ri.append(irow); ci.append(prevC); vi.append(1.0); rhs.append(0.0)
                    else:
                        rhs.append(-c0 if q == 0 else 0.0)
                    ri.append(irow); ci.append(isig); vi.append(-1.0); irow += 1
                else:
                    ri += [irow, irow]; ci += [jC, isig]; vi += [1.0, -1.0]; rhs.append(0.0); irow += 1
            dT = dB                                   # terminal value discounted like the last block
            tS_last.append((prevS, wk * dT))
            sc_idx.append(prevS); sc_val.append(-p.V_T * dT)
            scen_cost.append((sc_idx, sc_val))
        if risk:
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
            if risk:
                cv[nh:jeta] *= (1.0 - self.beta)
        else:
            cv[iS[H - 1]] -= p.V_T
        cv[isig] = C_SIGMA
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
        prev = getattr(self, "_prevA", None)
        if self.warm and prev is not None and prev[0] == A.shape and np.array_equal(prev[1], A.indptr) \
                and np.array_equal(prev[2], A.indices) and np.array_equal(prev[3], A.data):
            # same constraint matrix as the previous solve: update costs and bounds in place so
            # that the simplex warm-starts from the previous basis
            ic = np.arange(n, dtype=np.int32); ir = np.arange(A.shape[0], dtype=np.int32)
            h.changeColsCost(n, ic, lp.col_cost_)
            h.changeColsBounds(n, ic, np.asarray(lp.col_lower_), np.asarray(lp.col_upper_))
            h.changeRowsBounds(len(ir), ir, np.asarray(lp.row_lower_), np.asarray(lp.row_upper_))
        else:
            h.clearModel()
            h.passModel(lp)
            self._prevA = (A.shape, A.indptr.copy(), A.indices.copy(), A.data.copy())
        h.run()
        st = h.getModelStatus()
        if st != highspy.HighsModelStatus.kOptimal:
            ok = self.milp and st == highspy.HighsModelStatus.kTimeLimit and \
                h.getInfo().primal_solution_status == 2
            if not ok:
                raise RuntimeError(str(st))
        x = np.asarray(h.getSolution().col_value)
        return x, dict(g=ig, S=iS, sig=isig, nh=nh)


class MRMPC2(MRMPC):
    """Closed-loop controller around MRPlanner2.  Extra arguments: rho (tail discount per
    day), weights (scenario weights, length K), c_res (reserve penalty)."""

    def __init__(self, p: Params, W_fc, D_fc, W_tail, R=0.0, n_days=14, name="RMR2", H=HZ,
                 D_true=None, milp=False, H_int=12, tie=1.0, beta=0.0, gamma=0.3, rho=1.0,
                 weights=None, c_res=1500.0, horizon="fixed", n_min=7, d_after=3, tou_days=0,
                 tail_guard=False, demand_profile=False, warm=False, minload_tail=False, coarse_after=0,
                 na_days=0.0):
        """horizon = "fixed": the tail covers n_days (round 1).  horizon = "period" (monthly
        accounting only): the tail ends d_after days into the accounting period that follows
        the current one, and covers at least n_min days, so the month-end reset is in
        view at every hour.  tou_days: the first tou_days tail days are split into contiguous
        tariff periods (one price level per block, so wind and grid share the block's
        electrolyser hours and inventory bounds hold at every tariff change), later days
        are daily blocks.  tail_guard: carbon rows of the tail in guard form against the
        state before each block.  demand_profile: tail demand per block from the
        hour-of-day profile of the demand forecast instead of a flat daily level.  Under cumulative
        accounting horizon = "period" runs the tail to the end of the run (the accounting period).
        coarse_after: tail days after which blocks are weekly (cut at month starts).
        minload_tail = m >= 1: dead-band wind usable only with grid top-up, m pieces.
        na_days: tail blocks starting within na_days days have scenario-independent grid
        purchases (non-anticipative); na_days < 0: the tail blocks of the current
        monthly accounting period (monthly accounting only).  0 = off (round 1)."""
        super().__init__(p, W_fc, D_fc, W_tail, R=R, n_days=n_days, name=name, H=H, D_true=D_true,
                         milp=milp, H_int=H_int, tie=tie, beta=beta, gamma=gamma)
        self.planner = MRPlanner2(p, H=H, n_days=n_days, milp=milp, H_int=H_int, tie=tie,
                                  beta=beta, gamma=gamma, rho=rho, c_res=c_res, warm=warm)
        self.weights = None if weights is None else np.asarray(weights, float)
        self.horizon, self.n_min, self.d_after = horizon, int(n_min), float(d_after)
        self.tou_days, self.tail_guard, self.demand_profile = int(tou_days), bool(tail_guard), bool(demand_profile)
        self.minload_tail = bool(minload_tail)
        self.coarse_after = int(coarse_after)
        self.na_days = float(na_days)
        self.minload_pieces = int(minload_tail) if minload_tail else 0
        self._mstart = None

    def blocks(self, sc, t):
        """Tail blocks [(a, b)] starting at t+H (see __init__ for the rules)."""
        p, H = self.p, self.H
        T = len(sc.D)
        start = t + H
        if self.planner.n_days <= 0 and self.horizon == "fixed":
            return []
        if self._mstart is None:
            mo = sc.ts.month.values
            self._mstart = np.r_[np.nonzero(np.diff(mo))[0] + 1, T]     # first hour of each new month
        if self.horizon == "period" and p.cap_period == "monthly":
            nxt = self._mstart[np.searchsorted(self._mstart, t, side="right")]   # end of t's month
            end = max(start + 24 * self.n_min, int(nxt + 24 * self.d_after))
        elif self.horizon == "period":
            end = T                     # cumulative accounting: the period is the whole run
        else:
            end = start + 24 * self.planner.n_days
        end = min(end, T)
        hr0 = sc.ts[0].hour
        out = []
        a = start
        while a < end:
            day_end = min(a + (24 - (hr0 + a) % 24), end)
            if self.coarse_after and (a - start) >= 24 * self.coarse_after:
                # far tail: blocks of up to 7 days until 4 weeks after coarse_after, then up to the
                # next month start; always cut at midnights and month starts
                wk = 7 if (a - start) < 24 * (self.coarse_after + 28) else 31
                b = min(a + 24 * wk - (hr0 + a) % 24, end)
                ms = self._mstart[(self._mstart > a) & (self._mstart < b)]
                b = int(ms[0]) if len(ms) else b
                out.append((a, b)); a = b
                continue
            if (a - start) < 24 * self.tou_days:
                pr = sc.price[a:day_end]
                cut = np.r_[0, np.nonzero(np.diff(pr))[0] + 1, len(pr)]
                out += [(a + int(cut[i]), a + int(cut[i + 1])) for i in range(len(cut) - 1)]
            else:
                out.append((a, day_end))
            a = day_end
        return out

    def _tails(self, sc, t, pid_h, D_level):
        p = self.p
        blocks = self.blocks(sc, t)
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
        if self.demand_profile and self.D_true is None:
            hod = (sc.ts[0].hour + t + np.arange(24, 48)) % 24        # second forecast day: full profile
            prof = np.zeros(24); prof[hod] = self.D_fc[t][24:48]
            prof = prof / max(prof.sum(), 1e-9)
        common = []
        for a, b in blocks:
            hrs = np.arange(a, b)
            if self.D_true is not None:
                Db = float(self.D_true[hrs].sum())
            elif self.demand_profile:
                Db = D_level * float(prof[(sc.ts[0].hour + hrs) % 24].sum())
            else:
                Db = D_level * len(hrs) / 24.0
            pr = sc.price[hrs]
            lv = [(float(u), int((pr == u).sum())) for u in np.unique(pr)]
            if monthly:
                key = mkey(a)
                if key not in pid_of:
                    pid_of[key] = nxt; nxt += 1
                pid = pid_of[key]
            else:
                pid = 0
            lead = (a - t) / 24.0
            na = (self.na_days > 0 and lead < self.na_days) or (self.na_days < 0 and monthly and pid == 0)
            common.append((hrs, Db, lv, pid, lead, na))
        tails = []
        xd = p.h_dead * p.k_e if (self.minload_tail and p.h_dead > 0) else 0.0
        for Wk in self.W_tail:
            tl = []
            for hrs, Db, lv, pid, lead, na in common:
                Wb = np.minimum(Wk[hrs], p.x_max)
                blk = dict(W=float(Wb.sum()), D=Db, levels=lv, pid=pid, n=len(hrs), lead=lead,
                           guard=self.tail_guard, na=na)
                if xd > 0:
                    lo = Wb < xd
                    blk.update(W_hi=float(Wb[~lo].sum()), W_lo=float(Wb[lo].sum()),
                               G_lo=float((xd - Wb[lo]).sum()))
                    if self.minload_pieces > 1 and lo.sum() >= 2:
                        wl = np.sort(Wb[lo])[::-1]                    # smallest top-up need first
                        parts = np.array_split(wl, min(self.minload_pieces, len(wl)))
                        blk["lo"] = [(float(q.sum()), float((xd - q).sum())) for q in parts if len(q)]
                tl.append(blk)
            tails.append(tl)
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
        c0 = p.EF * Gp - p.CI_cap * Hp
        D_level = float(np.mean(self.D_fc[t][:H])) * 24.0
        tails = self._tails(sc, t, pid_h, D_level)
        t0 = _time.perf_counter()
        try:
            x, I = self.planner.solve(plant.S, Wh, Dh, pr, self.reserve(t), c0, pid_h, tails,
                                      weights=self.weights)
        except RuntimeError:
            self.n_fail += 1
            self.solve_times.append(_time.perf_counter() - t0)
            return 0.0
        self.solve_times.append(_time.perf_counter() - t0)
        if x[I["sig"]] > 1e-6:
            self.sig_used += 1
        self.sig_max = max(self.sig_max, float(x[I["sig"]]))
        return float(x[I["g"][0]])


FREE_SPLICE = (("2023-11-01", "2024-01-01"), ("2020-01-01", None))   # Nov-Dec 2023 + Jan-Jul 2020


def analog_wind2(sc: Scenario, year: int, shifts=(-14, -7, 0, 7, 14), free_year=True, years=None):
    """Wind analogs from all out-of-window calendar years.  Rows: for each source (the other
    resource windows, plus the spliced free year if free_year) and each day shift, the per-unit
    KPX series at the same calendar position, scaled by the scenario's C_w.  Returns
    (W [K, T], src [K]) with src the source label (resource-window start year, or 0 for the
    free year)."""
    from data import load_kpx, RESOURCE_YEARS
    pu = load_kpx("wind")
    T = len(sc.D)
    out, src = [], []
    for y2 in (years if years is not None else [y for y in RESOURCE_YEARS if y != year]):
        for sh in shifts:
            t0 = pd.Timestamp(f"{y2}-11-01") + pd.Timedelta(days=sh)
            seg = pu[t0: t0 + pd.Timedelta(hours=T - 1)].values
            if len(seg) == T:
                out.append(sc.meta["C_w"] * seg); src.append(y2)
    if free_year:
        n1 = int((pd.Timestamp(FREE_SPLICE[0][1]) - pd.Timestamp(FREE_SPLICE[0][0])) / pd.Timedelta(hours=1))
        for sh in shifts:
            a0 = pd.Timestamp(FREE_SPLICE[0][0]) + pd.Timedelta(days=sh)
            b0 = pd.Timestamp(FREE_SPLICE[1][0]) + pd.Timedelta(days=sh)
            s1 = pu[a0: a0 + pd.Timedelta(hours=n1 - 1)].values
            s2 = pu[b0: b0 + pd.Timedelta(hours=T - n1 - 1)].values
            seg = np.r_[s1, s2]
            if len(s1) == n1 and len(seg) == T:
                out.append(sc.meta["C_w"] * seg); src.append(0)
    return np.asarray(out), np.asarray(src)


def make_controller(name: str, p: Params, sc: Scenario, year: int, **kw):
    """Named controllers used by the diagnostics."""
    if name == "PF-MR":
        Wp, Dp = perfect_forecast_matrices(sc)
        return MRMPC(p, Wp, Dp, sc.W, R=0.0, n_days=28, D_true=sc.D)
    if name == "MR-clim":
        return MRMPC(p, sc.W_fc["mean"], sc.D_fc, sc.W_fc["climatology"][:, 0], R=25.0, n_days=14)
    if name == "RMR-b05":
        return MRMPC(p, sc.W_fc["mean"], sc.D_fc, analog_wind(sc, year), R=25.0, n_days=14, beta=0.5, gamma=0.2)
    if name == "RMR-b0":
        return MRMPC(p, sc.W_fc["mean"], sc.D_fc, analog_wind(sc, year), R=25.0, n_days=14, beta=0.0)
    if name.startswith("RMR2"):
        # RMR2_nd_R_beta_gamma_rho_pool   pool = A (round-1 analogs) or F (with free year)
        _, nd, R, b, g, rho, pool = name.split("_")
        if pool == "A":
            Wt = analog_wind(sc, year)
        else:
            Wt, _ = analog_wind2(sc, year, free_year=True)
        return MRMPC2(p, sc.W_fc["mean"], sc.D_fc, Wt, R=float(R), n_days=int(nd), beta=float(b),
                      gamma=float(g), rho=float(rho), name=name)
    raise ValueError(name)


def free_year_series(pu: pd.Series, start: pd.Timestamp, T: int, sh: int = 0) -> np.ndarray:
    """Calendar-mapped 'free' wind year for a window starting at `start` (1 Nov of the test year),
    shifted by sh days: an hour whose shifted calendar date falls in Aug-Dec is taken from 2023 at
    the same month/day/hour, one in Jan-Jul from 2020.  Both periods lie outside all three
    evaluation windows (Nov 2020-Jul 2023).  29 Feb never occurs in the test windows."""
    ts = start + pd.to_timedelta(np.arange(T), unit="h") + pd.Timedelta(days=sh)
    yr = np.where(ts.month >= 8, 2023, 2020)
    src = pd.to_datetime(dict(year=yr, month=ts.month, day=ts.day, hour=ts.hour))
    return pu.reindex(src).values


def analog_wind3(sc: Scenario, year: int, shifts=(-14, -7, 0, 7, 14), years=None):
    """Pool 'Y': the round-1 analogs of the two other resource windows plus the calendar-mapped
    free year, each with all day shifts, so that every source year carries weight 1/3 under
    uniform scenario weights.  Returns (W [K, T], src [K])."""
    from data import load_kpx, RESOURCE_YEARS
    pu = load_kpx("wind")
    T = len(sc.D)
    W, src = analog_wind2(sc, year, shifts=shifts, free_year=False, years=years)
    W, src = list(W), list(src)
    for sh in shifts:
        seg = free_year_series(pu, pd.Timestamp(f"{year}-11-01"), T, sh)
        assert not np.isnan(seg).any()
        W.append(sc.meta["C_w"] * seg); src.append(0)
    return np.asarray(W), np.asarray(src)
