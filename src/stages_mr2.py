"""Stage definitions for run_mr2.py.  Every stage that was run is listed here (none removed),
so the set of configurations tried can be audited (see review/round2/improvement_log.md)."""
from run_mr2 import MON, BASE, MOD3, YEARS, TRAIN, rmr2, cart

S12 = range(12)
ME_GRID = [500, 1000, 2000, 4000, 8000]

STAGES = {
    # reproduction check of the published MPC-ME setting with month-level costs (all 36)
    "me_repro": lambda: [(MON, "MPC-ME", [2000, 25], y, s) for y in YEARS for s in S12],
    # reserve-penalty sweep for the 48-h month-aware baseline, training years only
    "me_cres_pilot": lambda: [(MON, "MPC-ME", [me, R, c], y, s) for y in TRAIN for s in S12
                              for me in (1000, 2000, 4000) for R in (25, 50) for c in (1500, 150, 30)],
}

# ---- design pilot on the TRAINING wind years (2020, 2021), seeds 0-1 ----------------------------
P4 = (0, 1)
PILOT1 = [dict(R=25, cres=30), dict(R=25, cres=150), dict(R=25, cres=30, pool="F"),
          dict(R=25, cres=30, hz="period", nd=7, da=3), dict(R=25, cres=30, tou=2, guard=1),
          dict(R=25, cres=30, pool="C")]
STAGES["pilot1"] = lambda: rmr2(MON, TRAIN, P4, PILOT1)

# minimum-load pilot (cumulative accounting, three 1.1-MW modules at 20 %), training years, seed 0
CUM3 = dict(BASE, **MOD3)
PILOT_ML = [dict(R=0, b=0.0), dict(R=0, b=0.0, ml=1), dict(R=0, b=0.5, ml=1), dict(R=0, b=0.0, ml=1, cres=30)]
STAGES["pilot_ml"] = lambda: rmr2(CUM3, TRAIN, (0,), PILOT_ML)

# ---- final evaluation (all 36 scenarios) ------------------------------------------------------------
# New RMR2 settings: tail type (pool A / Y / C) x horizon (14 d / period-anchored), R = 25 kg,
# c_res = 30, beta = 0.5, gamma = 0.2.  The round-1 settings (runs_mr, c_res = 1500) are numerically
# identical RMR2 members and join the same family in analyze_mr2.py (one joint LOYO selection).
NEW_MON = [dict(R=25, cres=30, pool=pl, **hz) for pl in ("A", "Y")
           for hz in (dict(), dict(hz="period", nd=7, da=3))] + [dict(R=25, cres=30, pool="C")]
NEW_CUM = [dict(R=25, cres=30), dict(R=25, cres=30, tie=-1.0), dict(R=25, cres=30, tie=-1.0, pool="Y")]
NEW_ML = [dict(R=0, b=0.0, ml=1), dict(R=0, b=0.5, ml=1)]
STAGES["mon_family"] = lambda: rmr2(MON, YEARS, S12, NEW_MON)
STAGES["cum_family"] = lambda: rmr2(BASE, YEARS, S12, NEW_CUM)
STAGES["fix_family"] = lambda: rmr2(dict(MON, wcap="fixed"), YEARS, S12, NEW_MON)
STAGES["ml_cum_family"] = lambda: rmr2(CUM3, YEARS, range(4), NEW_ML)
STAGES["ml_mon_family"] = lambda: rmr2(dict(MON, **MOD3), YEARS, range(4), NEW_ML)

# parity: every constant/conformal-reserve baseline with the reserve-penalty grid
def parity(cfg, me=True, adv=True):
    J = []
    for y in YEARS:
        for s in S12:
            for c in (150, 30):
                J += [(cfg, "MPC", [R, c], y, s) for R in (25, 50, 100, 200)]
                J += [(cfg, "CR-MPC", [a, c], y, s) for a in (0.1, 0.05, 0.02, 0.01)]
                if adv:
                    J += [(cfg, "MPC-adv", [R, c], y, s) for R in (0, 25, 50, 100, 200)]
                    J += [(cfg, "CR-adv", [a, c], y, s) for a in (0.5, 0.1, 0.02)]
                if me:
                    J += [(cfg, "MPC-ME", [m, R, c], y, s) for m in (1000, 2000, 4000) for R in (25, 50)]
                    J += [(cfg, "CR-ME", [2000, a, c], y, s) for a in (0.05, 0.01)]
    return J
STAGES["mon_parity"] = lambda: parity(MON)
STAGES["cum_parity"] = lambda: parity(BASE, me=False)
STAGES["fix_parity"] = lambda: parity(dict(MON, wcap="fixed"))
STAGES["ml_parity"] = lambda: [(cfg, c, [h, cr], y, s) for cr in (30, 150) for cfg in (CUM3, dict(MON, **MOD3)) for y in YEARS
                               for s in range(4) for c, hs in (("MPC-MILP", (0,)), ("CR-MILP", (0.5,)))
                               for h in hs]

# minimum-load pilot 2: run-end (accounting-period) horizon with weekly/monthly far blocks and the
# 3-piece minimum-load tail; training years, seed 0
PILOT_ML2 = [dict(R=0, b=0.0, hz="period", cw=14), dict(R=0, b=0.0, hz="period", cw=14, ml=3),
             dict(R=0, b=0.0, ml=3)]
STAGES["pilot_ml2"] = lambda: rmr2(CUM3, TRAIN, (0,), PILOT_ML2)


# non-anticipative tail purchases: monthly, training years, seeds 0-1
PILOT_NA = [dict(R=25, cres=30, na=-1, hz="period", nd=7, da=3), dict(R=25, cres=30, na=-1),
            dict(R=25, cres=30, na=7)]
STAGES["pilot_na"] = lambda: rmr2(MON, TRAIN, P4, PILOT_NA)

# ---- minimum-load families, final (NEW_ML / ml_*_family / ml_parity above were run only as pilots;
# the final tail uses the 3-piece sorted-deficit dead band).  All 12 minimum-load scenarios
# (4 seeds x 3 years).  Round-1 RMR-MILP members join the joint family in analyze_mr2.py.
ML_CUM2 = [dict(R=0, b=0.0, ml=3), dict(R=0, b=0.0, hz="period", cw=14), dict(R=0, b=0.0, hz="period", cw=14, ml=3)]
ML_MON2 = [dict(R=0, b=0.0, ml=3), dict(R=0, b=0.0, hz="period", nd=7, da=3),
           dict(R=0, b=0.0, hz="period", nd=7, da=3, ml=3)]
MON3 = dict(MON, **MOD3)
STAGES["ml_cum_family2"] = lambda: rmr2(CUM3, YEARS, range(4), ML_CUM2)
STAGES["ml_mon_family2"] = lambda: rmr2(MON3, YEARS, range(4), ML_MON2)
# baseline parity for minimum load: purchase-advance MILP planners (the strongest LP-cumulative baseline
# type) and the reserve-penalty grid for the conformal-reserve planners (R = 0 makes c_res irrelevant)
STAGES["ml_parity2"] = lambda: (
    [(CUM3, c, hp, y, s) for y in YEARS for s in range(4)
     for c, hp in (("MPC-adv", [0, 30]), ("CR-adv", [0.5, 30]), ("CR-MILP", [0.5, 30]))] +
    [(MON3, "CR-ME", [2000, a, 30], y, s) for y in YEARS for s in range(4) for a in (0.5, 0.3)])

# reversed job order of the running stages, so a second driver can share the work (cached JSONs are
# skipped at execution time; the two drivers meet in the middle)
for _k in ("ml_mon_family2", "ml_cum_family2", "ml_parity2", "cum_family", "fix_family", "fix_parity"):
    STAGES[_k + "_rev"] = (lambda k: (lambda: STAGES[k]()[::-1]))(_k)
# third driver for fix_family: jobs from the middle of the list outwards
STAGES["fix_family_mid"] = lambda: (lambda J: J[len(J) // 2:] + J[:len(J) // 2][::-1])(STAGES["fix_family"]())

# ---- attribution controls under minimum load --------------------------------------------------------
# (a) single deterministic climatology tail (pool C, K = 1; beta is inactive with one scenario)
ATT_CLIM_CUM = [dict(R=0, b=0.0, pool="C", **x) for x in (dict(), dict(ml=3), dict(hz="period", cw=14),
                                                          dict(hz="period", cw=14, ml=3))]
ATT_CLIM_MON = [dict(R=0, b=0.0, pool="C", **x) for x in (dict(), dict(ml=3), dict(hz="period", nd=7, da=3),
                                                          dict(hz="period", nd=7, da=3, ml=3))]
STAGES["att_clim"] = lambda: rmr2(CUM3, YEARS, range(4), ATT_CLIM_CUM) + rmr2(MON3, YEARS, range(4), ATT_CLIM_MON)
# (b) long deterministic hourly MILP-MPC, H = 96 / 120 (48-h forecasts, climatology beyond), R = 0 (the
# value selected in every fold by MPC-MILP and MPC-MILP-ME; R = 50 dropped for run time, about 20 min per run)
STAGES["att_long"] = lambda: (
    [(CUM3, "MPC-MILP-L", [H, R], y, s) for y in YEARS for s in range(4) for H in (96, 120) for R in (0,)] +
    [(MON3, "MPC-MILP-ME-L", [H, 2000, R], y, s) for y in YEARS for s in range(4) for H in (96, 120) for R in (0,)])
# generality: the published one-stack minimum-load configuration (n_mod = 1, 10 % minimum load,
# cumulative accounting; published baselines on 3 years x 2 seeds)
CUM1 = dict(BASE, n_mod=1, stack_min=0.1)
STAGES["single_stack"] = lambda: (rmr2(CUM1, YEARS, range(2), [dict(R=0, b=0.0), dict(R=0, b=0.5), dict(R=0, b=0.0, ml=3)])
                                  + [(CUM1, "PF-MR2", {}, y, s) for y in YEARS for s in range(2)])
for _k in ("att_clim", "att_long"):
    STAGES[_k + "_rev"] = (lambda k: (lambda: STAGES[k]()[::-1]))(_k)
STAGES["att_long_mid"] = lambda: (lambda J: J[len(J) // 2:] + J[:len(J) // 2][::-1])(STAGES["att_long"]())
FAMILY = {}
