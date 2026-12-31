# Model summary

**Demand reconstruction (`src/data.py: sample_events`).** For every day, the measured commercial and passenger fill
counts give the number of events. Sizes are drawn from class-truncated gamma laws (passenger [0.5, 6] kg, commercial
(6, 40] kg) and rescaled by one daily factor under the class bounds (bisection) so that the day's total equals the
measured sales. Daily total, both counts and the class limits therefore hold jointly. Arrival hours follow an assumed
hour-of-day intensity; minutes are uniform within the hour.

**Plant (per hour t, `src/system.py: Plant.step`).** The controller commits a grid import g0. The carbon guard limits
it to g_allow = max(0, (CI_cap*H - EF*G) / (EF - CI_cap/k_e)), where G and H are the grid energy and hydrogen of the
accounting period of hour t (cumulative, or the calendar month; a new month starts empty). The electrolyser absorbs all
available wind within its rating and the free tank volume; produced hydrogen always enters the tank; unabsorbed wind is
curtailed; the grid import is reduced before wind if the tank is full; fills are served down to the heel S_min.
Optional: a minimum stable load (`h_min_frac`, `h_min_mode` = idle or grid top-up), applied in the plant only.

**Event-level plant (`EventPlant`).** Same hourly decisions and guard; production accrues minute by minute and each
fill is served at its arrival minute from the inventory then available (partial fills are counted as incomplete).

**CR-MPC (`src/controllers.py`).** Every hour a 48-h LP minimises grid cost + unmet-demand penalty + reserve-shortfall
penalty - terminal storage value, subject to energy balance, demand split, storage dynamics, bounds, a soft reserve
S_k >= S_min + R_{t,k} and the carbon budget at EVERY horizon prefix in the form of the plant guard
(EF(G + sum_{j<=k} g_j) <= CI(H + sum_{j<k} h_j + g_k/k_e)); under monthly accounting the steps after a month boundary
start an empty account. A 1e-3 KRW/kWh-per-step tie-break defers purchases among equal-price hours (`tie=-1` advances
them). R_{t,k} is the rolling split-conformal (1-alpha) quantile of cumulative net-supply forecast errors over the last
28 days of fully realized issue times, refreshed daily. `InventoryCRMPC` calibrates instead on the realized open-loop
inventory errors of the controller's own past plans (`replay_plan`).

**Solver.** Each controller keeps one persistent HiGHS model (`highspy`) per month-boundary position and updates costs,
bounds and right-hand sides every hour (warm-started dual simplex). Without `highspy` the code falls back to
`scipy.optimize.linprog`, which gives identical commitments.

**Bounds.** Both offline LPs minimise J = sum(pi g + c_u u) - V_T (S_T - S_0) over the whole run from the common
initial state. `offline_lp_prefix` imposes the guard's carbon rows at every hour (every executed trajectory is feasible,
so it is a valid lower bound on every controller's J); `offline_lp` imposes only accounting-period totals (relaxed).

**Scenario MPC.** Two-stage LP with N scenarios built from jointly sampled historical wind and demand error
trajectories; only the current-hour grid import is shared.

## Additions in the v18 revision

* **Carbon formulations.** `Params.guard_mode = "wind"` credits the hydrogen that the
  hour's realized wind can produce (within rating and free tank volume) in the plant
  guard, and the planner and the offline bound then impose Eq. (1) at every hour
  (`C_t <= 0`). The relaxed bound (`offline_lp`) enforces only the period total
  (period-end formulation). Hourly enforcement is the least restrictive online rule
  that guarantees compliance when future wind can be zero.
* **Minimum stable load.** `Params.n_mod` equal modules with per-module minimum load
  `stack_min <= 0.5` give the feasible production set {0} U [stack_min*h_max/n_mod, h_max].
  The plant cannot produce in the dead band: it tops up a committed grid import to the
  minimum load when the guard and tank allow, otherwise it idles (wind curtailed).
  `MPC(..., milp=True, H_int=12)` adds on/off binaries over the first 12 leads;
  `offline_milp` is the whole-run MILP bound and reports the HiGHS dual bound.
* **Chronological forecasts.** `build(..., fc="chrono")` uses wind models and
  climatology trained only on data before 1 November 2022.
* **Scenario-MPC streams.** SMPC hyper-parameter `[N, k]` uses the k-th independent
  scenario-sampling stream.

**Maximum-service bound.** Lexicographic: stage 1 minimises unmet demand in the scoring window; stage 2 minimises J
with unmet demand held within 1e-6 relative plus 1e-3 kg of the stage-1 minimum. Final inventory is constrained to at
least the cost-optimal bound's endpoint (`ST`) or to S0 (`S0`), so that service cannot be raised by emptying the tank.

**Split-inventory bound.** Plant and station tanks of (S_max - split_cap * split_delay)/2 each, transfer of at most
`split_cap` kg/h arriving after `split_delay` h, demand served from the station tank only, heel and S0 split equally,
nothing in transit at the start, hydrogen in transit at the end counted as final inventory. The configuration is an
assumed sensitivity, not the actual plant-station logistics.

**Non-electricity headroom.** `Params.CI_cap` is the electricity allowance per kg produced; `CI_cap = 4 - CI_other`
reserves CI_other for other emissions in every carbon row.
