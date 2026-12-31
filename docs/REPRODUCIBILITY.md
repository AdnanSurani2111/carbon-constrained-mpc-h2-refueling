# Reproducibility notes

* Python 3.10 or newer (developed with 3.13; tested with SciPy 1.18.1, HiGHS 1.15 via `highspy`, LightGBM 4.7.0, pandas 3.0).
* `python scripts/check_artifact.py` checks the input data and the cached results against `MANIFEST.sha256`.
  `reproduce.py` runs the same check first and stops with a list of missing files if anything is absent.
* `python reproduce.py` regenerates all tables (`paper/`) and
  `outputs/v16_summary.json` and `outputs/v18_summary.json` from the cached results in a few minutes, and then
  compares the regenerated tables with the checksums of the tables used in the article. The first call trains and
  caches the wind forecasters (`outputs/cache/`, about 35 s per resource year).
* `python reproduce.py --rerun` recomputes any simulation whose result file is missing. On the 2-vCPU instance used for
  the paper one 257-day LP-MPC run took about 4 s, an event-level run about 6 s and a scenario-MPC (N=10) run about
  30 s; all stages (29,982 runs) take several days with `H2_NJOBS=2`, most of it in the minimum-load MILP stages (`milp`, `milp_monthly`, `milp_cum3`). Every stage resumes from the result files already present, so an interrupted run can simply be restarted. With more cores set `H2_NJOBS`.
* Each MPC keeps one persistent HiGHS model and updates costs, bounds and right-hand sides every hour (warm-started
  dual simplex). Without `highspy` the code falls back to `scipy.optimize.linprog`; commitments are identical because
  ties between equal-price hours are broken deterministically (`tie=+1` defers, `tie=-1` advances purchases).
* LightGBM uses 2 threads inside each worker so that forecasts are bit-for-bit reproducible across machines.
* `python benchmark_runtime.py` times one scenario on the current machine and stores the machine description.
* The repository holds code only. The input data are downloaded as described in `data/README.md`, and
  `python reproduce.py --rerun` writes one JSON metrics file per run to `outputs/runs/` and hourly trajectories (`*.csv.gz`). `MANIFEST.sha256` lists the checksums of the data, results and tables of the article.
