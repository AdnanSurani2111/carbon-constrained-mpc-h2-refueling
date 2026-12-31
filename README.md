# Carbon-constrained MPC of wind-based hydrogen production for a refueling station

Simulation and analysis code for the article

> M. A. Ejaz, S. S. A. Naqvi, M. A. Khan, M. Faseeh, D.-H. Kim. *Carbon-constrained model predictive
> control of wind-based hydrogen production for a refueling station: storage reserves, accounting
> periods and operating limits.* Submitted to *Sustainable Energy Technologies and Assessments*, 2026.

The code schedules grid-assisted wind-based hydrogen production at the 3.3 MW Haengwon electrolysis
site on Jeju Island, Republic of Korea, which supplies the Hamdeok refueling station by tube trailer,
under a per-kilogram carbon-intensity limit with monthly or cumulative carbon accounting. The model
pools the site buffer, trailers and station tank into one inventory. It contains:

* the reconstruction of hourly filling events from daily station records;
* causal wind forecasts (persistence, climatology, blend, per-lead LightGBM) and demand forecasts;
* the hourly plant with the carbon guard, and an event-level plant that serves each fill at its
  arrival time;
* the controllers: rule-based (RB-React, RB-TOU), 48-h LP-MPC with a constant reserve, quantile and
  scenario MPC, MPC with a conformal storage reserve (CR-MPC), perfect-forecast MPC, minimum-load
  MILP-MPC and the period-aware multi-resolution planner (RMR-MPC);
* perfect-information bounds for three formulations of the carbon constraint, a service-maximizing
  bound, a split-inventory bound and a mixed-integer bound for the minimum-load study;
* leave-one-year-out setting selection, statistics, and the scripts that write the tables of the
  article.

The input data are public but are **not included**; see [Data](#data).

## Installation

Python 3.10 or newer.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt         # requirements-lock.txt pins the versions used for the article
```

or `conda env create -f environment.yml`.

## Data

Download the two files listed in [`data/README.md`](data/README.md) from the Public Data Portal of the
Republic of Korea (Korea Gas Technology Corporation station sales, dataset 15150250; Korea Power
Exchange hourly Jeju wind, dataset 15127502) and save them in `data/` under the names given there.
Then check them against the checksums of the files used in the article:

```bash
python scripts/check_artifact.py --data-only
```

## Running

```bash
python -m pytest -q                       # unit tests (skipped until the data are in data/)
python reproduce.py --rerun               # all simulation stages, then the tables
python reproduce.py --rerun --stages rev monthly   # selected stages only
python src/run_mr.py STAGE                # period-aware planner, first design round
python src/run_mr2.py STAGE               # period-aware planner, second design round (stages in src/stages_mr2.py)
python benchmark_runtime.py               # time one scenario on this machine
```

Simulations run in parallel worker processes; set `H2_NJOBS` (main stages) or `H2_PROCS`
(`run_mr2.py`) to the number of processes. All stages together take several days on two cores,
most of it in the minimum-load MILP stages. Every stage resumes from the result files already
written, so an interrupted run can be restarted. After the simulations, `python reproduce.py`
rebuilds the tables (`paper/`) and compares them with the checksums in
`MANIFEST.sha256`.

## Layout

| Path | Content |
|---|---|
| `src/data.py` | Station records, class-preserving event reconstruction, KPX resource years |
| `src/forecast.py`, `src/forecast_eval.py` | Wind and demand forecasts and their evaluation |
| `src/system.py` | Parameters, time-of-use tariff, carbon guard, minimum load, hourly and event-level plant |
| `src/controllers.py` | Rule-based controllers, LP-MPC and MILP-MPC, conformal reserve, scenario MPC, offline bounds |
| `src/mr_mpc.py`, `src/mr_mpc2.py` | Period-aware multi-resolution planner (RMR-MPC) |
| `src/experiment.py`, `src/run_experiments.py` | Scenario construction and the simulation stages |
| `src/run_mr.py`, `src/run_mr2.py`, `src/stages_mr2.py` | Simulation stages of the period-aware planner |
| `src/analyze_*.py`, `src/tables_*.py` | Leave-one-year-out selection, statistics and LaTeX tables (`analyze_tariff.py`: industrial (Gap) II against (Eul) tariff) |
| `src/table_style.py` | Marks the proposed methods (CR-MPC, RMR-MPC) in the tables and sets their best values in bold |
| `src/tiebreak_check.py`, `src/minload_diag.py` | Tie-break optimality and minimum-load diagnostics |
| `src/analog_skill2.py` | Skill of the analog wind scenarios used by the period-aware planner |
| `tests/` | Reconstruction, mass balance, carbon guard and planner consistency, month-boundary resets, minimum load, conformal rank, bound validity, table regeneration |
| `scripts/` | Checksum verification (`check_artifact.py`) and manifest tools |
| `docs/` | Model description, data and parameter sources, reproducibility notes |

## Reproducibility

Forecasts are causal, and all settings are selected leave-one-year-out. Seeds are fixed per wind
year and demand realization (`seed = 1000 * year + realization`). Each MPC keeps one warm-started
HiGHS model; ties between equal-price hours are broken deterministically. See
[`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) for versions and runtimes.

## Citation

See [`CITATION.cff`](CITATION.cff).

## License

Code: MIT (see [`LICENSE`](LICENSE)). The input data remain subject to the terms of their providers.
