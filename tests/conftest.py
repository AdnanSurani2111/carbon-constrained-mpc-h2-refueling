"""Skip the tests that need the input data or the cached results when they are not present.

The public code repository does not redistribute the input data (see data/README.md).
After the two data files have been downloaded and placed in data/, the model tests run.
The artifact test also needs the cached simulation results in outputs/.
"""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = [ROOT / "data" / "hamdeok_sales.xlsx", ROOT / "data" / "kpx_wind.csv"]
RUNS = ROOT / "outputs" / "runs"


def pytest_collection_modifyitems(config, items):
    data_missing = [p.name for p in DATA if not p.exists()]
    runs_missing = not RUNS.is_dir() or not any(RUNS.glob("*.json"))
    for item in items:
        if data_missing and not any(k in item.name for k in ("conformal_quantile_coverage",
                                                              "conformal_reserve_exact_rank", "tariff_schedules")):
            item.add_marker(pytest.mark.skip(
                reason=f"input data not found ({', '.join(data_missing)}); see data/README.md"))
        elif runs_missing and item.module.__name__.endswith("test_artifact"):
            item.add_marker(pytest.mark.skip(reason="cached results in outputs/ not present"))
