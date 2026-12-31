"""Smoke test of the reproduction artifact: inputs and cached results are present and
unchanged, and the main-text tables regenerate exactly from the cached results."""
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from check_artifact import check, read_manifest, sha256   # noqa: E402


def test_inputs_and_cached_results_complete():
    assert check(["data"]), "input data missing or changed (see data/README.md)"
    assert check(["results"]), "cached results missing or changed"


@pytest.mark.slow
def test_main_tables_regenerate(tmp_path):
    """Copy the repository, regenerate the main-text tables there and compare checksums."""
    dst = tmp_path / "repo"
    shutil.copytree(ROOT, dst, ignore=shutil.ignore_patterns(".git", "__pycache__"))
    for p in (dst / "paper").glob("*.tex"):
        p.unlink()
    for script in ("analyze_v16.py", "analyze_v18.py", "tables_main.py", "tables_v18.py", "analyze_mr.py",
                   "analyze_mr2.py", "tables_indicators.py", "analyze_tariff.py", "tables_supp.py"):
        subprocess.run([sys.executable, script], cwd=dst / "src", check=True,
                       stdout=subprocess.DEVNULL)
    ref = {rel: d for g, d, rel in read_manifest() if g == "tables"}
    bad = [rel for rel, d in ref.items() if not (dst / rel).exists() or sha256(dst / rel) != d]
    assert not bad, f"tables differ from the article: {bad}"
