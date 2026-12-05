"""End to end: the two command-line scripts, run the way the README says to run them."""

import subprocess
import sys
from pathlib import Path

import pandas as pd

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _run(script: str, *args: str) -> None:
    result = subprocess.run(
        [sys.executable, str(SCRIPTS / script), *args], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def test_sweep_then_plots(tmp_path):
    _run(
        "run_sweep.py",
        "--out",
        str(tmp_path),
        "--half-spreads",
        "0.5",
        "1.0",
        "--informed-fractions",
        "0",
        "0.5",
        "--n-paths",
        "3",
    )
    summary = pd.read_csv(tmp_path / "summary.csv")
    paths = pd.read_csv(tmp_path / "paths.csv")
    assert len(summary) == 4  # 2 half-spreads x 2 informed fractions
    assert len(paths) == 4 * 3

    _run("make_plots.py", "--results", str(tmp_path), "--half-spread", "1.0")
    for name in ("frontier", "inventory_histograms", "pnl_comparison", "adverse_selection"):
        assert (tmp_path / f"{name}.png").stat().st_size > 0
