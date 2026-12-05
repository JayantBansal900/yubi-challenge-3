import json
import math

import numpy as np

from mm import run
from mm.metrics import max_drawdown, mean_ci, paired_t, sharpe


def test_sharpe_of_flat_curve_is_zero():
    assert sharpe(np.zeros(100)) == 0.0


def test_sharpe_sign():
    up = np.cumsum(np.full(100, 1.0) + np.sin(np.arange(100)))
    assert sharpe(up) > 0
    assert sharpe(-up) < 0


def test_max_drawdown_known_curve():
    eq = np.array([1.0, 3.0, 2.0, 5.0, 1.0, 4.0])
    assert max_drawdown(eq) == 4.0
    assert max_drawdown(np.array([-2.0, -1.0])) == 2.0  # measured from the 0 start
    assert max_drawdown(np.array([])) == 0.0


def test_mean_ci_and_paired_t():
    m, ci = mean_ci([1.0, 2.0, 3.0])
    assert m == 2.0 and ci > 0
    d, t, w = paired_t([2.0, 3.0, 4.0], [1.0, 1.5, 3.5])
    assert d > 0 and t > 0 and math.isclose(w, 1.0)


def test_cli_end_to_end(tmp_path):
    rc = run.main(["--seeds", "1", "--steps", "200", "--oos", "1", "--arena-seeds", "1", "--out", str(tmp_path)])
    assert rc == 0
    data = json.loads((tmp_path / "benchmark.json").read_text(encoding="utf-8"))
    assert set(data["solo"]) == {"calm", "volatile", "trending", "toxic", "flash_crash", "regime_switch"}
    assert data["invariant_checks"] > 0
    assert "Arena" in (tmp_path / "benchmark.md").read_text(encoding="utf-8")
