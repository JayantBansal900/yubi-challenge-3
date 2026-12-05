import numpy as np
import pytest

from mm.market import INFORMED, SCENARIOS, generate_path, random_scenario


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_path_is_deterministic_per_seed(name):
    a = generate_path(SCENARIOS[name], 500, 42)
    b = generate_path(SCENARIOS[name], 500, 42)
    c = generate_path(SCENARIOS[name], 500, 43)
    assert np.array_equal(a.value, b.value)
    assert a.kind == b.kind and a.size == b.size and a.tie == b.tie
    assert not np.array_equal(a.value, c.value)


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_public_book_is_well_formed(name):
    p = generate_path(SCENARIOS[name], 2000, 7)
    assert (p.public_ask > p.public_bid).all()
    assert (p.public_bid >= 1).all()
    assert (p.value > 0).all()
    assert np.isfinite(p.value).all()
    assert p.public_bid.dtype.kind == "i"


def test_event_layout_is_consistent():
    p = generate_path(SCENARIOS["regime_switch"], 1500, 3)
    assert p.start[0] == 0 and p.start[-1] == len(p.kind)
    assert all(x <= y for x, y in zip(p.start, p.start[1:]))
    n = len(p.kind)
    assert len(p.size) == len(p.patience) == len(p.tie) == len(p.info_target) == len(p.side_hint) == n
    assert all(s >= 1 for s in p.size)
    assert all(0.0 <= u < 1.0 for u in p.tie)
    # informed traders carry a finite look-ahead target
    assert all(np.isfinite(p.info_target[i]) for i in range(n) if p.kind[i] == INFORMED)


def test_regime_switching_visits_several_regimes():
    p = generate_path(SCENARIOS["regime_switch"], 3000, 1)
    assert len(set(p.regime_idx.tolist())) >= 2


@pytest.mark.parametrize("seed", range(10))
def test_random_scenarios_are_valid(seed):
    scn = random_scenario(seed)
    p = generate_path(scn, 300, seed)
    assert (p.public_ask > p.public_bid).all()
    assert np.isfinite(p.value).all()


def test_rejects_empty_episode():
    with pytest.raises(ValueError):
        generate_path(SCENARIOS["calm"], 0, 0)
