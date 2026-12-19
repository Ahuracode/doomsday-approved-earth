import numpy as np
import pytest

from crossover import multi_parent_crossover
from earth import N_GENES, Earth
from mutation import gaussian_mutation


def parent(i, value):
    return Earth(i, np.full(N_GENES, float(value)), np.full(N_GENES, i))


def test_crossover_inherits_each_gene_from_a_parent_and_tracks_origin():
    parents = [parent(i, i * 10) for i in range(1, 6)]
    rng = np.random.default_rng(0)
    for _ in range(50):
        child = multi_parent_crossover(parents, rng, 1001, 1)
        for g, o in zip(child.genes, child.origins, strict=True):
            assert g == o * 10  # the value matches the parent it says it came from


def test_crossover_mixes_several_parents():
    parents = [parent(i, i) for i in range(1, 6)]
    child = multi_parent_crossover(parents, np.random.default_rng(3), 1001, 1)
    assert len(child.source_universes()) >= 3


def test_crossover_keeps_deep_origin():
    # A parent that itself came from Earth 7 passes "Earth 7" on, not its own id.
    p = Earth(1500, np.full(N_GENES, 50.0), np.full(N_GENES, 7), generation=3)
    q = Earth(1501, np.full(N_GENES, 51.0), np.full(N_GENES, 8), generation=3)
    child = multi_parent_crossover([p, q], np.random.default_rng(0), 1502, 4)
    assert set(child.source_universes()) <= {7, 8}
    assert 7 in child.source_universes()


def test_crossover_needs_parents():
    with pytest.raises(ValueError):
        multi_parent_crossover([parent(1, 1)], np.random.default_rng(0), 2, 1)


def test_mutation_bounds_and_drift():
    rng = np.random.default_rng(0)
    for start in (0.0, 100.0, 50.0):
        e = parent(1, start)
        for _ in range(100):
            e = gaussian_mutation(e, rng, rate=1.0, sigma=50.0, max_drift=10.0)
            assert e.genes.min() >= 0 and e.genes.max() <= 100
            assert np.all(np.abs(e.genes - start) <= 10.0 + 1e-9)
            assert np.allclose(e.genes - e.mutation_delta, start)


def test_mutation_rate_zero_is_identity():
    e = parent(1, 40)
    assert gaussian_mutation(e, np.random.default_rng(0), rate=0.0, sigma=5.0) is e


def test_mutation_keeps_origin():
    e = parent(9, 40)
    m = gaussian_mutation(e, np.random.default_rng(0), rate=1.0, sigma=5.0)
    assert np.all(m.origins == 9)


def test_mutation_default_drift_matches_cli_default():
    import inspect

    assert inspect.signature(gaussian_mutation).parameters["max_drift"].default == 5.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"rate": float("nan")},
        {"rate": -0.1},
        {"sigma": float("nan")},
        {"sigma": 0.0},
        {"max_drift": float("nan")},
        {"max_drift": -1.0},
    ],
)
def test_mutation_rejects_invalid_parameters(kwargs):
    params = {"rate": 0.5, "sigma": 3.0, "max_drift": 5.0, **kwargs}
    with pytest.raises(ValueError):
        gaussian_mutation(parent(1, 40), np.random.default_rng(0), **params)
