import numpy as np
import pytest

from earth import GENE_NAMES, N_GENES, Earth, generate_original_earths


def test_generates_100_unique_earths_in_range():
    earths = generate_original_earths(100, np.random.default_rng(1))
    assert len(earths) == 100
    genes = np.array([e.genes for e in earths])
    assert genes.min() >= 0 and genes.max() <= 100
    assert len({tuple(g) for g in genes}) == 100
    assert [e.earth_id for e in earths] == list(range(1, 101))
    assert all(e.is_original and e.source_universes() == [e.earth_id] for e in earths)


def test_earths_are_diverse_clean_and_polluted():
    earths = generate_original_earths(100, np.random.default_rng(2))
    benefit = np.array([e.beneficial.mean() for e in earths])
    assert benefit.min() < 35 and benefit.max() > 65


def test_earth_rejects_bad_values():
    with pytest.raises(ValueError):
        Earth(1, np.full(N_GENES, 101.0), np.ones(N_GENES))
    with pytest.raises(ValueError):
        Earth(1, np.full(N_GENES, np.nan), np.ones(N_GENES))
    with pytest.raises(ValueError):
        Earth(1, np.zeros(3), np.ones(3))


def test_earth_is_not_lie_comparable_but_supports_copy():
    e = generate_original_earths(1, np.random.default_rng(0))[0]
    copy = e.copy()
    assert copy is not e
    assert np.array_equal(copy.genes, e.genes)
    # eq=False on purpose: ndarray equality would raise "truth value is ambiguous".
    assert (e == copy) is False


def test_to_dict_contains_all_genes():
    e = generate_original_earths(1, np.random.default_rng(0))[0]
    d = e.to_dict()
    assert set(d["genes"]) == set(GENE_NAMES) == set(d["origins"])


def test_same_seed_same_earths():
    a = generate_original_earths(10, np.random.default_rng(5))
    b = generate_original_earths(10, np.random.default_rng(5))
    assert all(np.array_equal(x.genes, y.genes) for x, y in zip(a, b, strict=True))
