import numpy as np
import pytest

from earth import N_BENEFICIAL, N_GENES, Earth
from fitness import FitnessConfig, FitnessFunction


def earth(beneficial, harmful):
    genes = np.array([beneficial] * N_BENEFICIAL + [harmful] * (N_GENES - N_BENEFICIAL), dtype=float)
    return Earth(1, genes, np.ones(N_GENES))


def test_extremes():
    f = FitnessFunction()
    assert f.evaluate(earth(100, 0)) == pytest.approx(100)
    assert f.evaluate(earth(0, 100)) == pytest.approx(0)


def test_65_35_split():
    f = FitnessFunction()
    assert f.breakdown(earth(100, 100)).fitness == pytest.approx(65)
    assert f.breakdown(earth(0, 0)).fitness == pytest.approx(35)


def test_beneficial_raises_and_harmful_lowers():
    f = FitnessFunction()
    base = earth(50, 50)
    up = base.genes.copy()
    up[0] = 90
    worse = base.genes.copy()
    worse[-1] = 90
    s0 = f.breakdown_genes(base.genes).fitness
    assert f.breakdown_genes(up).fitness > s0 > f.breakdown_genes(worse).fitness


def test_scores_in_range_for_random_earths():
    f = FitnessFunction()
    rng = np.random.default_rng(0)
    for _ in range(500):
        b = f.breakdown_genes(rng.uniform(0, 100, N_GENES))
        assert 0 <= b.fitness <= 100 and 0 <= b.beneficial_score <= 100 and 0 <= b.harm_score <= 100


def test_configurable_weights():
    cfg = FitnessConfig()
    weights = dict(cfg.beneficial_weights, air_quality=10.0)
    heavy = FitnessFunction(FitnessConfig(beneficial_weights=weights))
    genes = earth(50, 50).genes.copy()
    genes[0] = 100  # air quality
    assert heavy.breakdown_genes(genes).fitness > FitnessFunction().breakdown_genes(genes).fitness


def test_invalid_config():
    with pytest.raises(ValueError):
        FitnessConfig(beneficial_share=0.7, harmful_share=0.4)
    with pytest.raises(ValueError):
        FitnessConfig(beneficial_weights={"air_quality": 1.0})


def test_nan_and_inf_are_rejected():
    with pytest.raises(ValueError):
        FitnessConfig(beneficial_share=float("nan"), harmful_share=float("nan"))
    with pytest.raises(ValueError):
        FitnessConfig(beneficial_share=float("inf"), harmful_share=-float("inf"))
    bad_weights = {**FitnessConfig().beneficial_weights, "air_quality": float("nan")}
    with pytest.raises(ValueError):
        FitnessConfig(beneficial_weights=bad_weights)


def test_evaluation_counter():
    f = FitnessFunction()
    f.breakdown(earth(1, 1))
    f.evaluate(earth(1, 1))
    assert f.evaluations == 1
