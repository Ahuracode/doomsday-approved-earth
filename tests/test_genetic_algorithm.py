import numpy as np
import pytest

from earth import average_earth, generate_original_earths
from fitness import FitnessFunction
from genetic_algorithm import GAConfig, GeneticAlgorithm


def run(seed=42, **kw):
    cfg = GAConfig(seed=seed, **kw)
    rng = np.random.default_rng(seed)
    originals = generate_original_earths(cfg.population_size, rng)
    snapshot = [e.genes.copy() for e in originals]
    ga = GeneticAlgorithm(cfg, FitnessFunction(), rng)
    return ga, ga.run(originals), snapshot


def test_full_default_run():
    ga, result, snapshot = run()
    assert len(result.originals) == 100
    assert len(result.history) == 101
    assert result.evaluations == 100 + 100 * 98
    final = result.final_earth
    # Final Earth is a real combination, not a copy.
    assert len(final.source_universes()) >= 3
    assert not ga.is_copy_of_original(final)
    # Better than the average and the best original Earth.
    best_original = max(e.fitness for e in result.originals)
    assert final.fitness > best_original
    assert final.fitness > np.mean([e.fitness for e in result.originals])
    # Harmful traits are minimized compared with the average original.
    assert final.harmful.mean() < average_earth(result.originals)[10:].mean()
    # Originals are preserved untouched.
    assert all(np.array_equal(e.genes, s) for e, s in zip(result.originals, snapshot, strict=True))
    assert 0 <= result.generations_to_best <= 100
    assert final.genes.min() >= 0 and final.genes.max() <= 100


def test_origins_point_to_real_values():
    _, result, _ = run(seed=3, generations=30)
    final = result.final_earth
    for i, (g, o, d) in enumerate(zip(final.genes, final.origins, final.mutation_delta, strict=True)):
        source_value = result.originals[int(o) - 1].genes[i]
        assert g == pytest.approx(np.clip(source_value + d, 0, 100))


def test_best_fitness_never_drops_with_elitism():
    _, result, _ = run(seed=1, generations=40)
    best = [s.best_fitness for s in result.history]
    assert best == sorted(best)


def test_parent_selection_size():
    ga, _, _ = run(seed=0, generations=1)
    rng_pop = generate_original_earths(100, np.random.default_rng(9))
    for e in rng_pop:
        ga.fitness.evaluate(e)
    for _ in range(50):
        parents = ga.select_parents(rng_pop)
        assert 3 <= len(parents) <= 5
        assert len({id(p) for p in parents}) == len(parents)


def test_reproducible():
    _, a, _ = run(seed=11, generations=20)
    _, b, _ = run(seed=11, generations=20)
    assert np.array_equal(a.final_earth.genes, b.final_earth.genes)
    assert np.array_equal(a.final_earth.origins, b.final_earth.origins)


def test_invalid_config():
    with pytest.raises(ValueError):
        GAConfig(min_parents=6, max_parents=5)
    with pytest.raises(ValueError):
        GAConfig(elitism=100)
    with pytest.raises(ValueError):
        GAConfig(mutation_sigma=float("nan"))
    with pytest.raises(ValueError):
        GAConfig(max_mutation_drift=float("nan"))


def test_full_tournament_size_still_selects_distinct_parents():
    # tournament_size == population_size used to crash with
    # "multi-parent crossover needs at least 2 parents".
    _, result, _ = run(seed=7, tournament_size=100, generations=3, elitism=0)
    assert result.final_earth.fitness is not None


def test_select_parents_returns_min_parents_even_with_large_tournament():
    ga, _, _ = run(seed=0, generations=1)
    pop = generate_original_earths(5, np.random.default_rng(9))
    cfg = GAConfig(population_size=5, generations=1, tournament_size=5, min_parents=5, max_parents=5, elitism=0)
    ga = GeneticAlgorithm(cfg, FitnessFunction(), np.random.default_rng(0))
    for e in pop:
        ga.fitness.evaluate(e)
    for _ in range(20):
        parents = ga.select_parents(pop)
        assert len(parents) == 5
        assert len({id(p) for p in parents}) == 5


def test_large_population_does_not_collide_with_original_ids():
    cfg = GAConfig(population_size=1500, generations=1, min_parents=2, max_parents=3, tournament_size=3, elitism=1)
    rng = np.random.default_rng(0)
    originals = generate_original_earths(cfg.population_size, rng)
    ga = GeneticAlgorithm(cfg, FitnessFunction(), rng)
    ga._original_genes = np.array([e.genes for e in originals])
    for e in originals:
        ga.fitness.evaluate(e)
    child = ga.make_child(originals, 1)
    assert child.earth_id > cfg.population_size  # never collides with original ids 1..1500
