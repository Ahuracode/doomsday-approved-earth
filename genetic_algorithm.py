"""Genetic algorithm that builds a new Earth from the best traits of many universes."""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from crossover import multi_parent_crossover
from earth import Earth
from fitness import FitnessFunction
from mutation import gaussian_mutation


@dataclass(frozen=True)
class GAConfig:
    population_size: int = 100
    generations: int = 100
    tournament_size: int = 3
    min_parents: int = 3
    max_parents: int = 5
    mutation_rate: float = 0.05
    mutation_sigma: float = 3.0
    max_mutation_drift: float = 5.0
    elitism: int = 2
    seed: int | None = 42

    def __post_init__(self) -> None:
        if self.population_size < 5:
            raise ValueError("population_size must be at least 5")
        if self.generations < 1:
            raise ValueError("generations must be at least 1")
        if not 2 <= self.min_parents <= self.max_parents <= self.population_size:
            raise ValueError("need 2 <= min_parents <= max_parents <= population_size")
        if not 1 <= self.tournament_size <= self.population_size:
            raise ValueError("tournament_size must be between 1 and population_size")
        if not 0 <= self.elitism < self.population_size:
            raise ValueError("elitism must be >= 0 and smaller than population_size")
        if not math.isfinite(self.mutation_rate) or not 0.0 <= self.mutation_rate <= 1.0:
            raise ValueError("mutation_rate must be between 0 and 1")
        if not math.isfinite(self.mutation_sigma) or self.mutation_sigma <= 0:
            raise ValueError("mutation_sigma must be a finite positive number")
        if not math.isfinite(self.max_mutation_drift) or self.max_mutation_drift < 0:
            raise ValueError("max_mutation_drift must be a finite non-negative number")


@dataclass(frozen=True)
class GenerationStats:
    generation: int
    best_fitness: float
    average_fitness: float
    worst_fitness: float
    best_new_earth_fitness: float | None

    def to_dict(self) -> dict[str, float | int | None]:
        def r(v: float | None) -> float | None:
            return None if v is None else round(v, 4)

        return {
            "generation": self.generation,
            "best_fitness": r(self.best_fitness),
            "average_fitness": r(self.average_fitness),
            "worst_fitness": r(self.worst_fitness),
            "best_new_earth_fitness": r(self.best_new_earth_fitness),
        }


@dataclass
class GAResult:
    originals: list[Earth]
    final_earth: Earth
    history: list[GenerationStats] = field(default_factory=list)
    generations_run: int = 0
    generations_to_best: int = 0
    evaluations: int = 0
    runtime_seconds: float = 0.0


class GeneticAlgorithm:
    def __init__(self, config: GAConfig, fitness: FitnessFunction, rng: np.random.Generator | None = None) -> None:
        self.config = config
        self.fitness = fitness
        self.rng = rng if rng is not None else np.random.default_rng(config.seed)
        # Generated Earths start above the original ids so large populations cannot collide.
        self._next_id = max(1001, config.population_size + 1)
        self._original_genes: np.ndarray | None = None

    # --- stages ----------------------------------------------------------------------
    def tournament_select(self, population: list[Earth]) -> Earth:
        size = min(self.config.tournament_size, len(population))
        idx = self.rng.choice(len(population), size, replace=False)
        return max((population[i] for i in idx), key=lambda e: e.fitness or 0.0)

    def select_parents(self, population: list[Earth]) -> list[Earth]:
        """``min_parents``..``max_parents`` distinct parents, each the winner of its own tournament.

        Already-chosen winners are removed from the pool for the next tournament, so a large
        tournament (up to the whole population) can never return the same parent twice.
        """
        k = int(self.rng.integers(self.config.min_parents, self.config.max_parents + 1))
        # Preserve identity: two population entries may be equal copies but distinct objects.
        pool = list(population)
        parents: list[Earth] = []
        while len(parents) < k:
            cand = self.tournament_select(pool)
            parents.append(cand)
            pool = [p for p in pool if p is not cand]
            if not pool and len(parents) < k:
                raise RuntimeError("population has fewer distinct parents than min_parents")
        return parents

    def make_child(self, population: list[Earth], generation: int) -> Earth:
        parents = self.select_parents(population)
        child = multi_parent_crossover(parents, self.rng, self._take_id(), generation)
        child = gaussian_mutation(
            child, self.rng, self.config.mutation_rate, self.config.mutation_sigma, self.config.max_mutation_drift
        )
        self.fitness.evaluate(child)
        return child

    def next_generation(self, population: list[Earth], generation: int) -> list[Earth]:
        ranked = sorted(population, key=lambda e: e.fitness or 0.0, reverse=True)
        new_pop = [e.copy() for e in ranked[: self.config.elitism]]
        while len(new_pop) < self.config.population_size:
            new_pop.append(self.make_child(population, generation))
        return new_pop

    # --- checks ----------------------------------------------------------------------
    def is_copy_of_original(self, earth: Earth) -> bool:
        if self._original_genes is None:
            raise RuntimeError("run() must be called before is_copy_of_original()")
        return bool(np.any(np.all(np.isclose(self._original_genes, earth.genes), axis=1)))

    def is_new_earth(self, earth: Earth) -> bool:
        """A real combination: generated, built from at least two universes, and not equal to any original."""
        return earth.generation > 0 and len(earth.source_universes()) >= 2 and not self.is_copy_of_original(earth)

    # --- main loop ---------------------------------------------------------------------
    def run(
        self,
        originals: list[Earth],
        on_generation: Callable[[GenerationStats], None] | None = None,
    ) -> GAResult:
        if len(originals) != self.config.population_size:
            raise ValueError("number of original Earths must equal population_size")
        start = time.perf_counter()
        start_evals = self.fitness.evaluations
        self._original_genes = np.array([e.genes for e in originals])
        for e in originals:
            self.fitness.evaluate(e)
        # Work on copies so the originals stay untouched for comparison.
        population = [e.copy() for e in originals]
        best_new: Earth | None = None
        best_new_gen = 0
        history: list[GenerationStats] = []
        for gen in range(self.config.generations + 1):
            if gen > 0:
                population = self.next_generation(population, gen)
            for e in population:
                if self.is_new_earth(e) and (best_new is None or (e.fitness or 0) > (best_new.fitness or 0)):
                    best_new, best_new_gen = e, gen
            scores = np.array([e.fitness or 0.0 for e in population])
            stats = GenerationStats(
                generation=gen,
                best_fitness=float(scores.max()),
                average_fitness=float(scores.mean()),
                worst_fitness=float(scores.min()),
                best_new_earth_fitness=None if best_new is None else best_new.fitness,
            )
            history.append(stats)
            if on_generation:
                on_generation(stats)
        if best_new is None:  # practically impossible with >=1 generation, but stay safe
            raise RuntimeError("no new combined Earth was produced; increase generations")
        final = best_new.copy()
        final.earth_id = 0
        return GAResult(
            originals=originals,
            final_earth=final,
            history=history,
            generations_run=self.config.generations,
            generations_to_best=best_new_gen,
            evaluations=self.fitness.evaluations - start_evals,
            runtime_seconds=time.perf_counter() - start,
        )

    def _take_id(self) -> int:
        self._next_id += 1
        return self._next_id - 1
