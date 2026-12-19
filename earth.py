"""Parallel Earths as chromosomes.

SIMULATED DATA: every value in this project is randomly generated for teaching purposes.
None of it describes a real planet or real scientific measurements.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

BENEFICIAL_GENES: tuple[str, ...] = (
    "air_quality",
    "water_quality",
    "biodiversity",
    "renewable_energy",
    "medical_technology",
    "education",
    "food_security",
    "scientific_advancement",
    "social_cooperation",
    "economic_stability",
)
HARMFUL_GENES: tuple[str, ...] = (
    "air_pollution",
    "toxic_chemicals",
    "water_contamination",
    "hazardous_waste",
    "greenhouse_gas_emissions",
    "deforestation",
)
GENE_NAMES: tuple[str, ...] = BENEFICIAL_GENES + HARMFUL_GENES
N_GENES: int = len(GENE_NAMES)
N_BENEFICIAL: int = len(BENEFICIAL_GENES)
GENE_MIN: float = 0.0
GENE_MAX: float = 100.0

SIMULATION_NOTICE = (
    "SIMULATED DATA: all Earths and values are randomly generated for an educational "
    "genetic-algorithm demo, not real scientific data."
)


def gene_label(name: str) -> str:
    return name.replace("_", " ").title()


def is_harmful(name: str) -> bool:
    return name in HARMFUL_GENES


@dataclass(eq=False)
class Earth:
    """One Earth.

    ``genes`` holds the 16 characteristics (0..100). ``origins[i]`` is the id of the
    original Earth that gene ``i`` was inherited from, and ``mutation_delta[i]`` is how much
    mutation has changed it since it left that Earth. An original Earth has origins equal to
    its own id everywhere and no mutation.
    """

    earth_id: int
    genes: np.ndarray
    origins: np.ndarray
    mutation_delta: np.ndarray = field(default_factory=lambda: np.zeros(N_GENES))
    generation: int = 0
    fitness: float | None = None

    def __post_init__(self) -> None:
        self.genes = np.asarray(self.genes, dtype=float)
        self.origins = np.asarray(self.origins, dtype=int)
        self.mutation_delta = np.asarray(self.mutation_delta, dtype=float)
        for name, arr in (("genes", self.genes), ("origins", self.origins), ("mutation_delta", self.mutation_delta)):
            if arr.shape != (N_GENES,):
                raise ValueError(f"{name} must have {N_GENES} values, got shape {arr.shape}")
        if not np.all(np.isfinite(self.genes)):
            raise ValueError("gene values must be finite numbers")
        if not np.all(np.isfinite(self.mutation_delta)):
            raise ValueError("mutation_delta values must be finite numbers")
        if np.any(self.origins < 1):
            raise ValueError("origins must be positive Earth ids")
        if np.any(self.genes < GENE_MIN) or np.any(self.genes > GENE_MAX):
            raise ValueError("gene values must stay within 0..100")

    @property
    def is_original(self) -> bool:
        return self.generation == 0 and bool(np.all(self.origins == self.earth_id))

    @property
    def beneficial(self) -> np.ndarray:
        return self.genes[:N_BENEFICIAL]

    @property
    def harmful(self) -> np.ndarray:
        return self.genes[N_BENEFICIAL:]

    def source_universes(self) -> list[int]:
        return sorted(set(int(o) for o in self.origins))

    def copy(self) -> Earth:
        return Earth(
            self.earth_id,
            self.genes.copy(),
            self.origins.copy(),
            self.mutation_delta.copy(),
            self.generation,
            self.fitness,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "earth_id": self.earth_id,
            "generation": self.generation,
            "fitness": None if self.fitness is None else round(self.fitness, 4),
            "genes": {n: round(float(v), 3) for n, v in zip(GENE_NAMES, self.genes, strict=True)},
            "origins": {n: int(o) for n, o in zip(GENE_NAMES, self.origins, strict=True)},
            "mutation_delta": {n: round(float(d), 3) for n, d in zip(GENE_NAMES, self.mutation_delta, strict=True)},
        }


def generate_original_earths(count: int, rng: np.random.Generator, noise: float = 12.0) -> list[Earth]:
    """Create ``count`` original Earths, each with a unique gene combination.

    Every Earth gets a hidden "overall condition" between 0 and 1. Healthy Earths lean
    towards high beneficial and low harmful values, polluted Earths the other way, and
    each gene adds independent noise, so every Earth is strong in some areas and weak in others.
    """
    if count < 1:
        raise ValueError("count must be at least 1")
    earths: list[Earth] = []
    seen: set[tuple[float, ...]] = set()
    while len(earths) < count:
        condition = rng.beta(2.0, 2.0)
        beneficial = rng.normal(10.0 + condition * 80.0, noise, N_BENEFICIAL)
        harmful = rng.normal(90.0 - condition * 80.0, noise, N_GENES - N_BENEFICIAL)
        genes = np.round(np.clip(np.concatenate([beneficial, harmful]), GENE_MIN, GENE_MAX), 2)
        key = tuple(genes.tolist())
        if key in seen:  # guarantee uniqueness
            continue
        seen.add(key)
        earth_id = len(earths) + 1
        earths.append(Earth(earth_id, genes, np.full(N_GENES, earth_id)))
    return earths


def average_earth(earths: list[Earth]) -> np.ndarray:
    return np.mean([e.genes for e in earths], axis=0)
