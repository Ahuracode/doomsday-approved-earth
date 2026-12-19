"""Configurable fitness: beneficial genes raise the score, harmful genes lower it."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from earth import BENEFICIAL_GENES, HARMFUL_GENES, N_BENEFICIAL, Earth


def _equal(names: tuple[str, ...]) -> dict[str, float]:
    return {n: 1.0 for n in names}


@dataclass(frozen=True)
class FitnessConfig:
    """``beneficial_share`` and ``harmful_share`` must sum to 1. Gene weights are relative
    and are normalized inside each group, so ``{"air_quality": 2}`` means "twice as important"."""

    beneficial_share: float = 0.65
    harmful_share: float = 0.35
    beneficial_weights: dict[str, float] = field(default_factory=lambda: _equal(BENEFICIAL_GENES))
    harmful_weights: dict[str, float] = field(default_factory=lambda: _equal(HARMFUL_GENES))

    def __post_init__(self) -> None:
        if not math.isfinite(self.beneficial_share) or not math.isfinite(self.harmful_share):
            raise ValueError("shares must be finite numbers")
        if self.beneficial_share < 0 or self.harmful_share < 0:
            raise ValueError("shares must not be negative")
        if abs(self.beneficial_share + self.harmful_share - 1.0) > 1e-9:
            raise ValueError("beneficial_share + harmful_share must equal 1")
        for group, names in ((self.beneficial_weights, BENEFICIAL_GENES), (self.harmful_weights, HARMFUL_GENES)):
            if set(group) != set(names):
                raise ValueError(f"weights must cover exactly: {', '.join(names)}")
            if any(not math.isfinite(w) for w in group.values()):
                raise ValueError("weights must be finite numbers")
            if any(w < 0 for w in group.values()) or sum(group.values()) <= 0:
                raise ValueError("weights must be non-negative and not all zero")

    def vectors(self) -> tuple[np.ndarray, np.ndarray]:
        b = np.array([self.beneficial_weights[n] for n in BENEFICIAL_GENES], dtype=float)
        h = np.array([self.harmful_weights[n] for n in HARMFUL_GENES], dtype=float)
        return b / b.sum(), h / h.sum()


@dataclass(frozen=True)
class FitnessBreakdown:
    beneficial_score: float  # 0..100, higher is better
    harm_score: float  # 0..100, higher is worse
    fitness: float  # 0..100

    def to_dict(self) -> dict[str, float]:
        return {k: round(v, 4) for k, v in self.__dict__.items()}


class FitnessFunction:
    """fitness = beneficial_share * beneficial_score + harmful_share * (100 - harm_score)"""

    def __init__(self, config: FitnessConfig | None = None) -> None:
        self.config = config or FitnessConfig()
        self._bw, self._hw = self.config.vectors()
        self.evaluations = 0

    def breakdown_genes(self, genes: np.ndarray) -> FitnessBreakdown:
        genes = np.clip(np.asarray(genes, dtype=float), 0.0, 100.0)
        beneficial = float(genes[:N_BENEFICIAL] @ self._bw)
        harm = float(genes[N_BENEFICIAL:] @ self._hw)
        fit = self.config.beneficial_share * beneficial + self.config.harmful_share * (100.0 - harm)
        return FitnessBreakdown(beneficial, harm, float(np.clip(fit, 0.0, 100.0)))

    def breakdown(self, earth: Earth) -> FitnessBreakdown:
        return self.breakdown_genes(earth.genes)

    def evaluate(self, earth: Earth) -> float:
        """Score an Earth, store it on the Earth and count the evaluation."""
        earth.fitness = self.breakdown(earth).fitness
        self.evaluations += 1
        return earth.fitness
