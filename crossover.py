"""Multi-parent crossover: each gene of the child is inherited from one of 3-5 parents,
and the child remembers which original universe every gene came from."""

from __future__ import annotations

import numpy as np

from earth import N_GENES, Earth


def multi_parent_crossover(
    parents: list[Earth],
    rng: np.random.Generator,
    child_id: int,
    generation: int,
) -> Earth:
    if len(parents) < 2:
        raise ValueError("multi-parent crossover needs at least 2 parents")
    choice = rng.integers(0, len(parents), N_GENES)  # which parent gives each gene
    genes = np.array([parents[p].genes[i] for i, p in enumerate(choice)])
    origins = np.array([parents[p].origins[i] for i, p in enumerate(choice)])
    deltas = np.array([parents[p].mutation_delta[i] for i, p in enumerate(choice)])
    return Earth(child_id, genes, origins, deltas, generation)
