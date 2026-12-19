"""Multiverse Genetic Optimizer: build one new Earth from the best traits of 100 parallel Earths.

python main.py --seed 42
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from earth import (
    GENE_NAMES,
    N_BENEFICIAL,
    SIMULATION_NOTICE,
    Earth,
    average_earth,
    gene_label,
    generate_original_earths,
)
from fitness import FitnessConfig, FitnessFunction
from genetic_algorithm import GAConfig, GAResult, GenerationStats, GeneticAlgorithm

if sys.version_info < (3, 11):  # pragma: no cover  # noqa: UP036
    sys.exit("Python 3.11 or newer is required.")


def _seed(value: str) -> int | None:
    if value.lower() in {"none", "null", "random"}:
        return None
    try:
        return int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid seed: {value!r}") from exc


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    d = GAConfig()
    p = argparse.ArgumentParser(description="Combine the best traits of parallel Earths with a genetic algorithm.")
    p.add_argument("--earths", type=int, default=d.population_size, help="original Earths = population (100)")
    p.add_argument("--generations", type=int, default=d.generations, help="generations (100)")
    p.add_argument("--tournament-size", type=int, default=d.tournament_size, help="tournament size (3)")
    p.add_argument("--min-parents", type=int, default=d.min_parents, help="fewest parents per child (3)")
    p.add_argument("--max-parents", type=int, default=d.max_parents, help="most parents per child (5)")
    p.add_argument("--mutation-rate", type=float, default=d.mutation_rate, help="per-gene mutation chance (0.05)")
    p.add_argument("--mutation-sigma", type=float, default=d.mutation_sigma, help="mutation size, std. dev. (3)")
    p.add_argument("--max-drift", type=float, default=d.max_mutation_drift, help="max total mutation per gene (5)")
    p.add_argument("--elitism", type=int, default=d.elitism, help="best Earths kept each generation (2)")
    p.add_argument("--beneficial-share", type=float, default=0.65, help="weight of beneficial traits (0.65)")
    p.add_argument("--seed", type=_seed, default=d.seed, help="random seed (42), or 'none' for random")
    p.add_argument("--output-dir", default="results", help="output folder (results)")
    p.add_argument("--log-every", type=int, default=10, help="print every N generations (10)")
    p.add_argument("--no-plots", action="store_true", help="skip charts")
    return p.parse_args(argv)


def source_text(earth: Earth, i: int) -> str:
    delta = earth.mutation_delta[i]
    text = f"Earth {int(earth.origins[i])}"
    if abs(delta) >= 0.005:
        text += f" (mutated {delta:+.2f})"
    return text


def print_report(result: GAResult, fitness: FitnessFunction) -> dict[str, object]:
    final = result.final_earth
    originals = result.originals
    avg_genes = average_earth(originals)
    best_orig = max(originals, key=lambda e: e.fitness or 0)
    avg_fit = float(np.mean([e.fitness or 0 for e in originals]))
    avg_bd = fitness.breakdown_genes(avg_genes)
    final_bd = fitness.breakdown(final)

    print("\n=== Optimized Earth (newly generated, not a copy of any original) ===")
    print(f"{'Characteristic':<28}{'Final':>8}{'Avg orig':>10}{'Best orig':>11}  Source")
    for i, name in enumerate(GENE_NAMES):
        tag = " ↓" if i >= N_BENEFICIAL else ""
        print(
            f"{gene_label(name) + tag:<28}{final.genes[i]:8.2f}{avg_genes[i]:10.2f}"
            f"{best_orig.genes[i]:11.2f}  {source_text(final, i)}"
        )
    print("(↓ = harmful, lower is better)")
    print(f"\nOverall fitness:            {final_bd.fitness:.2f}")
    print(f"  Beneficial score:         {final_bd.beneficial_score:.2f}")
    print(f"  Harm score:               {final_bd.harm_score:.2f}")
    print(f"Average original Earth:     {avg_fit:.2f}  (improvement {final_bd.fitness - avg_fit:+.2f})")
    print(
        f"Best original (Earth {best_orig.earth_id}):   {best_orig.fitness:.2f}  "
        f"(improvement {final_bd.fitness - (best_orig.fitness or 0):+.2f})"
    )
    print(f"Universes combined:         {len(final.source_universes())} -> {final.source_universes()}")
    print(f"Generations required:       {result.generations_to_best} of {result.generations_run}")
    print(f"Earths evaluated:           {result.evaluations}  in {result.runtime_seconds:.2f}s")
    print(f"\n{SIMULATION_NOTICE}")

    return {
        "final_earth": {
            **final.to_dict(),
            "breakdown": final_bd.to_dict(),
            "characteristics": [
                {
                    "characteristic": gene_label(n),
                    "type": "harmful" if i >= N_BENEFICIAL else "beneficial",
                    "final_value": round(float(final.genes[i]), 3),
                    "source_earth": int(final.origins[i]),
                    "value_in_source_earth": round(float(originals[int(final.origins[i]) - 1].genes[i]), 3),
                    "mutation_delta": round(float(final.mutation_delta[i]), 3),
                }
                for i, n in enumerate(GENE_NAMES)
            ],
            "source_universes": final.source_universes(),
        },
        "comparison": {
            "average_original": {"fitness": round(avg_fit, 4), "genes_breakdown": avg_bd.to_dict()},
            "best_original": {"earth_id": best_orig.earth_id, "fitness": round(best_orig.fitness or 0, 4)},
            "improvement_vs_average": round(final_bd.fitness - avg_fit, 4),
            "improvement_vs_best_original": round(final_bd.fitness - (best_orig.fitness or 0), 4),
        },
    }


def main(argv: list[str] | None = None) -> int:
    a = parse_args(argv)
    try:
        cfg = GAConfig(
            population_size=a.earths,
            generations=a.generations,
            tournament_size=a.tournament_size,
            min_parents=a.min_parents,
            max_parents=a.max_parents,
            mutation_rate=a.mutation_rate,
            mutation_sigma=a.mutation_sigma,
            max_mutation_drift=a.max_drift,
            elitism=a.elitism,
            seed=a.seed,
        )
        fit_cfg = FitnessConfig(beneficial_share=a.beneficial_share, harmful_share=round(1 - a.beneficial_share, 10))
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    rng = np.random.default_rng(cfg.seed)
    print(SIMULATION_NOTICE)
    originals = generate_original_earths(cfg.population_size, rng)
    fitness = FitnessFunction(fit_cfg)
    print(f"Generated {len(originals)} unique original Earths. Seed={cfg.seed}")
    print(f"{'Gen':>4} | {'Best':>7} | {'Average':>7} | {'Worst':>7} | {'Best new Earth':>14}")

    def log(s: GenerationStats) -> None:
        if s.generation % max(1, a.log_every) == 0 or s.generation == cfg.generations:
            new = "-" if s.best_new_earth_fitness is None else f"{s.best_new_earth_fitness:.2f}"
            print(
                f"{s.generation:>4} | {s.best_fitness:7.2f} | {s.average_fitness:7.2f} | "
                f"{s.worst_fitness:7.2f} | {new:>14}"
            )

    try:
        result = GeneticAlgorithm(cfg, fitness, rng).run(originals, log)
    except (ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    report = print_report(result, fitness)

    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    data = {
        "notice": SIMULATION_NOTICE,
        "data_type": "simulated",
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "config": asdict(cfg),
        "fitness_config": asdict(fit_cfg),
        **report,
        "generations_run": result.generations_run,
        "generations_to_best": result.generations_to_best,
        "evaluations": result.evaluations,
        "runtime_seconds": round(result.runtime_seconds, 4),
        "history": [s.to_dict() for s in result.history],
        "original_earths": [e.to_dict() for e in result.originals],
    }
    seed_tag = "none" if cfg.seed is None else str(cfg.seed)
    path = out / f"multiverse_seed{seed_tag}.json"
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"\nResults saved to {path}")
    if not a.no_plots:
        from visualization import make_all_plots

        for p in make_all_plots(result, out):
            print(f"Chart saved to {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
