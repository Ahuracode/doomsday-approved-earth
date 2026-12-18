"""Matplotlib charts for the simulation (Agg backend, no display needed)."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from earth import GENE_NAMES, N_BENEFICIAL, average_earth, gene_label  # noqa: E402
from genetic_algorithm import GAResult  # noqa: E402

SIM = "(simulated data)"
LABELS = [gene_label(n) + (" ↓" if i >= N_BENEFICIAL else "") for i, n in enumerate(GENE_NAMES)]


def _save(fig: plt.Figure, path: Path) -> Path:
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def plot_fitness_history(result: GAResult, path: Path) -> Path:
    h = result.history
    g = [s.generation for s in h]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(g, [s.best_fitness for s in h], label="Best in population", color="tab:blue")
    ax.plot(g, [s.average_fitness for s in h], label="Average", color="tab:orange")
    ax.fill_between(g, [s.worst_fitness for s in h], [s.best_fitness for s in h], color="tab:orange", alpha=0.12)
    best_orig = max(e.fitness or 0 for e in result.originals)
    ax.axhline(best_orig, ls="--", color="tab:gray", label=f"Best original Earth ({best_orig:.1f})")
    ax.set(title=f"Fitness across generations {SIM}", xlabel="Generation", ylabel="Fitness (0-100)")
    ax.grid(alpha=0.3)
    ax.legend()
    return _save(fig, path)


def plot_original_earths(result: GAResult, path: Path) -> Path:
    earths = sorted(result.originals, key=lambda e: e.fitness or 0, reverse=True)
    fig, ax = plt.subplots(figsize=(14, 5))
    scores = [e.fitness or 0 for e in earths]
    ax.bar(range(len(earths)), scores, color=plt.cm.RdYlGn(np.array(scores) / 100))
    ax.axhline(result.final_earth.fitness or 0, color="tab:blue", lw=2, label="Optimized Earth")
    ax.axhline(float(np.mean(scores)), color="black", ls=":", label="Average original")
    step = max(1, len(earths) // 25)
    ax.set_xticks(
        range(0, len(earths), step), [f"E{earths[i].earth_id}" for i in range(0, len(earths), step)], rotation=90
    )
    ax.set(title=f"All {len(earths)} original Earths ranked by fitness {SIM}", ylabel="Fitness", ylim=(0, 105))
    ax.legend()
    return _save(fig, path)


def plot_final_radar(result: GAResult, path: Path) -> Path:
    # Harmful genes are inverted (100 - value) so that "further out" always means better.
    genes = result.final_earth.genes.copy()
    goodness = np.concatenate([genes[:N_BENEFICIAL], 100 - genes[N_BENEFICIAL:]])
    labels = [gene_label(n) if i < N_BENEFICIAL else f"Low {gene_label(n)}" for i, n in enumerate(GENE_NAMES)]
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False)
    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw={"polar": True})
    ax.plot(np.append(angles, angles[0]), np.append(goodness, goodness[0]), color="tab:green")
    ax.fill(np.append(angles, angles[0]), np.append(goodness, goodness[0]), color="tab:green", alpha=0.25)
    ax.set_xticks(angles, labels, fontsize=8)
    ax.set_ylim(0, 100)
    ax.set_rlabel_position(100)
    ax.tick_params(axis="y", labelsize=7)
    ax.set_title(f"Optimized Earth profile (outer = better) {SIM}", pad=24)
    return _save(fig, path)


def plot_three_way_comparison(result: GAResult, path: Path) -> Path:
    avg = average_earth(result.originals)
    best = max(result.originals, key=lambda e: e.fitness or 0)
    final = result.final_earth
    x = np.arange(len(GENE_NAMES))
    w = 0.27
    fig, ax = plt.subplots(figsize=(15, 6))
    ax.bar(x - w, avg, w, label="Average original Earth", color="tab:gray")
    ax.bar(x, best.genes, w, label=f"Best original (Earth {best.earth_id})", color="tab:orange")
    ax.bar(x + w, final.genes, w, label="Optimized Earth", color="tab:blue")
    ax.axvline(N_BENEFICIAL - 0.5, color="black", lw=1)
    ax.text(N_BENEFICIAL / 2 - 0.5, 103, "Beneficial (higher is better)", ha="center")
    ax.text(N_BENEFICIAL + (len(GENE_NAMES) - N_BENEFICIAL) / 2 - 0.5, 103, "Harmful (lower is better)", ha="center")
    ax.set_xticks(x, LABELS, rotation=40, ha="right")
    ax.set(title=f"Average vs best original vs optimized Earth {SIM}", ylabel="Value (0-100)", ylim=(0, 110))
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.92))
    return _save(fig, path)


def plot_contributions(result: GAResult, path: Path) -> Path:
    final = result.final_earth
    counts = Counter(int(o) for o in final.origins)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw={"width_ratios": [3, 2]})
    colors = {u: plt.cm.tab20(i % 20) for i, u in enumerate(sorted(counts))}
    ax1.barh(LABELS, final.genes, color=[colors[int(o)] for o in final.origins])
    for i, (v, o) in enumerate(zip(final.genes, final.origins, strict=True)):
        ax1.text(v + 1, i, f"Earth {int(o)}", va="center", fontsize=8)
    ax1.invert_yaxis()
    ax1.set(title="Source universe of each characteristic", xlabel="Final value", xlim=(0, 118))
    ax2.bar(
        [f"Earth {u}" for u in sorted(counts)],
        [counts[u] for u in sorted(counts)],
        color=[colors[u] for u in sorted(counts)],
    )
    ax2.set(title="Characteristics contributed per universe", ylabel="Genes")
    ax2.tick_params(axis="x", rotation=60)
    fig.suptitle(f"Which universes built the optimized Earth {SIM}")
    return _save(fig, path)


def make_all_plots(result: GAResult, output_dir: Path) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    return [
        plot_fitness_history(result, output_dir / "fitness_over_generations.png"),
        plot_original_earths(result, output_dir / "original_earths.png"),
        plot_final_radar(result, output_dir / "final_earth_radar.png"),
        plot_three_way_comparison(result, output_dir / "average_best_optimized.png"),
        plot_contributions(result, output_dir / "source_universes.png"),
    ]
