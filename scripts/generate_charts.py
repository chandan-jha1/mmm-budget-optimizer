"""Generate publication-grade benchmark and saturation-curve charts from real runs."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mmm_optimizer.benchmark import run_benchmark
from mmm_optimizer.optimizers import optimize_adaptive_mroi
from mmm_optimizer.response import hill_response, load_channels

ROOT = Path(__file__).resolve().parent.parent
DATA_CSV = ROOT / "data" / "sample_channels.csv"
DOCS_DIR = ROOT / "docs"

PALETTE = {
    "Adaptive-mROI": "#0F4C81",
    "SLSQP": "#2E8B57",
    "COBYLA": "#C85A32",
}


def plot_benchmark(rows: list[dict], out_path: Path) -> None:
    scenarios = ["80%", "100%", "120%"]
    engines = ["Adaptive-mROI", "SLSQP", "COBYLA"]
    x = np.arange(len(scenarios))
    width = 0.25

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3), dpi=160)
    fig.patch.set_facecolor("#FFFFFF")

    for i, eng in enumerate(engines):
        subset = [r for r in rows if r["engine"] == eng]
        by_scen = {r["scenario"]: r for r in subset}
        runtimes = [by_scen[s]["runtime_ms"] for s in scenarios]
        responses = [by_scen[s]["expected_response"] / 1e6 for s in scenarios]

        bars1 = ax1.bar(x + (i - 1) * width, runtimes, width, label=eng, color=PALETTE[eng], alpha=0.93)
        for bar, val in zip(bars1, runtimes):
            ax1.text(bar.get_x() + bar.get_width() / 2, val * 1.12, f"{val:.1f}", ha="center", va="bottom", fontsize=7.5, color="#1F2937")

        bars2 = ax2.bar(x + (i - 1) * width, responses, width, label=eng, color=PALETTE[eng], alpha=0.93)
        for bar, val in zip(bars2, responses):
            ax2.text(bar.get_x() + bar.get_width() / 2, val + 0.03, f"{val:.2f}M", ha="center", va="bottom", fontsize=7.2, color="#1F2937")

    ax1.set_yscale("log")
    ax1.set_ylim(1, 350)
    ax1.set_xticks(x)
    ax1.set_xticklabels(scenarios, fontsize=9.5)
    ax1.set_ylabel("Runtime (ms, log scale)", fontsize=9.5, color="#1F2937")
    ax1.set_title("Solver Runtime by Budget Scenario", fontsize=10.5, fontweight="bold", color="#0F2744", pad=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.spines[["top", "right"]].set_visible(False)

    ax2.set_ylim(0, 3.25)
    ax2.set_xticks(x)
    ax2.set_xticklabels(scenarios, fontsize=9.5)
    ax2.set_ylabel("Expected Response ($M, synthetic)", fontsize=9.5, color="#1F2937")
    ax2.set_title("Objective Value Parity Across Solvers", fontsize=10.5, fontweight="bold", color="#0F2744", pad=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.spines[["top", "right"]].set_visible(False)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=3, frameon=False, fontsize=9)
    fig.suptitle("MMM Budget Optimizer Benchmark — 8 Synthetic Channels (2,000 Monte Carlo Sims)", y=1.06, fontsize=11.5, fontweight="bold", color="#0F2744")
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, bbox_inches="tight", dpi=160)
    plt.close(fig)


def plot_saturation_curves(out_path: Path) -> None:
    channels = load_channels(DATA_CSV)
    base_budget = sum(c.current_spend for c in channels)
    opt = optimize_adaptive_mroi(channels, base_budget)

    fig, axes = plt.subplots(2, 4, figsize=(12.2, 5.4), dpi=160)
    fig.patch.set_facecolor("#FFFFFF")

    for ax, spec in zip(axes.flat, channels):
        xs = np.linspace(0, spec.max_spend * 1.05, 120)
        ys = hill_response(xs, spec.alpha_scale, spec.ec50, spec.hill_slope)
        ax.plot(xs / 1e3, ys / 1e3, color="#1E3A5F", linewidth=2.0, label="Hill curve")

        cur_y = float(hill_response(spec.current_spend, spec.alpha_scale, spec.ec50, spec.hill_slope))
        opt_x = opt.allocations[spec.channel]
        opt_y = float(hill_response(opt_x, spec.alpha_scale, spec.ec50, spec.hill_slope))

        ax.scatter([spec.current_spend / 1e3], [cur_y / 1e3], color="#6B7280", s=38, zorder=4, label="Current")
        ax.scatter([opt_x / 1e3], [opt_y / 1e3], color="#D9534F", s=42, zorder=5, label="Optimal")
        ax.axvline(spec.min_spend / 1e3, color="#9CA3AF", linestyle=":", linewidth=1.0)
        ax.axvline(spec.max_spend / 1e3, color="#9CA3AF", linestyle=":", linewidth=1.0)

        ax.set_title(spec.channel.replace("_", " "), fontsize=9.2, fontweight="bold", color="#0F2744")
        ax.set_xlabel("Spend ($K)", fontsize=7.8, color="#374151")
        ax.set_ylabel("Response ($K)", fontsize=7.8, color="#374151")
        ax.tick_params(labelsize=7.2)
        ax.grid(alpha=0.25, linestyle="--")
        ax.spines[["top", "right"]].set_visible(False)

    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=3, frameon=False, fontsize=9)
    fig.suptitle("Hill Saturation Curves — Current vs. Adaptive-mROI Optimal Spend (100% Budget)", y=1.04, fontsize=11.5, fontweight="bold", color="#0F2744")
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, bbox_inches="tight", dpi=160)
    plt.close(fig)


def main() -> None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    rows = run_benchmark(str(DATA_CSV), [0.8, 1.0, 1.2], n_simulations=2000)
    plot_benchmark(rows, DOCS_DIR / "optimizer_benchmark.png")
    plot_saturation_curves(DOCS_DIR / "channel_saturation_curves.png")
    print("Generated charts in", DOCS_DIR)


if __name__ == "__main__":
    main()
