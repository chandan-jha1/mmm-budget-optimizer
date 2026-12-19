"""Monte Carlo uncertainty quantification for optimized MMM budget plans."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .response import ChannelSpec, hill_response


@dataclass(frozen=True)
class RiskSummary:
    """Distribution summary of simulated total marketing response."""

    simulations: int
    mean_response: float
    std_response: float
    p10_response: float
    p50_response: float
    p90_response: float
    risk_adjusted_score: float


def simulate_uncertainty(
    allocations: dict[str, float],
    channels: list[ChannelSpec],
    n_simulations: int = 2000,
    seed: int = 42,
) -> RiskSummary:
    """Perturb channel saturation scales via normal uncertainty and summarize return quantiles."""
    if n_simulations <= 0:
        raise ValueError("n_simulations must be positive")

    rng = np.random.default_rng(seed)
    spend = np.array([allocations[c.channel] for c in channels], dtype=float)
    alpha = np.array([c.alpha_scale for c in channels], dtype=float)
    ec50 = np.array([c.ec50 for c in channels], dtype=float)
    slope = np.array([c.hill_slope for c in channels], dtype=float)
    std_pct = np.array([c.coeff_std_pct for c in channels], dtype=float)

    base = hill_response(spend, alpha, ec50, slope)
    noise = rng.normal(loc=1.0, scale=std_pct, size=(n_simulations, len(channels)))
    noise = np.clip(noise, 0.25, 2.0)
    totals = (noise * base).sum(axis=1)

    mean = float(np.mean(totals))
    std = float(np.std(totals, ddof=1)) if n_simulations > 1 else 0.0
    p10, p50, p90 = [float(q) for q in np.percentile(totals, [10, 50, 90])]
    # Risk-adjusted return proxy: downside-aware mean - 0.5 * std.
    risk_adjusted = mean - 0.5 * std

    return RiskSummary(
        simulations=n_simulations,
        mean_response=round(mean, 2),
        std_response=round(std, 2),
        p10_response=round(p10, 2),
        p50_response=round(p50, 2),
        p90_response=round(p90, 2),
        risk_adjusted_score=round(risk_adjusted, 2),
    )
