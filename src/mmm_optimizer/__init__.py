"""Marketing Mix Modeling response curves, optimization, and Monte Carlo risk analysis."""

from .monte_carlo import RiskSummary, simulate_uncertainty
from .optimizers import (
    OptimizationResult,
    optimize_adaptive_mroi,
    optimize_cobyla,
    optimize_slsqp,
)
from .response import ChannelSpec, geometric_adstock, hill_response, load_channels, total_response

__all__ = [
    "ChannelSpec",
    "OptimizationResult",
    "RiskSummary",
    "geometric_adstock",
    "hill_response",
    "load_channels",
    "optimize_adaptive_mroi",
    "optimize_cobyla",
    "optimize_slsqp",
    "simulate_uncertainty",
    "total_response",
]
