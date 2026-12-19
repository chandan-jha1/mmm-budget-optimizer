"""Adstock decay and Hill saturation response curves for MMM channels."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ChannelSpec:
    """Parameterized saturation curve and budget constraints for one channel."""

    channel: str
    current_spend: float
    min_spend: float
    max_spend: float
    alpha_scale: float
    ec50: float
    hill_slope: float
    adstock_decay: float
    coeff_std_pct: float = 0.08


def geometric_adstock(spend_series: np.ndarray, decay: float) -> np.ndarray:
    """Apply geometric carryover transformation to a 1D weekly/monthly spend array."""
    if not 0.0 <= decay < 1.0:
        raise ValueError("decay must satisfy 0 <= decay < 1")
    arr = np.asarray(spend_series, dtype=float)
    out = np.zeros_like(arr)
    for t in range(len(arr)):
        prev = out[t - 1] if t > 0 else 0.0
        out[t] = arr[t] + decay * prev
    return out


def hill_response(spend: np.ndarray | float, alpha_scale: np.ndarray | float, ec50: np.ndarray | float, slope: np.ndarray | float) -> np.ndarray:
    """Diminishing-returns Hill saturation curve: alpha * s^k / (ec50^k + s^k)."""
    s = np.maximum(np.asarray(spend, dtype=float), 0.0)
    ec = np.asarray(ec50, dtype=float)
    k = np.asarray(slope, dtype=float)
    a = np.asarray(alpha_scale, dtype=float)
    s_pow = np.power(s, k)
    ec_pow = np.power(ec, k)
    return a * (s_pow / (ec_pow + s_pow + 1e-12))


def marginal_roi(spend: float, spec: ChannelSpec, eps: float = 1.0) -> float:
    """Numerical marginal return per incremental unit of spend."""
    hi = hill_response(spend + eps, spec.alpha_scale, spec.ec50, spec.hill_slope)
    lo = hill_response(max(spend - eps, 0.0), spec.alpha_scale, spec.ec50, spec.hill_slope)
    denom = (spend + eps) - max(spend - eps, 0.0)
    return float((hi - lo) / denom) if denom > 0 else 0.0


def total_response(allocations: np.ndarray, channels: list[ChannelSpec]) -> float:
    """Compute total incremental revenue across all channels for a spend vector."""
    alpha = np.array([c.alpha_scale for c in channels], dtype=float)
    ec50 = np.array([c.ec50 for c in channels], dtype=float)
    slope = np.array([c.hill_slope for c in channels], dtype=float)
    return float(np.sum(hill_response(allocations, alpha, ec50, slope)))


def load_channels(csv_path: str | Path) -> list[ChannelSpec]:
    """Load channel specifications from a CSV file."""
    df = pd.read_csv(csv_path)
    required = {
        "channel", "current_spend", "min_spend", "max_spend",
        "alpha_scale", "ec50", "hill_slope", "adstock_decay",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    return [
        ChannelSpec(
            channel=str(row.channel),
            current_spend=float(row.current_spend),
            min_spend=float(row.min_spend),
            max_spend=float(row.max_spend),
            alpha_scale=float(row.alpha_scale),
            ec50=float(row.ec50),
            hill_slope=float(row.hill_slope),
            adstock_decay=float(row.adstock_decay),
            coeff_std_pct=float(getattr(row, "coeff_std_pct", 0.08)),
        )
        for row in df.itertuples(index=False)
    ]
