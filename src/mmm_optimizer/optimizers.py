"""Budget optimization engines: Adaptive mROI Grid Search vs. SLSQP vs. COBYLA."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from .response import ChannelSpec, marginal_roi, total_response


@dataclass(frozen=True)
class OptimizationResult:
    """Output summary from a budget optimizer run."""

    engine: str
    allocations: dict[str, float]
    total_spend: float
    expected_response: float
    lift_vs_baseline_pct: float
    runtime_ms: float
    feasible: bool


def _validate_budget(channels: list[ChannelSpec], total_budget: float) -> tuple[np.ndarray, np.ndarray]:
    lows = np.array([c.min_spend for c in channels], dtype=float)
    highs = np.array([c.max_spend for c in channels], dtype=float)
    if total_budget < float(lows.sum()) - 1e-6 or total_budget > float(highs.sum()) + 1e-6:
        raise ValueError(
            f"total_budget={total_budget:,.0f} outside feasible range "
            f"[{lows.sum():,.0f}, {highs.sum():,.0f}]"
        )
    return lows, highs


def _pack(engine: str, channels: list[ChannelSpec], x: np.ndarray, total_budget: float, runtime_ms: float) -> OptimizationResult:
    baseline = total_response(np.array([c.current_spend for c in channels], dtype=float), channels)
    lows = np.array([c.min_spend for c in channels], dtype=float)
    highs = np.array([c.max_spend for c in channels], dtype=float)
    resp = total_response(x, channels)
    lift_pct = ((resp - baseline) / baseline * 100.0) if baseline > 0 else 0.0
    feasible = bool(
        np.all(x >= lows - 1e-2)
        and np.all(x <= highs + 1e-2)
        and abs(float(x.sum()) - total_budget) <= max(1.0, total_budget * 1e-3)
    )
    return OptimizationResult(
        engine=engine,
        allocations={c.channel: round(float(v), 2) for c, v in zip(channels, x)},
        total_spend=round(float(x.sum()), 2),
        expected_response=round(resp, 2),
        lift_vs_baseline_pct=round(lift_pct, 2),
        runtime_ms=round(runtime_ms, 3),
        feasible=feasible,
    )


def optimize_adaptive_mroi(
    channels: list[ChannelSpec],
    total_budget: float,
    coarse_steps: int = 80,
    refine_rounds: int = 3,
) -> OptimizationResult:
    """Coarse-to-fine adaptive allocator guided by marginal ROI (mROI) heuristics.

    Starts at channel lower bounds, allocates remaining budget in shrinking step sizes
    to the channel with highest mROI, then refines via pairwise marginal swaps.
    """
    lows, highs = _validate_budget(channels, total_budget)
    t0 = time.perf_counter()

    x = lows.copy()
    remaining = total_budget - float(x.sum())
    base_step = max(remaining / coarse_steps, 1.0)

    # Greedy coarse allocation with decaying step schedule.
    for round_idx in range(refine_rounds + 1):
        step = base_step / (4 ** round_idx)
        while remaining > 1e-3:
            delta = min(step, remaining)
            best_idx = -1
            best_mroi = -1.0
            for i, spec in enumerate(channels):
                headroom = highs[i] - x[i]
                if headroom <= 1e-6:
                    continue
                d = min(delta, headroom)
                m = marginal_roi(float(x[i] + 0.5 * d), spec)
                if m > best_mroi:
                    best_mroi = m
                    best_idx = i
            if best_idx < 0:
                break
            add = min(delta, highs[best_idx] - x[best_idx])
            x[best_idx] += add
            remaining -= add
            if round_idx == 0 and remaining <= base_step:
                break

    # Pairwise mROI reallocation sweeps to equalize marginal returns across interior channels.
    for round_idx in range(refine_rounds + 2):
        swap = max(base_step / (2.5 ** round_idx), 25.0)
        improved = True
        iters = 0
        while improved and iters < 60:
            improved = False
            iters += 1
            mrois_up = [
                marginal_roi(float(x[i] + 0.5 * swap), c) if highs[i] - x[i] >= swap * 0.1 else -1.0
                for i, c in enumerate(channels)
            ]
            mrois_dn = [
                marginal_roi(float(max(x[i] - 0.5 * swap, 0.0)), c) if x[i] - lows[i] >= swap * 0.1 else float("inf")
                for i, c in enumerate(channels)
            ]
            src = int(np.argmin(mrois_dn))
            dst = int(np.argmax(mrois_up))
            if src != dst and mrois_up[dst] > mrois_dn[src] + 1e-6:
                move = min(swap, x[src] - lows[src], highs[dst] - x[dst])
                if move > 1.0:
                    candidate = x.copy()
                    candidate[src] -= move
                    candidate[dst] += move
                    if total_response(candidate, channels) > total_response(x, channels):
                        x = candidate
                        improved = True

    runtime_ms = (time.perf_counter() - t0) * 1000.0
    return _pack("Adaptive-mROI", channels, x, total_budget, runtime_ms)


def _initial_point(channels: list[ChannelSpec], total_budget: float, lows: np.ndarray, highs: np.ndarray) -> np.ndarray:
    current = np.array([c.current_spend for c in channels], dtype=float)
    scale = total_budget / max(float(current.sum()), 1.0)
    x0 = np.clip(current * scale, lows, highs)
    # Project residual budget proportionally inside headroom.
    for _ in range(5):
        diff = total_budget - float(x0.sum())
        if abs(diff) < 1e-3:
            break
        room = (highs - x0) if diff > 0 else (x0 - lows)
        total_room = float(room.sum())
        if total_room <= 1e-6:
            break
        x0 += diff * (room / total_room)
    return np.clip(x0, lows, highs)


def optimize_slsqp(channels: list[ChannelSpec], total_budget: float) -> OptimizationResult:
    """Maximize expected Hill response using SciPy SLSQP."""
    lows, highs = _validate_budget(channels, total_budget)
    x0 = _initial_point(channels, total_budget, lows, highs)
    bounds = list(zip(lows.tolist(), highs.tolist()))
    constraints = [{"type": "eq", "fun": lambda x: np.sum(x) - total_budget}]

    t0 = time.perf_counter()
    res = minimize(
        lambda x: -total_response(x, channels),
        x0=x0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-9, "maxiter": 500},
    )
    runtime_ms = (time.perf_counter() - t0) * 1000.0
    return _pack("SLSQP", channels, np.clip(res.x, lows, highs), total_budget, runtime_ms)


def optimize_cobyla(channels: list[ChannelSpec], total_budget: float) -> OptimizationResult:
    """Maximize expected Hill response using SciPy COBYLA with inequality constraints."""
    lows, highs = _validate_budget(channels, total_budget)
    x0 = _initial_point(channels, total_budget, lows, highs)
    constraints = [
        {"type": "ineq", "fun": lambda x: total_budget - np.sum(x)},
        {"type": "ineq", "fun": lambda x: np.sum(x) - (total_budget - max(1.0, total_budget * 1e-4))},
    ]
    for i in range(len(channels)):
        constraints.append({"type": "ineq", "fun": lambda x, idx=i: x[idx] - lows[idx]})
        constraints.append({"type": "ineq", "fun": lambda x, idx=i: highs[idx] - x[idx]})

    t0 = time.perf_counter()
    res = minimize(
        lambda x: -total_response(x, channels),
        x0=x0,
        method="COBYLA",
        constraints=constraints,
        options={"maxiter": 2000, "rhobeg": max(total_budget * 0.05, 1000.0)},
    )
    runtime_ms = (time.perf_counter() - t0) * 1000.0
    return _pack("COBYLA", channels, np.clip(res.x, lows, highs), total_budget, runtime_ms)
