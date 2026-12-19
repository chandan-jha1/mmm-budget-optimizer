"""CLI benchmark comparing Adaptive-mROI, SLSQP, and COBYLA across budget scenarios."""

from __future__ import annotations

import argparse
import json

from .monte_carlo import simulate_uncertainty
from .optimizers import optimize_adaptive_mroi, optimize_cobyla, optimize_slsqp
from .response import load_channels


def run_benchmark(csv_path: str, multipliers: list[float], n_simulations: int = 2000) -> list[dict]:
    channels = load_channels(csv_path)
    base_budget = sum(c.current_spend for c in channels)
    rows: list[dict] = []

    for mult in multipliers:
        budget = base_budget * mult
        for runner in (optimize_adaptive_mroi, optimize_slsqp, optimize_cobyla):
            res = runner(channels, budget)
            risk = simulate_uncertainty(res.allocations, channels, n_simulations=n_simulations)
            rows.append(
                {
                    "scenario": f"{int(round(mult * 100))}%",
                    "budget": round(budget, 0),
                    "engine": res.engine,
                    "expected_response": res.expected_response,
                    "lift_vs_base_pct": res.lift_vs_baseline_pct,
                    "p10_response": risk.p10_response,
                    "p90_response": risk.p90_response,
                    "risk_adjusted": risk.risk_adjusted_score,
                    "runtime_ms": res.runtime_ms,
                    "feasible": res.feasible,
                }
            )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark MMM budget optimization engines.")
    parser.add_argument("--channels", required=True, help="Path to channel parameters CSV.")
    parser.add_argument("--scenarios", nargs="+", type=float, default=[0.8, 1.0, 1.2])
    parser.add_argument("--sims", type=int, default=2000)
    parser.add_argument("--json", action="store_true", help="Output raw JSON instead of table.")
    args = parser.parse_args()

    rows = run_benchmark(args.channels, args.scenarios, n_simulations=args.sims)
    if args.json:
        print(json.dumps(rows, indent=2))
        return 0

    header = f"{'Scenario':>8}  {'Engine':<14}  {'Response':>12}  {'Lift %':>7}  {'P10':>12}  {'P90':>12}  {'Time(ms)':>8}  {'OK':>3}"
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r['scenario']:>8}  {r['engine']:<14}  {r['expected_response']:>12,.0f}  "
            f"{r['lift_vs_base_pct']:>6.2f}%  {r['p10_response']:>12,.0f}  {r['p90_response']:>12,.0f}  "
            f"{r['runtime_ms']:>8.2f}  {'Y' if r['feasible'] else 'N':>3}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
