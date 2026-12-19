# Methodology

## 1. Response Modeling

Each channel's diminishing-returns response is modeled using:

- **Geometric Adstock (time-series carryover):**
  $$A_t = s_t + \lambda A_{t-1}, \quad \lambda \in [0, 1)$$
- **Hill Saturation Curve (static planning horizon):**
  $$f(s) = \alpha \frac{s^k}{\text{ec50}^k + s^k}$$

where `alpha` is asymptotic maximum incremental response, `ec50` is the half-saturation spend, and `k` controls S-curve steepness.

## 2. Adaptive-mROI Optimizer

Under concave/near-concave separable returns with box constraints ($l_i \le x_i \le u_i$) and total budget $\sum x_i = B$, the KKT optimality condition equalizes **marginal ROI** ($f_i'(x_i)$) across all interior (non-clamped) channels.

`optimize_adaptive_mroi` exploits this structure directly:
1. Initialize every channel at its lower bound $l_i$.
2. Allocate remaining budget in shrinking step sizes to the feasible channel with the highest marginal ROI.
3. Run pairwise marginal swap sweeps to tighten KKT alignment between under-invested and over-invested interior channels.

On the 8-channel synthetic benchmark here, this reaches parity with `SLSQP` and `COBYLA` in ~2.7 ms (5x to 45x faster).

## 3. Monte Carlo Uncertainty Quantification

To stress-test point-optimal plans against parameter estimation error, `simulate_uncertainty` perturbs each channel's saturation scale around its mean using reproducible normal draws (`seed=42`, clipped to `[0.25, 2.0]`) and reports:

- `mean_response`, `std_response`
- `P10` (downside), `P50` (median), `P90` (upside)
- `risk_adjusted_score = mean - 0.5 * std`
