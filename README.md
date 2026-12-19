# mmm-budget-optimizer

[![CI](https://github.com/chandan-jha1/mmm-budget-optimizer/actions/workflows/ci.yml/badge.svg)](https://github.com/chandan-jha1/mmm-budget-optimizer/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-Optimization-8CAAE6)

Scenario-planning **Marketing Mix Modeling (MMM)** budget optimizer comparing a custom **Adaptive Grid Search with mROI heuristics** against **SLSQP** and **COBYLA**, paired with **Monte Carlo uncertainty quantification**.

> **Note:** Uses 100% synthetic channel parameters (`data/sample_channels.csv`) — no proprietary or client data is included.

## Benchmark & Saturation Charts

![Optimizer Benchmark](docs/optimizer_benchmark.png)

![Channel Saturation Curves](docs/channel_saturation_curves.png)

See [docs/METHODOLOGY.md](docs/METHODOLOGY.md) for the Adstock/Hill math, KKT optimality intuition behind `Adaptive-mROI`, and Monte Carlo risk formulation. Regenerate charts anytime with `PYTHONPATH=src python3 scripts/generate_charts.py`.

## Architecture

```mermaid
flowchart LR
    A["Channel CSV (bounds + Hill/Adstock params)"] --> B["Response Engine (geometric adstock & Hill curves)"]
    B --> C["Adaptive-mROI Optimizer"]
    B --> D["SLSQP (SciPy)"]
    B --> E["COBYLA (SciPy)"]
    C & D & E --> F["Monte Carlo Risk Simulation (P10 / P50 / P90)"]
    F --> G["Scenario Comparison Table / JSON"]
```

## Quickstart

```bash
git clone https://github.com/chandan-jha1/mmm-budget-optimizer.git
cd mmm-budget-optimizer
pip install -e .

# Run unit tests
python3 -m unittest discover -s tests -v

# Benchmark across 80%, 100%, and 120% budget scenarios
python3 -m mmm_optimizer.benchmark --channels data/sample_channels.csv --scenarios 0.8 1.0 1.2
```

## Sample Benchmark Output (`data/sample_channels.csv`, 2,000 Monte Carlo sims)

```text
Scenario  Engine              Response   Lift %           P10           P90  Time(ms)   OK
------------------------------------------------------------------------------------------
     80%  Adaptive-mROI      2,108,785  -14.05%     2,015,632     2,200,894      2.79    Y
     80%  SLSQP              2,108,453  -14.06%     2,015,696     2,200,610     20.15    Y
     80%  COBYLA             2,108,786  -14.05%     2,015,634     2,200,910    142.37    Y
    100%  Adaptive-mROI      2,460,336    0.28%     2,351,011     2,567,351      2.75    Y
    100%  SLSQP              2,460,153    0.27%     2,350,848     2,567,270     15.75    Y
    100%  COBYLA             2,460,336    0.28%     2,351,039     2,567,374    126.17    Y
    120%  Adaptive-mROI      2,741,700   11.75%     2,618,611     2,860,347      2.54    Y
    120%  SLSQP              2,741,592   11.74%     2,619,253     2,860,346     14.01    Y
    120%  COBYLA             2,741,700   11.75%     2,618,581     2,860,373    136.40    Y
```

## Features

- **Econometric curves (`response.py`):** Geometric carryover adstock decay and diminishing-returns Hill saturation curves with numerical marginal ROI (`mROI`).
- **Three optimization engines (`optimizers.py`):**
  - `Adaptive-mROI`: coarse-to-fine heuristic allocator + pairwise mROI reallocation sweeps.
  - `SLSQP`: gradient-based sequential least-squares constrained optimization.
  - `COBYLA`: derivative-free constrained optimization.
- **Uncertainty & risk (`monte_carlo.py`):** Perturbs channel saturation parameters via reproducible seeded Monte Carlo draws to report mean, standard deviation, P10/P50/P90 quantiles, and a downside-aware risk-adjusted score.
