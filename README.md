# mmm-budget-optimizer

Budget allocation script for Marketing Mix Modeling (MMM) using geometric adstock and Hill saturation curves. Mainly written to compare a fast marginal-ROI (`mROI`) heuristic allocator against SciPy's `SLSQP` and `COBYLA`, then check downside variance with Monte Carlo sampling.

Channel parameters in `data/sample_channels.csv` are made up for benchmarking. Math notes live in [docs/METHODOLOGY.md](docs/METHODOLOGY.md).

## Running it

```bash
pip install -e .
python3 -m unittest discover -s tests -v
python3 -m mmm_optimizer.benchmark --channels data/sample_channels.csv --scenarios 0.8 1.0 1.2
```

To rebuild the plots below (`matplotlib` required):

```bash
PYTHONPATH=src python3 scripts/generate_charts.py
```

## Benchmark (8 channels, 2,000 Monte Carlo draws)

![Optimizer Benchmark](docs/optimizer_benchmark.png)

![Channel Saturation Curves](docs/channel_saturation_curves.png)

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

`Adaptive-mROI` hits the same objective value as `COBYLA` and slightly ahead of `SLSQP` here, in ~2.7 ms instead of ~15-140 ms.
