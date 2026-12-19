import unittest
from pathlib import Path

import numpy as np

from mmm_optimizer import (
    geometric_adstock,
    hill_response,
    load_channels,
    optimize_adaptive_mroi,
    optimize_cobyla,
    optimize_slsqp,
    simulate_uncertainty,
    total_response,
)

DATA_CSV = Path(__file__).resolve().parent.parent / "data" / "sample_channels.csv"


class TestMmmOptimizer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.channels = load_channels(DATA_CSV)
        cls.base_budget = sum(c.current_spend for c in cls.channels)

    def test_adstock_and_hill_monotonic(self):
        series = np.array([100.0, 0.0, 0.0])
        ad = geometric_adstock(series, decay=0.5)
        self.assertAlmostEqual(ad[0], 100.0)
        self.assertAlmostEqual(ad[1], 50.0)
        self.assertAlmostEqual(ad[2], 25.0)

        r_low = hill_response(1000.0, 10000.0, 5000.0, 1.5)
        r_high = hill_response(5000.0, 10000.0, 5000.0, 1.5)
        self.assertGreater(r_high, r_low)

    def test_all_optimizers_feasible_and_beat_or_match_baseline(self):
        baseline = total_response(np.array([c.current_spend for c in self.channels]), self.channels)
        for runner in (optimize_adaptive_mroi, optimize_slsqp, optimize_cobyla):
            res = runner(self.channels, self.base_budget)
            self.assertTrue(res.feasible, msg=f"{res.engine} infeasible: {res}")
            self.assertGreaterEqual(res.expected_response, baseline * 0.995, msg=res.engine)

    def test_monte_carlo_quantiles_ordered(self):
        res = optimize_adaptive_mroi(self.channels, self.base_budget)
        risk = simulate_uncertainty(res.allocations, self.channels, n_simulations=1000, seed=7)
        self.assertLessEqual(risk.p10_response, risk.p50_response)
        self.assertLessEqual(risk.p50_response, risk.p90_response)
        self.assertEqual(risk.simulations, 1000)

    def test_infeasible_budget_raises(self):
        with self.assertRaises(ValueError):
            optimize_adaptive_mroi(self.channels, 1000.0)


if __name__ == "__main__":
    unittest.main()
