import os, sys, unittest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from engine import (deterministic_fv, monthly_rate, simulate, summarize,
                    milestone_table, gate_results, score, recommend, FUNDS,
                    wealth_after_costs)


class TestCoreMath(unittest.TestCase):
    def test_monthly_rate_consistency(self):
        r = monthly_rate(0.065)
        self.assertAlmostEqual((1 + r) ** 12, 1.065, places=10)

    def test_fv_matches_known_value(self):
        # 1000 lump, 100/mo, 10y at 6%: closed form vs brute-force loop.
        rm, n = monthly_rate(0.06), 120
        v = 1000.0
        for _ in range(n):
            v = (v + 100.0) * (1 + rm)
        self.assertAlmostEqual(deterministic_fv(1000, 100, 0.06, 10), v, places=6)

    def test_fee_strictly_reduces_terminal_wealth(self):
        cheap = wealth_after_costs(25000, 100, 20, 0.065, 0.0007)
        dear = wealth_after_costs(25000, 100, 20, 0.065, 0.0159)
        self.assertGreater(cheap, dear)
        # Entry load bites too.
        loaded = wealth_after_costs(25000, 100, 20, 0.065, 0.0159, entry_load=0.04)
        self.assertGreater(dear, loaded)


class TestMonteCarlo(unittest.TestCase):
    def test_reproducible_with_seed(self):
        w1 = simulate(25000, 100, 10, 0.065, 0.15, 0.0007, n_paths=300, seed=7)
        w2 = simulate(25000, 100, 10, 0.065, 0.15, 0.0007, n_paths=300, seed=7)
        np.testing.assert_array_equal(w1, w2)

    def test_distribution_shape_and_risk_stats(self):
        w = simulate(25000, 100, 20, 0.065, 0.15, 0.0007, n_paths=2000, seed=1)
        s = summarize(w, 25000, 100, 20)
        p = s["percentiles"]
        self.assertLess(p[5], p[25])
        self.assertLess(p[25], p[50])
        self.assertLess(p[50], p[75])
        self.assertLess(p[75], p[95])
        # Positive expected return -> losing money must stay unlikely, not impossible.
        self.assertGreater(s["prob_below_contributed"], 0.0)
        self.assertLess(s["prob_below_contributed"], 0.5)
        rows = milestone_table(w, 25000, 100, 0.065, 0.0007, 20)
        self.assertEqual(rows[0]["year"], 5)
        for row in rows:
            self.assertLess(row["p10"], row["p90"])

    def test_no_volatility_matches_closed_form(self):
        w = simulate(25000, 100, 15, 0.05, 0.0, 0.0, n_paths=50, seed=3)
        self.assertAlmostEqual(float(w[0, -1]), deterministic_fv(25000, 100, 0.05, 15), places=4)


class TestSelectionChecklist(unittest.TestCase):
    def test_recommendation_passes_all_gates(self):
        rec = recommend()
        self.assertEqual(score(rec)["gates_passed"], 6)

    def test_young_funds_fail_robustness_gates(self):
        for isin in ("IE000L6ZMMC4", "LU2903252349"):  # Xtrackers 1C, Scalable AC
            f = next(x for x in FUNDS if x.isin == isin)
            self.assertLess(score(f)["gates_passed"], 6, f"{isin} should fail a gate")
            self.assertTrue(score(f)["dominated_by"], f"{isin} should be flagged dominated")

    def test_developed_only_fund_fails_breadth(self):
        f = next(x for x in FUNDS if x.isin == "IE00B4L5Y983")
        res = {r["key"]: r["passed"] for r in gate_results(f)}
        self.assertFalse(res["breadth"])
        self.assertTrue(res["age"] and res["aum"])

    def test_robustness_ordering(self):
        veterans = [f for f in FUNDS if f.isin in ("IE0003XJA0J9", "IE00B3YLTY66")]
        rookies = [f for f in FUNDS if f.isin in ("IE000L6ZMMC4", "IE000VAHT5T0")]
        self.assertGreater(min(v.robustness for v in veterans),
                           max(r.robustness for r in rookies))


if __name__ == "__main__":
    unittest.main()


class TestTradeLevelStress(unittest.TestCase):
    def test_reproducible_and_shape(self):
        from engine import simulate_trades
        a = simulate_trades(100000, 0.0015, 120, 0.05, 1.0, n_paths=200, seed=3, trades_per_day=3)
        b = simulate_trades(100000, 0.0015, 120, 0.05, 1.0, n_paths=200, seed=3, trades_per_day=3)
        np.testing.assert_array_equal(a["wealth"], b["wealth"])
        self.assertEqual(a["wealth"].shape, (200, 121))
        self.assertEqual(len(a["breach_max"]), 200)

    def test_positive_edge_grows_median_and_low_breach(self):
        from engine import simulate_trades
        a = simulate_trades(100000, 0.0015, 120, 0.05, 1.0, n_paths=1000, seed=1)
        self.assertGreater(float(np.median(a["wealth"][:, -1])), 100000)
        self.assertLess(float(np.mean(a["breach_max"] > 0.06)), 0.30)

    def test_high_risk_raises_breach_probability(self):
        from engine import simulate_trades
        safe = simulate_trades(100000, 0.0015, 120, 0.05, 1.0, n_paths=800, seed=5)
        wild = simulate_trades(100000, 0.02, 120, 0.05, 1.0, n_paths=800, seed=5)
        self.assertGreater(np.mean(wild["breach_max"] > 0.06), np.mean(safe["breach_max"] > 0.06))
        self.assertGreater(np.mean(wild["breach_daily"] > 0.03), np.mean(safe["breach_daily"] > 0.03))

    def test_zero_edge_loses_by_costs_of_variance_only(self):
        from engine import simulate_trades
        a = simulate_trades(100000, 0.01, 120, 0.0, 1.0, n_paths=500, seed=2)
        self.assertLess(float(np.median(a["wealth"][:, -1])), 100000)
