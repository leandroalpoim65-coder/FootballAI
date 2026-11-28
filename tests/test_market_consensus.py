import unittest

from research_market_consensus import bootstrap_roi_interval, select, simulate, summary


class MarketConsensusTests(unittest.TestCase):
    def setUp(self):
        self.game = {
            "prices": [2.4, 3.2, 4.5, 2.0, 1.8],
            "probabilities": [0.5, 0.3, 0.2, 0.55, 0.45],
            "outcomes": [True, False, False, True, False],
            "closing": [2.0, 3.5, 4.0, 1.9, None],
        }

    def test_selects_largest_value_before_result_and_closing(self):
        options = {"scope": "all", "max_odd": 5.0, "min_ev": 0.0}
        self.assertEqual(select(self.game, **options), 0)
        changed = {**self.game, "outcomes": [False] * 5, "closing": [None] * 5}
        self.assertEqual(select(changed, **options), 0)
        bet = simulate([self.game], **options)[0]
        self.assertAlmostEqual(bet["return"], 1.4)
        self.assertAlmostEqual(bet["clv"], 0.2)

    def test_filters_and_reports_missing_closing(self):
        options = {"scope": "under", "max_odd": 5.0, "min_ev": 0.0}
        self.assertEqual(simulate([self.game], **options), [])
        game = {**self.game, "probabilities": [0.5, 0.3, 0.2, 0.4, 0.6]}
        bets = simulate([game], **options)
        self.assertIsNone(bets[0]["clv"])
        self.assertEqual(summary(bets)["closing_odds_available"], 0)
        self.assertEqual(summary(bets)["roi"], -1.0)

    def test_empty_bootstrap(self):
        self.assertIsNone(bootstrap_roi_interval([]))


if __name__ == "__main__":
    unittest.main()
