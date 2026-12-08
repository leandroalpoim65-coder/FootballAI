import unittest
from datetime import datetime, timedelta
from unittest.mock import patch

from closing_odds_v3_cloud import APP_TIMEZONE
from upcoming_fallback_sources import fetch_odds_api_fallback


class UpcomingFallbackSourcesTests(unittest.TestCase):
    def test_odds_api_fallback_includes_champions_league(self):
        today = datetime.now(APP_TIMEZONE).date()
        kickoff = datetime.combine(
            today + timedelta(days=1),
            datetime.min.time().replace(hour=12),
            tzinfo=APP_TIMEZONE,
        )
        event = {
            "commence_time": kickoff.isoformat(),
            "home_team": "Home",
            "away_team": "Away",
            "bookmakers": [
                {
                    "markets": [
                        {
                            "key": "totals",
                            "outcomes": [
                                {"name": "Over", "point": 2.5, "price": 2.0},
                                {"name": "Under", "point": 2.5, "price": 1.8},
                            ],
                        }
                    ]
                }
            ],
        }

        with (
            patch(
                "upcoming_fallback_sources.odds_api_quota",
                return_value=({"soccer_uefa_champs_league", "soccer_epl"}, 500),
            ),
            patch(
                "upcoming_fallback_sources.http_get_json",
                return_value=([event], {"x-requests-remaining": "499"}),
            ) as get_json,
        ):
            observations, metadata = fetch_odds_api_fallback(
                today,
                "test-key",
                horizon_days=2,
                reserve_credits=100,
                max_calls=1,
                leagues=("UEFA Champions League",),
            )

        self.assertEqual(len(observations), 1)
        self.assertEqual(observations[0]["league"], "UEFA Champions League")
        self.assertIn("soccer_uefa_champs_league", get_json.call_args.args[0])
        self.assertEqual(metadata["requests"], 1)


if __name__ == "__main__":
    unittest.main()
