import os
import unittest
from unittest.mock import patch

import uefa_upcoming_cloud


class UefaUpcomingCloudTests(unittest.TestCase):
    class Client:
        closed = False

        def close(self):
            self.closed = True

    def test_main_persists_fixtures_without_connection_commit(self):
        connection = self.Client()
        observations = [
            {"league": "UEFA Champions League", "home_team": "Home", "away_team": "Away"}
        ]

        with (
            patch.dict(os.environ, {"API_FOOTBALL_KEY": "test-key"}),
            patch.object(
                uefa_upcoming_cloud,
                "fetch_api_football_fallback",
                return_value=(observations, {"requests": 1, "remaining": 99}),
            ),
            patch.object(uefa_upcoming_cloud, "connect_turso", return_value=connection),
            patch.object(uefa_upcoming_cloud, "ensure_table") as ensure_table,
            patch.object(
                uefa_upcoming_cloud,
                "persist_observations",
                return_value=(1, 0, 0),
            ) as persist,
        ):
            uefa_upcoming_cloud.main()

        ensure_table.assert_called_once_with(connection)
        persist.assert_called_once()
        self.assertTrue(connection.closed)

    def test_main_uses_odds_api_when_api_football_has_no_fixtures(self):
        connection = self.Client()
        observations = [
            {"league": "UEFA Champions League", "home_team": "Home", "away_team": "Away"}
        ]

        with (
            patch.dict(
                os.environ,
                {"API_FOOTBALL_KEY": "test-key", "ODDS_API_KEY": "odds-key"},
            ),
            patch.object(
                uefa_upcoming_cloud,
                "fetch_api_football_fallback",
                return_value=([], {"requests": 0, "error": "account suspended"}),
            ),
            patch.object(
                uefa_upcoming_cloud,
                "fetch_odds_api_fallback",
                return_value=(observations, {"requests": 1}),
            ) as odds_fallback,
            patch.object(uefa_upcoming_cloud, "connect_turso", return_value=connection),
            patch.object(uefa_upcoming_cloud, "ensure_table"),
            patch.object(
                uefa_upcoming_cloud,
                "persist_observations",
                return_value=(1, 0, 0),
            ) as persist,
        ):
            uefa_upcoming_cloud.main()

        odds_fallback.assert_called_once()
        self.assertEqual(
            odds_fallback.call_args.kwargs["leagues"],
            ("UEFA Champions League",),
        )
        self.assertEqual(persist.call_args.args[1], observations)
        self.assertTrue(connection.closed)


if __name__ == "__main__":
    unittest.main()
