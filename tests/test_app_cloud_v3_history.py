import contextlib
import io
import unittest
from unittest.mock import patch

import pandas as pd

with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
    import app_cloud_v3


class AppCloudV3HistoryTests(unittest.TestCase):
    def test_load_goal_history_includes_uefa_matches(self):
        domestic = pd.DataFrame(
            columns=["date", "league", "home_team", "away_team", "home_goals", "away_goals"]
        )
        uefa = pd.DataFrame(
            [
                {
                    "date": "2026-12-01",
                    "league": "UEFA Champions League",
                    "home_team": "Home",
                    "away_team": "Away",
                    "home_goals": 2,
                    "away_goals": 1,
                }
            ]
        )
        app_cloud_v3.load_goal_history.clear()
        with (
            patch.object(app_cloud_v3, "tables", return_value={"matches", "uefa_matches"}),
            patch.object(app_cloud_v3, "query", side_effect=[domestic, uefa]) as query,
        ):
            history = app_cloud_v3.load_goal_history(
                ("UEFA Champions League",),
                "2023-12-01",
                "2026-12-02",
            )

        self.assertEqual(len(history), 1)
        self.assertEqual(history.iloc[0]["league"], "UEFA Champions League")
        self.assertEqual(query.call_count, 2)


if __name__ == "__main__":
    unittest.main()
