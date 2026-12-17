"""Hand-checkable Stage 03-B tests, including future-data perturbation."""

from collections.abc import Iterable
import itertools
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

import numpy as np

from analyst_factors.data.calendar import TradingCalendar
from analyst_factors.data.formal_panel import eligibility, feature_rows, forward_rows, listing_age, window_label
from analyst_factors.data.industry import industry_history
from analyst_factors.data.market_projection import QUOTE_DTYPE, quote_grid
from analyst_factors.data.panel_clock import crosses_boundary, monthly_signals
from analyst_factors.data.panel_storage import create_partition, insert_partition
from analyst_factors.data.point_in_time import DatedObservation
from analyst_factors.data.universe import state_event
from analyst_factors.factors.baseline import amihud, controls_at_signal, log_cap, market_beta, sample_volatility
from analyst_factors.research_config import load_research_config


def synthetic_quotes(sessions: Iterable[str]) -> np.ndarray:
    sessions = list(sessions)
    result = np.zeros(len(sessions), dtype=QUOTE_DTYPE)
    result["close"] = 10
    result["cap"] = result["float_cap"] = 1000
    result["amount"] = 2_000_000
    result["market"] = result["state"] = 1
    return result


class FormalPanelTests(unittest.TestCase):
    def setUp(self):
        _, config = load_research_config(Path(__file__).resolve().parent)
        self.rules = {**config["panel_build"], "minimum_listing_sessions": 2}
        self.sessions = ("2022-11-30", "2022-12-01", "2022-12-30", "2023-01-03", "2023-01-31", "2023-02-01", "2023-02-28", "2023-03-01")
        self.signals = monthly_signals(TradingCalendar(self.sessions))
        self.signal = self.signals["2022-12"]
        self.quotes = synthetic_quotes(self.sessions)

    def records(self, quotes, listings=(), choices=()):
        history, _ = industry_history(choices or [("000001", "P0207", "教学", "2022-11-30", "A", "甲")])
        return list(feature_rows("000001", quotes, self.sessions, [self.signal], self.signals,
                                 [], [], list(listings), history, 1, {"2", "3"}, self.rules))

    def test_registered_splits_and_primary_observation(self):
        self.assertEqual(self.rules["primary_label_months"], 1)
        self.assertEqual(self.rules["analyst"]["window_days"], 90)
        self.assertEqual(self.rules["main"]["train"], [2020, 2022])
        self.assertTrue(crosses_boundary("2022-12-30", "2023-02-01", self.rules["main"]))
        self.assertFalse(crosses_boundary("2022-02-28", "2022-04-01", self.rules["main"]))
        self.assertIsNone(crosses_boundary("2026-11-30", None, self.rules["main"]))

    def test_listing_age_boundary_and_late_profile(self):
        future_profile = DatedObservation("2023-02-01", "2012-01-01", "2023-02-01")
        self.assertEqual(listing_age(self.sessions, 2, 1, [future_profile]), ("2022-12-01", 2, "first_observed_a_quote_lower_bound"))
        self.assertEqual(eligibility("active", "non_st", 1, True, self.rules), "listing_age_below_minimum")
        self.assertEqual(eligibility("active", "non_st", 2, True, self.rules), "eligible")
        self.assertEqual(eligibility("active", "unknown", 2, True, self.rules), "st_unknown_or_conflict")

    def test_unknown_st_is_not_promoted_to_normal(self):
        unrecognized = self.quotes.copy()
        unrecognized["state"][self.signal.index] = 0
        result = self.records(unrecognized, [DatedObservation("2022-12-01", "active", "2022-12-01")])[0]
        self.assertFalse(result["universe_eligible"])
        self.assertEqual(result["st_status"], "unknown")

    def test_prior_qualified_row_retained_when_future_delists(self):
        terminal = state_event("AX", "2023-01-04", "2023-01-31")
        key = {"stock_code": "000001", "research_month": self.signal.month}
        self.assertTrue(self.records(self.quotes, [terminal])[0]["universe_eligible"])
        out = forward_rows(key, self.signal, self.signals, self.quotes, self.sessions, [terminal], self.rules)
        self.assertEqual(out["return_missing_reason_1m"], "delisting_final_return_unknown")
        self.assertIsNone(out["forward_return_1m"])

    def test_execution_return_window_excludes_start_and_includes_end(self):
        values = self.quotes.copy()
        values["total"][3:6] = [.50, .10, -.10]
        key = {"stock_code": "000001", "research_month": self.signal.month}
        row = forward_rows(key, self.signal, self.signals, values, self.sessions, [], self.rules)
        self.assertEqual((row["return_start_date"], row["return_end_date_1m"]), ("2023-01-03", "2023-02-01"))
        self.assertAlmostEqual(row["forward_return_1m"], -.01)
        self.assertTrue(row["return_cross_main_1m"])
        self.assertFalse(row["return_usable_main_1m"])
        self.assertEqual(row["return_missing_reason_6m"], "right_censored")
        values["total"][5] = np.nan
        self.assertEqual(window_label(values, self.sessions, 3, 5, []), (None, "invalid_or_missing_daily_return"))

    def test_future_price_state_industry_and_missing_label_do_not_change_prior_features(self):
        later = self.quotes.copy()
        later[self.signal.index + 1:]["close"] = np.nan
        later[self.signal.index + 1:]["price"] = .5
        later[self.signal.index + 1:]["total"] = np.nan
        later[self.signal.index + 1:]["state"] = 2
        companies = [DatedObservation("2023-01-31", "terminated", "2022-12-29")]
        sectors = [("000001", "P0207", "教学", "2022-11-30", "A", "甲"),
                   ("000001", "P0207", "教学", "2023-01-03", "B", "乙")]
        self.assertEqual(self.records(self.quotes), self.records(later, companies, sectors))
        self.assertIsNone(window_label(later, self.sessions, 3, 5, [])[0])
        self.assertIsNotNone(window_label(self.quotes, self.sessions, 3, 5, [])[0])

    def test_primary_key_rejected_within_and_across_insert_batches(self):
        key = {"stock_code": "000001", "research_month": "2022-12"}
        with tempfile.TemporaryDirectory() as folder:
            conn = create_partition(Path(folder) / "labels.sqlite3", "labels")
            try:
                with self.assertRaisesRegex(ValueError, "重复"):
                    insert_partition(conn, "labels", [key, key])
                cols = [item[1] for item in conn.execute("PRAGMA table_info(rows)")]
                record = dict.fromkeys(cols) | key
                insert_partition(conn, "labels", [record])
                with self.assertRaises(sqlite3.IntegrityError):
                    insert_partition(conn, "labels", [record])
            finally:
                conn.close()

    def test_chunk_projection_and_repeat_are_identical(self):
        records = [("000001", day, "1", "1", "10", "20", "10", "200", "0.01", "0.02") for day in self.sessions]
        complete = np.empty((1, len(self.sessions)), dtype=QUOTE_DTYPE)
        chunked = np.empty_like(complete)
        full_codes = quote_grid(records, self.sessions, {"1"}, complete)
        chunks = itertools.chain(records[:3], records[3:6], records[6:])
        self.assertEqual(full_codes, quote_grid(chunks, self.sessions, {"1"}, chunked))
        for name in QUOTE_DTYPE.names:
            np.testing.assert_array_equal(complete[name], chunked[name])
        repeated = np.empty_like(complete)
        quote_grid(records, self.sessions, {"1"}, repeated)
        self.assertEqual(complete.tobytes(), repeated.tobytes())


class BaselineTests(unittest.TestCase):
    def test_cap_and_zero_turnover(self):
        self.assertIsNone(log_cap(0, 1000))
        self.assertIsNone(log_cap(-1, 1000))
        self.assertAlmostEqual(log_cap(1000, 1000), 13.81551056)
        self.assertAlmostEqual(amihud(np.array([.02, .9]), np.array([2_000_000., 0.]), 1, 1000000), .01)
        self.assertIsNone(amihud(np.array([.02, .9]), np.array([2_000_000., 0.]), 2, 1000000))

    def test_sample_volatility_and_paired_beta(self):
        self.assertAlmostEqual(sample_volatility(np.array([.01, -.01, 0., np.nan]), 3, 1), .01)
        self.assertAlmostEqual(market_beta(np.array([-.02, 0., .02, .5]), np.array([-.01, 0., .01, np.nan]), 3, 0), 2)
        self.assertIsNone(market_beta(np.array([1., 2.]), np.array([.5, .5]), 2, 0))

    def test_momentum_excludes_recent_month_and_all_future_perturbations(self):
        _, config = load_research_config(Path(__file__).resolve().parent)
        params = json.loads(json.dumps(config["panel_build"]["controls"]))
        for name in ("BF08", "BF11", "BF12"):
            params[name].update(market_sessions=3, minimum_pairs=2)
        quotes = synthetic_quotes(range(8))
        quotes["total"][:6] = [0, .10, -.05, .30, .20, .01]
        quotes["price"][:6] = np.arange(6) * .02
        market = np.arange(8) * .01
        result = controls_at_signal(quotes, market, 5, 2, 0, 2, params)
        self.assertAlmostEqual(result["BF06"], .045)
        self.assertAlmostEqual(result["BF03"], -(1.3 * 1.2 * 1.01 - 1))
        self.assertAlmostEqual(result["BF12"], 2)
        other = quotes.copy()
        other["total"][6:] = np.nan
        other["price"][6:] = -1
        other["close"][6:] = 999
        market[6:] = -1
        self.assertEqual(result, controls_at_signal(other, market, 5, 2, 0, 2, params))
        self.assertEqual(result, controls_at_signal(quotes[:6], market[:6], 5, 2, 0, 2, params))


if __name__ == "__main__":
    unittest.main()
