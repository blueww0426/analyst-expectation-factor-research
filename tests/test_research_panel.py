"""Small synthetic examples covering calendars, PIT gates, and partition safety."""

import unittest

from analyst_factors.data.calendar import TradingCalendar
from analyst_factors.data.industry import industry_asof, industry_history
from analyst_factors.data.panel import validate_partition
from analyst_factors.data.point_in_time import DatedObservation, backward_match, forecast_availability
from analyst_factors.data.returns import compound_return
from analyst_factors.data.universe import historical_state, listing_event, state_event


class ResearchPanelTests(unittest.TestCase):
    def setUp(self):
        self.calendar = TradingCalendar(["2023-12-28", "2023-12-29", "2024-01-02", "2024-01-31", "2024-02-01"])

    def test_weekend_holiday_and_strict_lookup(self):
        self.assertEqual(self.calendar.previous("2024-01-01"), "2023-12-29")
        self.assertEqual(self.calendar.next("2023-12-30"), "2024-01-02")
        self.assertEqual(self.calendar.next("2023-12-29"), "2024-01-02")
        self.assertIsNone(self.calendar.previous("2023-12-28"))
        self.assertIsNone(self.calendar.next("2024-02-01"))

    def test_month_end_cross_year_and_incomplete_target(self):
        self.assertEqual(self.calendar.periods()[0]["last"], "2023-12-29")
        self.assertEqual(self.calendar.periods(False)[1]["first"], "2024-01-02")
        self.assertEqual(self.calendar.label_endpoints("2023-12", [1, 2]), {1: "2024-01-31", 2: None})

    def test_published_future_state_waits_until_effective(self):
        events = [state_event("AA", "2023-12-26", "2023-12-27"), state_event("AX", "2023-12-28", "2024-01-02")]
        self.assertEqual(historical_state(events, "2023-12-29", None, {"2"}), ("active", "non_st"))
        self.assertEqual(historical_state(events, "2024-01-02", None, {"2"})[0], "terminated")

    def test_late_announcement_and_unknown_initial(self):
        event = listing_event("暂停上市", "2024-01-03", "2024-01-02")
        self.assertEqual(historical_state([], "2024-01-02", None, {"2"}, [event]), ("unknown", "unknown"))
        self.assertEqual(historical_state([], "2024-01-03", None, {"2"}, [event])[0], "suspended_listing")
        self.assertEqual(historical_state([], "2024-01-03", "2", {"2"}, [event]), ("conflict", "st"))

    def test_same_day_state_conflict_remains_explicit(self):
        events = [DatedObservation("2024-01-02", value, "2023-12-29") for value in ["active", "terminated"]]
        self.assertEqual(backward_match(events, "2024-01-02").status, "conflict")
        self.assertEqual(historical_state([], "2024-01-02", "1", {"2"}, events)[0], "conflict")

    def test_industry_asof_no_future_or_cross_system(self):
        history, catalog = industry_history([
            ("000001", "S1", "体系一", "2024-01-01", "A", "甲"),
            ("000001", "S1", "体系一", "2024-02-01", "B", "乙"),
            ("000001", "S1", "体系一", "2024-02-01", "B", "乙"),
            ("000001", "S2", "体系二", "2023-01-01", "C", "丙"),
        ])
        self.assertEqual(industry_asof(history, "000001", "S1", "2023-12-31").status, "unknown")
        self.assertEqual(industry_asof(history, "000001", "S1", "2024-01-31").value, ("A", "甲"))
        self.assertEqual(industry_asof(history, "000001", "S1", "2024-02-01").value, ("B", "乙"))
        self.assertEqual(catalog[0]["extra_exact_rows"], 1)

    def test_forecast_availability_does_not_use_release_day(self):
        self.assertEqual(forecast_availability(self.calendar, "2023-12-28", "2023-12-29"), "2024-01-02")
        self.assertIsNone(forecast_availability(self.calendar, "2023-12-29", "2023-12-28"))

    def test_compound_and_missing_never_zero_filled(self):
        self.assertAlmostEqual(compound_return([0.10, -0.10]), -0.01)
        self.assertIsNone(compound_return([0.10, None]))
        self.assertIsNone(compound_return([]))
        self.assertEqual(compound_return([-1.0]), -1.0)
        with self.assertRaises(ValueError):
            compound_return([-1.01])

    def test_panel_joint_key_and_labels_are_isolated(self):
        key = {"stock_code": "000001", "research_month": "2024-01"}
        validate_partition([{**key, "close_price": 10}], "features")
        validate_partition([{**key, "forward_return_1m": None}], "labels")
        with self.assertRaisesRegex(ValueError, "重复"):
            validate_partition([key, key], "features")
        with self.assertRaisesRegex(ValueError, "未允许"):
            validate_partition([{**key, "forward_return_1m": 0.1}], "features")
        with self.assertRaisesRegex(ValueError, "未允许"):
            validate_partition([{**key, "tradability_status": "unknown"}], "features")
        with self.assertRaises(ValueError):
            validate_partition([{"stock_code": 1, "research_month": "2024-01"}], "features")


if __name__ == "__main__":
    unittest.main()
