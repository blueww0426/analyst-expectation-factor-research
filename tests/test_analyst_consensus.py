"""Labelled synthetic cases for analyst record identity, clocks and aggregation."""

from contextlib import closing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

from analyst_factors.analyst.consensus import Report, snapshots, summarize
from analyst_factors.analyst.consensus_stage import produce
from analyst_factors.analyst.forecast_loader import create_forecast_table, fiscal_offset, normalize, parse_signature
from analyst_factors.data.calendar import TradingCalendar
from analyst_factors.research_config import load_research_config


class AnalystConsensusTests(unittest.TestCase):
    calendar = TradingCalendar(["2024-02-28", "2024-02-29", "2024-03-01", "2024-03-04",
                               "2024-04-29", "2024-04-30", "2024-05-06", "2024-12-31", "2025-01-02"])
    _, config = load_research_config(Path(__file__).resolve().parents[1])
    rules = config["analyst_consensus"]

    def raw(self, **changes):
        fields = dict(code="000001", written="2024-02-28", target="2024-12-31", rid="009999999999999999999",
                      released="2024-02-28", signature="000123456789012345678, 000007",
                      broker="  A  B ", eps="1.2")
        fields.update(changes)
        return tuple(fields.values())

    def report(self, name, broker, value, author, pub="2024-02-28", available="2024-02-29"):
        return Report(name, pub, pub, available, broker, value, tuple(author.split("|")) if author else ())

    def result(self, records, signal="2024-03-04", window=90):
        result = snapshots(records, signal, (window,), window)[window]
        return {r[6]: r for r in summarize("000001", signal[:7], signal, "2024-12-31", 0, window, result)}

    def test_text_identifiers_keep_leading_zeros_and_precision(self):
        row = normalize(self.raw(), self.calendar, self.rules)
        self.assertEqual(row[8], "000001")
        self.assertEqual(row[11], "009999999999999999999")
        self.assertEqual(row[13], "000007|000123456789012345678")
        self.assertEqual(row[14], "A B")
        self.assertEqual(row[:8], self.raw())

    def test_unfamiliar_signatures_do_not_invent_ids(self):
        self.assertEqual(parse_signature("007/009", self.rules["analyst_id_delimiters"]), ("", "unresolved"))
        self.assertEqual(parse_signature("007,007", self.rules["analyst_id_delimiters"]), ("007", "single"))

    def test_date_flags_missing_inversion_and_invalid(self):
        for changes, reason in (({"released": ""}, "missing_publication"),
                                ({"released": "2024-02-27"}, "publication_before_report"),
                                ({"released": "2024-02-30"}, "invalid_date"),
                                ({"released": "2025-01-02"}, "no_next_session")):
            row = normalize(self.raw(**changes), self.calendar, self.rules)
            self.assertIsNone(row[16])
            self.assertEqual(row[17], reason)

    def test_calendar_weekend_holiday_and_month_end(self):
        for day, expected in (("2024-03-02", "2024-03-04"), ("2024-05-01", "2024-05-06"),
                              ("2024-02-29", "2024-03-01")):
            row = normalize(self.raw(released=day), self.calendar, self.rules)
            self.assertEqual(row[16], expected)
        row = self.report("1", "A", 7, "", "2024-02-29", "2024-03-01")
        self.assertFalse(self.result([row], "2024-02-29"))
        self.assertEqual(self.result([row], "2024-03-01")["broker_latest"][8], 7)

    def test_window_exact_natural_day_boundary(self):
        row = self.report("1", "A", 7, "1", "2024-01-01", "2024-01-02")
        self.assertTrue(self.result([row], "2024-03-30"))
        self.assertFalse(self.result([row], "2024-03-31"))
        self.assertFalse(self.result([row], "2024-01-01"))

    def test_fiscal_years_and_rollover(self):
        self.assertEqual(fiscal_offset("2024-12-31", "2024-12-31"), 0)
        self.assertEqual(fiscal_offset("2024-12-31", "2025-12-31"), 1)
        self.assertEqual(fiscal_offset("2025-01-31", "2025-12-31"), 0)
        self.assertEqual(fiscal_offset("2025-01-31", "2027-12-31"), 2)
        self.assertIsNone(fiscal_offset("2025-01-31", "2024-12-31"))
        self.assertIsNone(fiscal_offset("2025-01-31", "2025-09-30"))
        self.assertFalse(normalize(self.raw(target="2024-09-30"), self.calendar, self.rules)[20])

    def test_preserve_negative_zero_near_zero_and_distinct_missing(self):
        for token, eps, status in (("-1", -1.0, "valid"), ("0", 0.0, "valid"), (".001", .001, "valid"),
                                    ("", None, "blank"), ("NaN", None, "nonfinite"), ("?", None, "unparseable")):
            row = normalize(self.raw(eps=token), self.calendar, self.rules)
            self.assertEqual((row[15], row[18]), (eps, status))
        self.assertTrue(normalize(self.raw(eps=".001"), self.calendar, self.rules)[21])

    def test_report_joint_signature_collapses_rows(self):
        first = self.report("1", "A", 1, "01")
        second = self.report("1", "A", 1, "02")
        result = self.result([first, second])
        self.assertEqual(result["report_equal"][12], 1)
        self.assertEqual(result["broker_latest"][12], 1)
        self.assertEqual(result["analyst_latest"][12], 2)

    def test_three_methods_latest_and_hand_calculation(self):
        reports = [self.report("early", "A", 0, "01"), self.report("late", "A", 3, "01|02", "2024-03-01", "2024-03-04"),
                   self.report("other", "B", 6, "03"), self.report("missing_broker", None, -1, "")]
        evaluated = self.result(reports)
        self.assertAlmostEqual(evaluated["broker_latest"][8], 4.5)
        self.assertAlmostEqual(evaluated["report_equal"][8], 2)
        self.assertAlmostEqual(evaluated["analyst_latest"][8], 4)
        self.assertEqual(evaluated["report_equal"][19:21], (1, 1))

    def test_tie_is_reproducible_and_exclusion_sensitivity(self):
        reports = [self.report("999", "A", 1, ""), self.report("001", "A", 3, ""), self.report("10", "B", 4, "")]
        result = self.result(reports)
        self.assertEqual(result, self.result(reports[::-1]))
        self.assertEqual(result["broker_latest"][8], 3)
        self.assertEqual(result["broker_latest"][24], 1)
        self.assertEqual(result["broker_exclude_ties"][8], 4)
        duplicate = self.result([self.report("001", "A", 1, ""), reports[0]])
        self.assertEqual(duplicate["broker_latest"][23:25], (1, 0))

    def test_conflicting_report_excluded_only_when_visible(self):
        a = self.report("1", "A", 1, "01")
        b = self.report("1", "A", 5, "01", "2024-03-01", "2024-03-04")
        c = self.report("2", "B", -2, "01")
        self.assertEqual(self.result([a, b, c], "2024-02-29")["broker_latest"][8], -.5)
        result = self.result([a, b, c])
        self.assertEqual(result["broker_latest"][8], -2)
        self.assertEqual(result["broker_latest"][21], 1)

    def test_future_eps_perturbation_insert_and_truncation(self):
        past = [self.report("a", "A", 1, "01"), self.report("b", "B", 2, "02")]
        future = self.report("a", "A", 50, "01", "2024-03-04", "2024-05-06")
        modified = self.report("a", "A", -500, "01", "2024-03-04", "2024-05-06")
        added = self.report("new", "C", 999, "03", "2024-04-30", "2024-05-06")
        signal = "2024-03-04"
        actual = self.result(past+[future], signal)
        self.assertEqual(actual, self.result(past+[modified, added], signal))
        self.assertEqual(actual, self.result([r for r in past+[future] if r.published<signal], signal))

    def test_sqlite_joint_key_no_uncovered_loss_and_repeated_output(self):
        with TemporaryDirectory() as work, closing(sqlite3.connect(":memory:")) as raw:
            feature = Path(work) / "feature.sqlite3"
            with closing(sqlite3.connect(feature)) as panel:
                panel.execute("CREATE TABLE rows(stock_code TEXT,research_month TEXT,signal_date TEXT,PRIMARY KEY(stock_code,research_month))")
                panel.executemany("INSERT INTO rows VALUES (?,?,?)", [
                    ("000001","2024-02","2024-02-29"), ("000002","2024-02","2024-02-29")])
                panel.commit()
            create_forecast_table(raw)
            for item in (self.raw(), self.raw(rid="007", target="2025-12-31"),
                         self.raw(rid="008", target="2024-06-30"), self.raw(rid="009", eps=""),
                         self.raw(rid="010", released="2024-02-29"), self.raw(code="600003")):
                values = normalize(item, self.calendar, self.rules)
                raw.execute(f"INSERT INTO forecast VALUES ({','.join('?' for _ in values)})", values)
            results = []
            for _ in range(2):
                with closing(sqlite3.connect(":memory:", uri=True)) as result:
                    produce(raw, result, feature, self.rules, (30, 90), 90)
                    results.append(result.execute("SELECT * FROM consensus ORDER BY 1,2,4,7,8").fetchall())
                    self.assertEqual(result.execute("SELECT count(*) FROM main_consensus").fetchone()[0], 2)
                    first = results[-1][0]
                    with self.assertRaises(sqlite3.IntegrityError):
                        result.execute(f"INSERT INTO consensus VALUES ({','.join('?' for _ in first)})", first)
                    result.execute("ATTACH DATABASE ? AS base", (str(feature),))
                    joined = result.execute("""SELECT x.stock_code,c.consensus_eps FROM base.rows x LEFT JOIN
                        (SELECT stock_code,research_month,consensus_eps FROM main_consensus WHERE relative_fiscal_year='FY0') c
                        USING(stock_code,research_month) ORDER BY 1""").fetchall()
                    self.assertEqual(joined, [("000001", 1.2), ("000002", None)])
            self.assertEqual(results[0], results[1])


if __name__ == "__main__":
    unittest.main()
