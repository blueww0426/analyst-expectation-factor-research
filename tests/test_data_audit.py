"""Small fixtures test exact rows, conflicting keys, dates and coverage arithmetic."""

import csv
from collections import Counter, defaultdict
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from src.analyst_factors.data.audit import audit_table, create_table
from src.analyst_factors.data.coverage import cross_table, match_rate, summarize_quotes, summarize_small
from src.analyst_factors.data.file_fingerprint import file_sha256
from src.analyst_factors.data.file_scanner import valid_date


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = json.loads((ROOT / "configs/data_schema.yaml").read_text(encoding="utf-8"))
RULE = json.loads((ROOT / "configs/data_organization.yaml").read_text(encoding="utf-8"))["rules"]["AF_Forecast"]
FIELDS = ("Stkcd", "Rptdt", "Fenddt", "ReportID", "DeclareDate", "AnanmID", "Brokern", "Feps")
ROW = ("000001", "2020-01-02", "2020-12-31", "12345678901234567890", "2020-01-03", "00001234567890123456", "Test", "-1.25")


class AuditTests(unittest.TestCase):
    def make_csv(self, folder, name, rows):
        target = Path(folder) / name
        with target.open("w", encoding="utf-8", newline="") as stream:
            csv.writer(stream).writerows([FIELDS, *rows])
        return {"resolved": target, "file_size_bytes": target.stat().st_size, "field_names": json.dumps(FIELDS),
                "row_count": len(rows), "original_relative_path": name, "source_table": "AF_Forecast",
                "sha256": file_sha256(target), "date_ranges": "{}"}

    def test_chunking_dedup_conflicting_keys_and_string_identifiers(self):
        with tempfile.TemporaryDirectory() as folder:
            second_period = (*ROW[:2], "2021-12-31", *ROW[3:])
            files = [self.make_csv(folder, "part1.csv", [ROW, ROW, second_period]),
                     self.make_csv(folder, "part2.csv", [ROW, (*ROW[:-1], "2.00")])]
            hashes = [file_sha256(asset["resolved"]) for asset in files]
            outputs = []
            for chunk in (1, 200):
                with sqlite3.connect(":memory:") as connection:
                    summary, _ = audit_table(connection, files, SCHEMA["tables"]["AF_Forecast"], RULE, chunk)
                    context = {"codes": {}, "dates": {}, "forecast_publish_year": defaultdict(set)}
                    summarize_small(connection, "AF_Forecast", SCHEMA["tables"]["AF_Forecast"],
                                    SCHEMA["diagnostics"], summary, context)
                    payload = json.loads(connection.execute("SELECT payload FROM observations WHERE n=3").fetchone()[0])
                    self.assertEqual((payload["Stkcd"], payload["ReportID"], payload["AnanmID"]), (ROW[0], ROW[3], ROW[5]))
                    outputs.append(summary)
            self.assertEqual(outputs[0], outputs[1])
            summary = outputs[0]
            self.assertEqual((summary["rows"], summary["distinct_rows"], summary["duplicate_keys"], summary["conflicting_keys"]), (5, 3, 1, 1))
            self.assertEqual(summary["relationships"][0]["shared_distinct"], 1)
            self.assertEqual(summary["analyst"]["multiple_target_year_reports"], 1)
            self.assertEqual(summary["analyst"]["checks"]["negative_eps"], 2)
            self.assertEqual(hashes, [file_sha256(asset["resolved"]) for asset in files])

    def test_dates_preserve_missing_invalid_and_actual_record_order(self):
        self.assertEqual(valid_date("20240229"), "2024-02-29")
        for text in ("2024-02-00", "2023-02-29", "", "2024-2-29"):
            self.assertEqual(valid_date(text), "")
        with tempfile.TemporaryDirectory() as folder, sqlite3.connect(":memory:") as connection:
            bad_date = (*ROW[:2], "2020-12-00", *ROW[3:])
            blank_eps = (*ROW[:-1], "")
            files = [self.make_csv(folder, "part.csv", [bad_date, blank_eps])]
            summary, _ = audit_table(connection, files, SCHEMA["tables"]["AF_Forecast"], RULE, 1)
            self.assertEqual(summary["invalid_key_rows"], 1)
            self.assertEqual(summary["columns"]["Fenddt"]["invalid_dates"], 1)
            self.assertEqual(summary["columns"]["Feps"]["missing"], 1)

    def test_directional_match_and_backward_industry_join(self):
        self.assertEqual(match_rate({"000001", "000002"}, {"000002"})["rate"], 0.5)
        self.assertIsNone(match_rate(set(), {"000002"})["rate"])
        context = {"codes": {"AF_Forecast": {"000001", "000002"}, "TRD_Dalyr": {"000002"}},
                   "forecast_publish_year": {"2020": {"000001", "000002"}}, "quote_year": {"2020": {"000002"}},
                   "industry": {"test": {"000002": {"2019-01-01": {"past"}, "2021-01-01": {"future"}}}},
                   "annual_a_share_latest": {"2020": {"000002": ("2020-12-31", 1000)}}}
        result = cross_table(context)
        self.assertEqual(result["forecast_publication_year_matches"]["2020"]["matched"], 1)
        self.assertEqual(result["annual_industry"][0]["industry_analyst_coverage"], {"past": [1, 1]})

    def test_modified_input_stops_before_ingestion(self):
        with tempfile.TemporaryDirectory() as folder, sqlite3.connect(":memory:") as connection:
            meta = self.make_csv(folder, "part.csv", [ROW])
            path = meta["resolved"]
            path.write_bytes(path.read_bytes().replace(b"Test", b"Lost"))
            with self.assertRaisesRegex(ValueError, "指纹"):
                audit_table(connection, [meta], SCHEMA["tables"]["AF_Forecast"], RULE, 100)

    def test_terminal_transition_codes_and_quote_alignment(self):
        with sqlite3.connect(":memory:") as connection:
            create_table(connection)
            context = {"codes": {}, "dates": {}, "terminations": defaultdict(set),
                       "listings": {"000001": "2020-01-02"}, "index_dates": {"000001": {"2020-01-02", "2020-01-03"}}}
            for index, event in enumerate(("AT", "TX")):
                payload = json.dumps({"Stkcd": "000001", "Execudt": "2020-01-02", "Annoudt": "2020-01-02", "Chgtype": event})
                connection.execute("INSERT INTO observations VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                                   ("000001", str(index), bytes([index]), 1, 1, 1, payload, None, None, None, None, None, None))
            event_summary = {"quality": Counter()}
            summarize_small(connection, "SPT_Trdchg", SCHEMA["tables"]["SPT_Trdchg"], SCHEMA["diagnostics"], event_summary, context)
            self.assertEqual(event_summary["terminal_annual"], {"2020": 1})
            create_table(connection)
            for day, price, ret in (("2020-01-02", 10, 0), ("2020-01-03", 11, 0.1)):
                connection.execute("INSERT INTO observations VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                                   ("000001", day, b"hash", 1, 1, 1, None, "1", "2", ret, 100, price, price))
            summary = {"quality": Counter()}
            summarize_quotes(connection, SCHEMA["diagnostics"], summary, context)
            self.assertEqual(summary["terminated_codes_with_quotes"], 1)
            self.assertEqual(summary["after_termination_codes"], 1)
            self.assertEqual(summary["quality"]["comparable_return_checked"], 1)
            self.assertEqual(summary["quality"]["comparable_return_disagreement"], 0)


if __name__ == "__main__":
    unittest.main()
