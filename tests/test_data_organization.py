"""Local fixtures for the read-only inventory and reviewed file moves."""

import csv
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from src.analyst_factors.data.duplicate_detector import compare_assets
from src.analyst_factors.data.file_fingerprint import file_sha256
from src.analyst_factors.data.file_organizer import apply_plan, build_plan, sources_for
from src.analyst_factors.data.file_scanner import read_csv, scan


CONFIG = json.loads((Path(__file__).resolve().parents[1] / "configs/data_organization.yaml").read_text(encoding="utf-8"))
FIELDS = ("Stkcd", "Rptdt", "Fenddt", "ReportID", "DeclareDate", "AnanmID", "Brokern", "Feps")
ROW = ("000001", "2020-01-02", "2020-12-31", "12345678901234567890", "2020-01-03", "00001234567890123456", "Test", "1.25")


class DataOrganizationTests(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.base = Path(workspace.name).resolve()
        self.project = self.base / "project"
        self.source = self.base / "incoming"
        self.project.mkdir()
        self.source.mkdir()
        self.roots = sources_for(self.project, CONFIG, self.source)
        self.plan_path = self.project / "plan.json"
        (self.source / "AF_Forecast[DES][csv].txt").write_text(
            "\n".join(f"{field} [{field}] - test fixture" for field in FIELDS), encoding="utf-8")

    def export(self, name, rows):
        path = self.source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as stream:
            csv.writer(stream).writerows([FIELDS, *rows])
        return path

    def inventory(self):
        items = scan(self.roots, CONFIG)
        return items, build_plan(items, self.roots, self.project, CONFIG)

    def apply(self, plan):
        self.plan_path.write_text(json.dumps(plan), encoding="utf-8")
        return apply_plan(self.project, self.roots, CONFIG, self.plan_path, file_sha256(self.plan_path))

    def test_exact_duplicates_and_dry_run_unchanged(self):
        first = self.export("AF_Forecast.csv", [ROW])
        second = self.source / "AF_Forecast1.csv"
        second.write_bytes(first.read_bytes())
        before = {path: (file_sha256(path), path.stat().st_mtime_ns) for path in self.source.iterdir()}
        _, plan = self.inventory()
        self.assertEqual(sum(move["action"] == "quarantine_exact_copy" for move in plan["operations"]), 1)
        self.assertEqual(before, {path: (file_sha256(path), path.stat().st_mtime_ns) for path in self.source.iterdir()})
        self.assertFalse((self.project / "data").exists())

    def test_overlap_retains_all_and_preserves_text(self):
        first = self.export("AF_Forecast.csv", [ROW, (*ROW[:-1], "2")])
        self.export("AF_Forecast1.csv", [ROW, (*ROW[:-1], "3")])
        stats = read_csv(first, CONFIG["rules"]["AF_Forecast"], True)
        self.assertEqual(stats["stocks"], {"000001"})
        with first.open(newline="", encoding="utf-8") as stream:
            self.assertEqual(tuple(list(csv.reader(stream))[1]), ROW)
        _, plan = self.inventory()
        self.assertEqual(plan["relationships"][0]["shared_rows"], 1)
        self.assertEqual(plan["relationships"][0]["left_only_rows"], 1)
        self.assertTrue(all(move["action"] == "organize" for move in plan["operations"]))
        self.assertEqual(len({move["target"] for move in plan["operations"]}), 3)
        self.assertTrue(any(move["target"].endswith("_part01.csv") for move in plan["operations"]))
        self.assertTrue(any(move["target"].endswith("_part02.csv") for move in plan["operations"]))

    def test_different_date_batches_and_repeated_runs(self):
        self.export("AF_Forecast.csv", [ROW])
        self.export("AF_Forecast1.csv", [(ROW[0], "2021-01-02", *ROW[2:])])
        _, plan = self.inventory()
        self.assertEqual(plan["relationships"][0]["shared_rows"], 0)
        self.assertTrue(any("20210102_20210102" in move["target"] for move in plan["operations"]))
        self.assertEqual(self.apply(plan), 3)
        self.assertEqual(self.apply(plan), 0)
        items, second_plan = self.inventory()
        self.assertEqual(second_plan["operations"], [])
        self.assertEqual(sum(item["category"] == "analyst_forecasts" for item in items), 3)

    def test_existing_different_content_target_is_not_overwritten(self):
        first = self.export("AF_Forecast.csv", [ROW])
        _, plan = self.inventory()
        move = next(move for move in plan["operations"] if move["source"] == first.name)
        target = self.project / move["target"]
        target.parent.mkdir(parents=True)
        target.write_text("occupied", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            self.apply(plan)
        self.assertEqual(target.read_text(encoding="utf-8"), "occupied")
        self.assertTrue(first.exists())

    def test_logging_verification_and_recovery_paths(self):
        source = self.export("AF_Forecast.csv", [ROW])
        expected = file_sha256(source)
        _, plan = self.inventory()
        self.apply(plan)
        entries = [json.loads(line) for line in self.plan_path.with_name("moves.jsonl").read_text(encoding="utf-8").splitlines()]
        related = [entry for entry in entries if entry["source_absolute"] == str(source)]
        self.assertEqual([entry["status"] for entry in related], ["started", "verified"])
        target = Path(related[1]["target_absolute"])
        self.assertEqual(file_sha256(target), expected)
        target.rename(Path(related[1]["source_absolute"]))
        self.assertEqual(file_sha256(source), expected)

    @unittest.skipUnless(importlib.util.find_spec("openpyxl"), "optional Excel reader unavailable")
    def test_excel_equivalence_and_precision_loss(self):
        from openpyxl import Workbook

        self.export("AF_Forecast.csv", [ROW])
        book = Workbook()
        book.active.append(FIELDS)
        book.active.append(ROW)
        book.save(self.source / "AF_Forecast.xlsx")
        items = scan(self.roots, CONFIG)
        self.assertEqual(compare_assets(items, CONFIG["rules"])[0]["shared_rows"], 1)
        numeric_row = (1, *ROW[1:3], int(ROW[3]), *ROW[4:])
        for index, value in enumerate(numeric_row, 1):
            book.active.cell(2, index, value)
        book.save(self.source / "AF_Forecast.xlsx")
        items = scan(self.roots, CONFIG)
        self.assertEqual(compare_assets(items, CONFIG["rules"])[0]["shared_rows"], 0)

    def test_ignore_in_progress_and_reject_changed_plan(self):
        path = self.source / "AF_Forecast.csv.crdownload"
        path.write_bytes(b"partial download")
        items, plan = self.inventory()
        item = next(item for item in items if item["path"] == path)
        self.assertEqual((item["status"], item["sha256"]), ("temporary", ""))
        self.plan_path.write_text(json.dumps(plan), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            apply_plan(self.project, self.roots, CONFIG, self.plan_path, "0" * 64)


if __name__ == "__main__":
    unittest.main()
