"""Build and describe the control-factor table, without opening the label partition."""

from collections import defaultdict
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

import numpy as np

from analyst_factors.research_config import load_research_config
from analyst_factors.data.calendar import TradingCalendar
from analyst_factors.data.file_fingerprint import file_sha256
from analyst_factors.data.market_projection import contract_hash
from analyst_factors.data.panel_clock import monthly_signals, shift_month
from analyst_factors.data.panel_storage import assure_files, current_build, file_manifest, open_readonly, utc_now, write_json
from .baseline import CONTROL_IDS, controls_at_signal


def distribution(values: np.ndarray, *, extended: bool = False) -> dict:
    finite = values[np.isfinite(values)]
    result = {"n": len(finite), "missing": len(values) - len(finite), "rate": len(finite) / len(values) if len(values) else None}
    probabilities = (0, .01, .25, .5, .75, .99, 1) if extended else (.25, .5, .75)
    labels = ("min", "p01", "p25", "median", "p75", "p99", "max") if extended else ("p25", "median", "p75")
    result.update(zip(labels, map(float, np.quantile(finite, probabilities)) if len(finite) else [None] * len(labels)))
    return result


def paired_correlation(x: np.ndarray, y: np.ndarray) -> tuple[int, float | None]:
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    return len(x), float(np.corrcoef(x, y)[0, 1]) if len(x) > 1 and np.ptp(x) > 0 and np.ptp(y) > 0 else None


def summary(database: Path, features: Path, rules: dict, projection: dict) -> dict:
    """Aggregate eligible signal-time values, never matching to forward outcomes."""
    with closing(open_readonly(database)) as conn:
        conn.execute("ATTACH DATABASE ? AS f", (features.resolve().as_uri() + "?mode=ro",))
        records = conn.execute(f"""SELECT c.research_month,c.stock_code,x.industry_code,x.total_market_cap,
                              {', '.join('c.' + code for code in CONTROL_IDS)}
                              FROM controls c JOIN f.rows x USING(stock_code,research_month)
                              WHERE x.universe_eligible=1 ORDER BY c.research_month,c.stock_code""").fetchall()
        row_count = conn.execute("SELECT count(*) FROM controls").fetchone()[0]
    if not records:
        raise ValueError("正式合格股票池没有记录，无法验收核心控制")
    values = np.asarray([item[4:] for item in records], dtype=float)
    overall = {code: distribution(values[:, j], extended=True) for j, code in enumerate(CONTROL_IDS)}
    years, industries, months = defaultdict(list), defaultdict(list), defaultdict(list)
    for i, (month, _, industry, *unused) in enumerate(records):
        years[month[:4]].append(i)
        industries[industry or "UNKNOWN"].append(i)
        months[month].append(i)
    annual = {year: {code: distribution(values[indices, j]) for j, code in enumerate(CONTROL_IDS)}
              for year, indices in sorted(years.items())}
    by_industry = {code: {"rows": len(indices), "factors": {name: distribution(values[indices, j]) for j, name in enumerate(CONTROL_IDS)}}
                   for code, indices in sorted(industries.items())}
    size_groups = [[] for _ in range(5)]
    for indices in months.values():
        ranked = sorted((i for i in indices if records[i][3] is not None and records[i][3] > 0), key=lambda i: (records[i][3], records[i][1]))
        for group, members in enumerate(np.array_split(np.asarray(ranked, dtype=np.intp), 5)):
            size_groups[group].extend(members.tolist())
    by_size = {f"Q{i+1}": {"rows": len(indices), "factors": {code: distribution(values[indices, j]) for j, code in enumerate(CONTROL_IDS)}}
               for i, indices in enumerate(size_groups)}
    correlations = []
    for j, left in enumerate(CONTROL_IDS):
        for k, right in enumerate(CONTROL_IDS[j+1:], j+1):
            count, rho = paired_correlation(values[:, j], values[:, k])
            by_month = [value for indices in months.values()
                        if (value := paired_correlation(values[indices, j], values[indices, k])[1]) is not None]
            correlations.append({"left": left, "right": right, "pairs": count, "pearson": rho,
                                 "monthly_mean_pearson": float(np.mean(by_month)) if by_month else None,
                                 "valid_months": len(by_month)})
    return {"rows": row_count, "eligible_rows": len(records), "columns": 2 + len(CONTROL_IDS), "primary_key": ["stock_code", "research_month"],
            "parameters": rules["controls"], "market_benchmark": projection["benchmark"], "overall": overall,
            "annual": annual, "by_industry": by_industry, "by_size_quintile": by_size, "correlations": correlations}


def run(project: Path) -> Path:
    """Write the control table using projected past prices and feature keys only."""
    project, config = load_research_config(project)
    rules = config["panel_build"]
    directory, panel = current_build(project / rules["output_root"])
    if panel["config_sha256"] != contract_hash(rules):
        raise ValueError("配置与当前面板不一致，请使用已登记方案先构建面板")
    dependencies = ("features.sqlite3", "quotes.npy", "market.npy", "projection.json")
    assure_files(directory, panel, dependencies)
    implementation = {file.name: file_sha256(file) for file in (Path(__file__), Path(__file__).with_name("baseline.py"))}
    manifest_path = directory / "baseline_manifest.json"
    if manifest_path.is_file():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing["panel_build_id"] == panel["build_id"] and existing["implementation"] == implementation:
            assure_files(directory, existing, existing["files"])
            print("03-B：复核并复用同版本核心控制。")
            return directory

    projection = json.loads((directory / "projection.json").read_text(encoding="utf-8"))
    signals = monthly_signals(TradingCalendar(projection["sessions"]))
    by_code = {code: index for index, code in enumerate(projection["codes"])}
    momentum_rule = rules["controls"]["BF06"]
    if momentum_rule["minimum_coverage"] != 1.0:
        raise ValueError("当前动量口径仅支持完整市场日覆盖")
    grid = np.load(directory / "quotes.npy", mmap_mode="r")
    market = np.load(directory / "market.npy", mmap_mode="r")
    feature_path = directory / "features.sqlite3"
    with TemporaryDirectory(prefix="controls-", dir=directory) as work:
        local = Path(work)
        database = local / "baseline_factors.sqlite3"
        print("03-B：从信号特征分区及冻结行情计算六项控制。", flush=True)
        with closing(open_readonly(feature_path)) as features, closing(sqlite3.connect(database)) as conn:
            conn.execute(f"CREATE TABLE controls (stock_code TEXT NOT NULL, research_month TEXT NOT NULL, {', '.join(x + ' REAL' for x in CONTROL_IDS)}, PRIMARY KEY(stock_code,research_month)) WITHOUT ROWID")
            cursor = features.execute("SELECT stock_code,research_month,universe_eligible FROM rows ORDER BY stock_code,research_month")
            pending = []
            for code, month, eligible in cursor:
                record = (code, month)
                if eligible:
                    previous = signals.get(shift_month(month, -rules["controls"]["BF03"]["months"]))
                    start = signals.get(shift_month(month, -momentum_rule["lookback_months"]))
                    end = signals.get(shift_month(month, -momentum_rule["skip_months"]))
                    values = controls_at_signal(grid[by_code[code]], market, signals[month].index,
                                                previous.index if previous else None, start.index if start else None,
                                                end.index if end else None, rules["controls"])
                    pending.append((*record, *(values[key] for key in CONTROL_IDS)))
                else:
                    pending.append((*record, *([None] * len(CONTROL_IDS))))
                if len(pending) >= 20000:
                    conn.executemany("INSERT INTO controls VALUES (?,?,?,?,?,?,?,?)", pending)
                    pending.clear()
            conn.executemany("INSERT INTO controls VALUES (?,?,?,?,?,?,?,?)", pending)
            conn.commit()
        report = summary(database, feature_path, rules, projection)
        if report["rows"] != panel["rows_per_partition"]:
            raise ValueError("核心控制表键数量不等于正式信号面板")
        write_json(local / "baseline_summary.json", report)
        filenames = ("baseline_factors.sqlite3", "baseline_summary.json")
        manifest = {"stage": "03-B baseline-factors", "panel_build_id": panel["build_id"], "config_version": rules["version"],
                    "executed_at_utc": utc_now(), "projection_and_features": {name: panel["files"][name] for name in dependencies},
                    "implementation": implementation, "rows": report["rows"], "columns": report["columns"],
                    "primary_key": report["primary_key"], "month_range": panel["month_range"], "files": file_manifest(local, filenames)}
        for name in filenames:
            (local / name).replace(directory / name)
        write_json(manifest_path, manifest)
    return directory
