"""Disk-backed projection of frozen daily quotes, shared by panel and controls."""

from collections.abc import Iterable
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .audit import SECURITY_CODE, number
from .file_fingerprint import file_sha256
from .panel_diagnostics import projected_rows, reference_calendar


QUOTE_DTYPE = np.dtype([("close", "f8"), ("cap", "f8"), ("float_cap", "f8"), ("amount", "f8"),
                        ("total", "f8"), ("price", "f8"), ("market", "u1"), ("state", "u1")])


def input_fingerprints(paths: dict[str, list[Path]], audited: dict, root: Path) -> dict:
    """Record the expected frozen manifest, without re-running the prior audit."""
    return {code: [{"path": item.relative_to(root).as_posix(), "sha256": entry["sha256"], "bytes": entry["bytes"]}
                   for item, entry in zip(files, audited["tables"][code]["files"], strict=True)]
            for code, files in paths.items()}


def assert_fingerprints(identity: dict, root: Path, *, tables: Iterable[str] | None = None) -> None:
    """Fail if frozen inputs have changed since their recorded hashes."""
    for code in tables if tables is not None else identity:
        for item in identity[code]:
            path = root / item["path"]
            if path.stat().st_size != item["bytes"] or file_sha256(path) != item["sha256"]:
                raise ValueError(f"冻结输入指纹发生变化：{path.name}")


def contract_hash(contract: dict) -> str:
    """Stable digest of a JSON-compatible configuration contract."""
    return sha256(json.dumps(contract, ensure_ascii=True, sort_keys=True).encode()).hexdigest()


def quote_grid(rows: Iterable[tuple[str, ...]], sessions: tuple[str, ...], a_markets: set[str], grid: np.ndarray) -> list[str]:
    """Project chronological or unordered chunks to one A-share security/session grid."""
    securities = []
    by_code = {}
    by_date = {day: index for index, day in enumerate(sessions)}
    for field in ("close", "cap", "float_cap", "amount", "total", "price"):
        grid[field] = np.nan
    grid["market"] = 0
    grid["state"] = 0
    for code, day, market, state, *numeric in rows:
        if market not in a_markets or not SECURITY_CODE.fullmatch(code) or day not in by_date:
            continue
        if code not in by_code:
            by_code[code] = len(securities)
            securities.append(code)
        row, col = by_code[code], by_date[day]
        if grid["market"][row, col]:
            raise ValueError("冻结 A 股行情出现重复证券日键")
        values = [number(value) for value in numeric]
        grid[row, col] = (*[value if value is not None else np.nan for value in values],
                          int(market), int(state) if state.isascii() and state.isdigit() and int(state) < 256 else 0)
    return securities


def build_projection(directory: Path, paths: dict, audited: dict, identity: dict, rules: dict) -> dict:
    """Build the stage's bounded on-disk input once, without storing production labels."""
    calendar, _ = reference_calendar(paths["IDX_Idxtrd"], rules["reference_index_code"])
    sessions = tuple(day for day in calendar.sessions if int(day[:4]) >= rules["first_market_year"])
    market = np.full(len(sessions), np.nan)
    closes = np.full(len(sessions), np.nan)
    by_date = {day: index for index, day in enumerate(sessions)}
    index_code = rules["price_benchmark_code"]
    for code, day, close, daily in projected_rows(paths["IDX_Idxtrd"], ("Indexcd", "Idxtrd01", "Idxtrd05", rules["index_price_return_field"])):
        if code == index_code and day in by_date:
            index = by_date[day]
            value = number(daily)
            market[index] = value * rules["index_price_return_scale_to_decimal"] if value is not None else np.nan
            closes[index] = number(close)
    valid = np.isfinite(closes[1:]) & np.isfinite(closes[:-1]) & (closes[:-1] > 0) & np.isfinite(market[1:])
    price_return = closes[1:][valid] / closes[:-1][valid] - 1
    matches = int(np.count_nonzero(np.abs(price_return - market[1:][valid]) <= rules["benchmark_close_return_tolerance"]))
    index_description = audited["tables"]["IDX_Idxtrd"]["indexes"][index_code]
    if not len(price_return) or matches / len(price_return) < rules["benchmark_minimum_close_agreement"]:
        raise ValueError("市场指数收益未通过相邻收盘价格口径核验")
    grid = np.lib.format.open_memmap(directory / "quotes.npy", mode="w+", dtype=QUOTE_DTYPE,
                                    shape=(audited["tables"]["TRD_Dalyr"]["code_count"], len(sessions)))
    fields = ("Stkcd", "Trddt", "Markettype", "Trdsta", "Clsprc", "Dsmvtll", "Dsmvosd", "Dnvaltrd",
              rules["daily_total_return_field"], rules["daily_price_return_field"])
    print("03-B：指数单位核验通过，流式读取冻结 A 股行情。", flush=True)
    codes = quote_grid(projected_rows(paths["TRD_Dalyr"], fields), sessions,
                       set(audited["diagnostics"]["a_share_market_codes"]), grid)
    grid.flush()
    del grid
    if not codes:
        raise ValueError("未生成任何 A 股行情输入")
    np.save(directory / "market.npy", market)
    metadata = {"codes": codes, "sessions": sessions, "inputs": identity,
                "projection_rules": {key: rules[key] for key in ("reference_index_code", "price_benchmark_code", "first_market_year",
                                                                 "daily_total_return_field", "daily_price_return_field", "index_price_return_field",
                                                                 "index_price_return_scale_to_decimal")},
                "benchmark": {"code": index_code, **index_description, "pairs": len(price_return), "close_ratio_agreement": matches,
                              "scale_to_decimal": rules["index_price_return_scale_to_decimal"]}}
    (directory / "projection.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return metadata
