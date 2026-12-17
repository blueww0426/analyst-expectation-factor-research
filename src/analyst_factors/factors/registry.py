"""Read the frozen factor catalogue without guessing unverified economic units."""

import json
from pathlib import Path


ANALYST = tuple(f"AF{i:02d}" for i in range(1, 19))
CONTROLS = ("BF01", "BF03", "BF06", "BF08", "BF11", "BF12")
ALL = ANALYST + CONTROLS


def load_registry(project: Path, build_ids: dict[str, str]) -> dict[str, dict]:
    """Return one complete, versioned record per implemented factor."""
    raw = json.loads((project / "configs/factor_registry.yaml").read_text(encoding="utf-8"))
    if set(raw["factors"]) != set(ALL):
        raise ValueError("因子登记与24项正式实现不一致")
    result = {}
    for factor_id in ALL:
        entry = raw["factors"][factor_id]
        stage = entry.get("source_build_stage", "stage_03b")
        family = entry.get("factor_family", "baseline")
        eps_price = factor_id in {"AF02", "AF03", "AF04", "AF05", "AF06", "AF10", "AF12", "AF13", "AF14"}
        eps_internal = factor_id in {"AF01", "AF07", "AF08", "AF09", "AF11"}
        lookbacks = {"AF04":"1 natural month", "AF05":"3 natural months", "AF06":"6 natural months",
            "AF07":"1 natural month", "AF08":"1 natural month", "AF09":"1 natural month",
            "AF10":"2 successive natural months", "AF13":"1 natural month",
            "AF15":"90 calendar days", "AF16":"current and previous natural month, each 90 days",
            "AF17":"30 calendar days", "AF18":"recent 30 versus prior 60 calendar days",
            "BF01":"signal date", "BF03":"1 market month", "BF06":"12–1 market months",
            "BF08":"60 market sessions", "BF11":"60 market sessions", "BF12":"252 market sessions"}
        units = {"BF01":"natural log CNY", "BF03":"decimal return", "BF06":"decimal return",
            "BF08":"daily decimal return standard deviation", "BF11":"decimal return per million CNY traded",
            "BF12":"dimensionless beta", "AF07":"proportion", "AF08":"proportion", "AF09":"proportion",
            "AF15":"distinct brokers", "AF17":"distinct security-level reports", "AF01":"Feps original unit unverified",
            "AF11":"Feps original unit unverified"}
        default = dict(raw["common"])
        default.update({
            "factor_id": factor_id, "source_build_id": build_ids[stage], "source_table": "AF_Forecast" if family != "baseline" else "TRD_Dalyr / IDX_Idxtrd",
            "economic_interpretation": {"level": "历史时点市场对目标财年每股盈利的预期水平或其变化",
                "revision": "相同目标财年预测的更新方向或幅度", "dispersion": "券商预测的不一致程度",
                "attention": "冻结预测库内可识别预测机构或研报活动", "baseline": "历史量价风险与交易特征控制"}[family],
            "forecast_target": "FY1" if family in {"level", "revision", "dispersion"} else "FY0–FY2" if family == "attention" else "not_applicable",
            "forecast_window": "90 calendar days" if family != "baseline" else "not_applicable",
            "lookback_period": lookbacks.get(factor_id, "90 calendar days or source-stage definition"),
            "weighting_method": "broker_latest_equal" if family in {"level", "revision", "dispersion"} else "not_applicable",
            "minimum_broker_count": 2 if family in {"level", "dispersion"} else None,
            "minimum_matched_broker_count": 2 if family == "revision" or factor_id == "AF13" else None,
            "raw_unit": units.get(factor_id, "EPS/price unit unverified" if eps_price else "dimensionless log count ratio" if factor_id in {"AF16", "AF18"} else "see definition"),
            "unit_verified": not (eps_price or eps_internal),
            "valid_start": "2018-01 panel start; actual first non-null in build summary", "valid_end": "2026-09 for unified study; source values retained through 2026-11",
            "left_censoring_rule": "require full available history and listing exposure; preserve upstream reason",
            "right_censoring_rule": "exclude 2026-10 and 2026-11 from unified study",
            "default_representation": "raw", "candidate_role": "alternative", "alternative_definition": "see source-stage diagnostics",
            "redundancy_group": "none", "measurement_risk": "EPS currency, multiplier, share basis unverified" if eps_price else "historical identity and source completeness" if family == "attention" else "see source-stage report",
            "implementation_module": {"level":"factors/analyst_level.py", "revision":"factors/analyst_revision.py", "dispersion":"factors/analyst_dispersion.py", "attention":"factors/analyst_attention.py", "baseline":"factors/baseline.py"}[family],
        })
        default.update(entry)
        if factor_id == "AF01":
            default["minimum_broker_count"] = 1
        if factor_id == "AF14":
            default["minimum_broker_count"] = 4
        if factor_id in {"AF04", "AF05", "AF06", "AF07", "AF08", "AF09", "AF10", "AF13"}:
            default["minimum_broker_count"] = 2
        if factor_id == "AF03":
            default["minimum_matched_broker_count"] = 2
        if factor_id in {"AF15", "AF16", "AF17", "AF18"}:
            default["minimum_broker_count"] = None
        if factor_id in {"AF16", "AF18"}:
            default["raw_unit"] = "dimensionless log count ratio"
        result[factor_id] = default
    return result
