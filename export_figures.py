"""Export ten aggregate research figures from frozen development and test caches.

No factor, return, portfolio, or benchmark is recalculated here. Outputs are local
and must be reviewed against data licensing before any public distribution.
"""

from __future__ import annotations

import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3

import matplotlib.pyplot as plt
import numpy as np

from analyst_factors.performance.metrics import nav
from analyst_factors.research_pipeline.storage import ResearchContext
from analyst_factors.visualization.notebook import chinese_font


SPLITS = ("train", "validation", "test")
GROUPS = ("group_level", "group_revision", "group_dispersion", "group_attention")
COLORS = {
    "train": "#355C7D", "validation": "#E09F3E", "test": "#3D8361",
    "analyst_core": "#355C7D", "baseline_on_joint": "#E09F3E",
    "joint": "#3D8361", "s0_equal": "#8097A5", "000300": "#8B5E83",
}
OUTPUT_NAMES = (
    "single_factor_rank_ic", "factor_group_rank_ic", "cumulative_ic",
    "quintile_returns", "incremental_rank_ic", "development_nav",
    "test_nav", "drawdown", "turnover", "transaction_cost_sensitivity",
)


def _read_summary(path: Path) -> dict:
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        return {key: json.loads(value) for key, value in db.execute(
            "SELECT name,value_json FROM summary")}


def _read_monthly(path: Path, fields: str) -> list[dict]:
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        cursor = db.execute(f"SELECT {fields} FROM monthly")
        names = [item[0] for item in cursor.description]
        return [dict(zip(names, row, strict=True)) for row in cursor]


def load_results(project_root: Path | None = None) -> dict:
    """Read only validated aggregate caches for the fixed main research scheme."""
    root = (project_root or Path(__file__).resolve().parent).resolve()
    result = {}
    for period in ("development", "test"):
        context = ResearchContext(root, period=period, scheme="main")
        needed = ("factor-evaluation", "composite-evaluation", "performance")
        missing = [stage for stage in needed if not context.cache_valid(stage)]
        if missing:
            raise FileNotFoundError(f"{period} 正式缓存缺失或指纹不符：{', '.join(missing)}")
        result[period] = {
            "context": context,
            "single_summary": _read_summary(context.output("factor-evaluation")),
            "composite_summary": _read_summary(context.output("composite-evaluation")),
            "single_monthly": _read_monthly(context.output("factor-evaluation"),
                "factor_id,research_month,horizon,split,ic,rank_ic,actual_groups,groups_json"),
            "composite_monthly": _read_monthly(context.output("composite-evaluation"),
                "kind,research_month,horizon,split,n_signal,n_pair,coverage,"
                "cross_split_excluded,missing_count,ic,rank_ic,groups_json"),
            "performance": json.loads(context.output("performance").read_text(encoding="utf-8")),
        }
    return result


def _summary(data: dict, category: str, name: str, horizon: int, split: str) -> dict | None:
    period = "test" if split == "test" else "development"
    return data[period][f"{category}_summary"].get(f"{name}:{horizon}:{split}")


def _monthly(data: dict, category: str, split: str, *, name: str | None = None,
             horizon: int = 1) -> list[dict]:
    period = "test" if split == "test" else "development"
    rows = data[period][f"{category}_monthly"]
    key = "factor_id" if category == "single" else "kind"
    return sorted((row for row in rows if row["split"] == split and
                   row["horizon"] == horizon and (name is None or row[key] == name)),
                  key=lambda row: (row["research_month"], row[key]))


def _performance(data: dict, split: str) -> dict:
    return data["test" if split == "test" else "development"]["performance"]


def _style() -> None:
    plt.rcParams.update({
        "font.family": chinese_font(), "axes.unicode_minus": False,
        "figure.dpi": 120, "savefig.dpi": 180,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.22,
        "axes.titlesize": 13, "axes.labelsize": 10,
        "legend.frameon": False, "legend.fontsize": 9,
    })


def _figure(title: str, *, width: float = 11, height: float = 5):
    fig, ax = plt.subplots(figsize=(width, height), constrained_layout=True)
    ax.set_title(title, loc="left", fontweight="bold")
    return fig, ax


def _require(values: list, label: str) -> None:
    if not values:
        raise ValueError(f"缺少必要正式结果：{label}")


def single_factor_rank_ic(data: dict):
    names = sorted({row["factor_id"] for split in SPLITS for row in
                    _monthly(data, "single", split) if row["factor_id"] != "AF01"})
    _require(names, "单因子 Rank IC")
    fig, ax = _figure("单因子平均 Rank IC：训练、验证与独立测试", width=13, height=5.5)
    x = np.arange(len(names))
    for offset, split in enumerate(SPLITS):
        values = []
        for name in names:
            item = _summary(data, "single", name, 1, split)
            values.append(item["rank_ic"]["mean"] if item else np.nan)
        ax.bar(x + (offset - 1) * .26, values, width=.24, color=COLORS[split], label=split)
    ax.axhline(0, color="#34495E", linewidth=.8)
    ax.set_xticks(x, names, rotation=60, ha="right")
    ax.set_ylabel("月度平均 Rank IC")
    ax.legend(ncol=3)
    return fig


def factor_group_rank_ic(data: dict):
    fig, ax = _figure("四类分析师因子组平均 Rank IC")
    x = np.arange(len(GROUPS))
    for offset, split in enumerate(SPLITS):
        values = []
        for name in GROUPS:
            item = _summary(data, "composite", name, 1, split)
            values.append(item["rank_ic"]["mean"] if item else np.nan)
        ax.bar(x + (offset - 1) * .24, values, width=.22, color=COLORS[split], label=split)
    ax.axhline(0, color="#34495E", linewidth=.8)
    ax.set_xticks(x, ["预期水平", "预测修正", "预测分歧", "市场关注"])
    ax.set_ylabel("月度平均 Rank IC")
    ax.legend(ncol=3)
    return fig


def cumulative_ic(data: dict):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
    for ax, split in zip(axes, SPLITS, strict=True):
        for name in ("analyst_core", "baseline_on_joint", "joint"):
            rows = _monthly(data, "composite", split, name=name)
            observed = [(r["research_month"], r["ic"]) for r in rows if r["ic"] is not None]
            _require(observed, f"{split}/{name} 月度 IC")
            ax.plot([m for m, _ in observed], np.cumsum([v for _, v in observed]),
                    color=COLORS[name], label=name, linewidth=1.8)
        ax.set(title=split, xlabel="研究月份", ylabel="累计 Pearson IC")
        ax.tick_params(axis="x", rotation=55)
        ax.legend()
    fig.suptitle("综合因子累计 IC（各样本段独立起点）", fontweight="bold")
    return fig


def quintile_returns(data: dict):
    fig, ax = _figure("Joint 综合因子：一月五分组平均收益")
    x = np.arange(5)
    for offset, split in enumerate(SPLITS):
        groups = [json.loads(r["groups_json"]) for r in
                  _monthly(data, "composite", split, name="joint")]
        _require(groups, f"{split}/Joint 分组")
        means = []
        for group in range(5):
            values = [g["returns"][group] for g in groups if len(g["returns"]) > group and
                      g["returns"][group] is not None]
            means.append(float(np.mean(values)) if values else np.nan)
        ax.bar(x + (offset - 1) * .24, np.array(means) * 100,
               width=.22, color=COLORS[split], label=split)
    ax.axhline(0, color="#34495E", linewidth=.8)
    ax.set_xticks(x, [f"组{i}" for i in range(1, 6)])
    ax.set_ylabel("平均月收益（%）；实际不足五组时留空")
    ax.legend(ncol=3)
    return fig


def incremental_rank_ic(data: dict):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
    for ax, split in zip(axes, SPLITS, strict=True):
        base = {r["research_month"]: r["rank_ic"] for r in _monthly(
            data, "composite", split, name="baseline_on_joint")}
        joint = {r["research_month"]: r["rank_ic"] for r in _monthly(
            data, "composite", split, name="joint")}
        paired = [(m, joint[m] - base[m]) for m in sorted(set(base) & set(joint))
                  if base[m] is not None and joint[m] is not None]
        _require(paired, f"{split}/共同有效 Rank IC")
        ax.bar([m for m, _ in paired], [v for _, v in paired], color=COLORS[split])
        ax.axhline(0, color="#34495E", linewidth=.8)
        ax.set(title=f"{split}（{len(paired)} 个共同有效月）", xlabel="研究月份",
               ylabel="Joint − BF on Joint Rank IC")
        ax.tick_params(axis="x", rotation=60)
    fig.suptitle("共同股票池的增量预测能力：逐月 Rank IC 差值", fontweight="bold")
    return fig


def _strategy_rows(data: dict, split: str, kind: str, cost: float = 10) -> list[dict]:
    rows = [r for r in _performance(data, split)["monthly"] if
            r["split"] == split and r["kind"] == kind and r["cost_bps"] == cost]
    return sorted(rows, key=lambda r: r["research_month"])


def _index_rows(data: dict, split: str, code: str) -> dict[str, float | None]:
    return {r["research_month"]: r["price_return"] for r in
            _performance(data, split)["index_monthly"] if
            r["split"] == split and r["index_code"] == code}


def _nav_panel(ax, data: dict, split: str) -> None:
    primary = _strategy_rows(data, split, "joint")
    _require(primary, f"{split}/Joint 回测")
    months = [r["research_month"] for r in primary]
    for kind in ("joint", "analyst_core", "baseline_on_joint", "s0_equal"):
        cost = 0 if kind == "s0_equal" else 10
        mapping = {r["research_month"]: r["net_return"] for r in
                   _strategy_rows(data, split, kind, cost)}
        _require(list(mapping), f"{split}/{kind} 月度收益")
        values = nav([mapping.get(m) for m in months])
        if not any(v is not None for v in values):
            raise ValueError(f"缺少可绘制的正式净值：{split}/{kind}")
        ax.plot(months, values, label=kind, color=COLORS[kind], linewidth=1.7)
    index = _index_rows(data, split, "000300")
    _require(list(index), f"{split}/沪深300价格指数")
    levels = nav([index.get(m) for m in months])
    if not any(v is not None for v in levels):
        raise ValueError(f"缺少可绘制的正式指数净值：{split}/000300")
    ax.plot(months, levels, label="沪深300价格指数", color=COLORS["000300"],
            linestyle="--", linewidth=1.5)
    ax.set(title=split, xlabel="研究月份", ylabel="累计净值（起点 1）")
    ax.tick_params(axis="x", rotation=55)
    ax.legend(fontsize=8)


def development_nav(data: dict):
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), constrained_layout=True)
    for ax, split in zip(axes, ("train", "validation"), strict=True):
        _nav_panel(ax, data, split)
    fig.suptitle("开发期月度等权研究回测：训练与验证分开复利", fontweight="bold")
    return fig


def test_nav(data: dict):
    fig, ax = _figure("2025 年独立测试：月度等权研究回测", width=11, height=5)
    _nav_panel(ax, data, "test")
    return fig


def drawdown(data: dict):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
    for ax, split in zip(axes, SPLITS, strict=True):
        rows = _strategy_rows(data, split, "joint")
        _require(rows, f"{split}/Joint 回撤")
        levels = nav([r["net_return"] for r in rows])
        if not any(level is not None for level in levels):
            raise ValueError(f"缺少可绘制的正式回撤：{split}/Joint")
        peak = 1.0
        values = []
        for level in levels:
            if level is None:
                values.append(np.nan)
            else:
                peak = max(peak, level)
                values.append((level / peak - 1) * 100)
        ax.fill_between([r["research_month"] for r in rows], values, 0,
                        color=COLORS["joint"], alpha=.35)
        ax.set(title=split, xlabel="研究月份", ylabel="回撤（%）")
        ax.tick_params(axis="x", rotation=55)
    fig.suptitle("Joint 组合回撤（各样本段独立起点）", fontweight="bold")
    return fig


def turnover(data: dict):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
    for ax, split in zip(axes, SPLITS, strict=True):
        rows = _strategy_rows(data, split, "joint")
        _require(rows, f"{split}/Joint 换手率")
        if not any(r["half_total_turnover"] is not None for r in rows):
            raise ValueError(f"缺少可绘制的正式换手率：{split}/Joint")
        ax.bar([r["research_month"] for r in rows],
               [r["half_total_turnover"] * 100 if r["half_total_turnover"] is not None
                else np.nan for r in rows], color=COLORS[split])
        ax.set(title=split, xlabel="研究月份", ylabel="半双边换手率（%）")
        ax.tick_params(axis="x", rotation=55)
    fig.suptitle("Joint 组合月度换手率", fontweight="bold")
    return fig


def transaction_cost_sensitivity(data: dict):
    fig, ax = _figure("Joint 组合单边交易成本敏感性")
    costs = (0, 10, 20, 30)
    for split in SPLITS:
        metrics = _performance(data, split)["metrics"]
        values = []
        for cost in costs:
            key = f"joint:{cost:g}:{split}"
            item = metrics.get(key)
            if item is None or item["net"].get("cumulative_return") is None:
                raise ValueError(f"缺少必要正式结果：{key} 累计净收益")
            values.append(item["net"]["cumulative_return"] * 100)
        ax.plot(costs, values, marker="o", label=split, color=COLORS[split])
    ax.set_xticks(costs)
    ax.set(xlabel="单边交易成本（bp）", ylabel="样本段累计净收益（%）")
    ax.legend(ncol=3)
    return fig


def export_all(project_root: Path, output_dir: Path) -> list[Path]:
    """Validate all figures first, then save aggregate PNG files."""
    data = load_results(project_root)
    _style()
    built = []
    try:
        for name in OUTPUT_NAMES:
            built.append((name, globals()[name](data)))
        output_dir.mkdir(parents=True, exist_ok=True)
        paths = []
        for name, fig in built:
            path = output_dir / f"{name}.png"
            fig.savefig(path, bbox_inches="tight", facecolor="white")
            paths.append(path)
        return paths
    finally:
        for _, fig in built:
            plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output-dir", type=Path, help="默认：项目根目录/results/figures")
    args = parser.parse_args()
    root = args.project_root.resolve()
    output = args.output_dir or root / "results" / "figures"
    for path in export_all(root, output):
        print(path.resolve())


if __name__ == "__main__":
    main()
