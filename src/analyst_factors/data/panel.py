"""Candidate monthly panel contract, keeping forward labels out of feature rows."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date

PANEL_KEY = ("stock_code", "research_month")


@dataclass(frozen=True)
class Field:
    name: str
    meaning: str
    source: str
    calculation: str
    type_unit: str
    availability: str
    missing: str
    role: str
    decision: str = "待确认"


def dated_label(horizon: int) -> tuple[Field, ...]:
    """Return date metadata, isolated value, and quality flag for a horizon."""
    return (
        Field(f"return_end_date_{horizon}m", f"未来 {horizon} 月终点", "交易日历", "准确目标月的有效月末", "日期", "日历观察边界内", "目标月未完成或缺失", "标签元数据"),
        Field(f"forward_return_{horizon}m", f"未来 {horizon} 月收益", "TRD_Dalyr.Dretwd 候选", "指定起止交易日的完整日收益复利", "浮点，小数", "目标窗口结束且口径核验后", "缺市、缺日或收益不可判定", "标签"),
        Field(f"return_available_flag_{horizon}m", f"未来 {horizon} 月标签可用", "收益窗口校验", "逐期限检查钉住端点、缺口及退出记录", "布尔，可空", "目标窗口结束后", "尚未核验", "标签质量"),
    )


PANEL_FIELDS = (
    Field("stock_code", "证券代码", "Stkcd / Symbol", "经确认的历史证券键，按文本保存", "字符串", "识别证券时", "禁止缺失", "主键", "键类型已明确"),
    Field("research_month", "研究月份", "候选统一交易日历", "信号日所属 YYYY-MM", "字符串", "信号形成时", "禁止缺失", "主键", "键类型已明确"),
    Field("signal_date", "信号形成日", "候选统一交易日历", "候选市场月末交易日收盘", "日期", "收盘截点", "当月锚点不可定", "信号元数据"),
    Field("execution_date", "候选执行日", "候选统一交易日历", "信号之后首个日历会话", "日期", "预定执行计划，成交通知另记", "超出观测日历", "交易元数据"),
    Field("market_type", "历史市场类别", "TRD_Dalyr.Markettype", "截至信号已知市场观测", "分类字符串", "当日记录可用后", "未观测或身份冲突", "特征"),
    Field("listing_date", "首次上市日期", "AF_Co.Listdt / Updt", "按经确认的资料时点取值", "日期", "历史可用性核验后", "日期缺失、资料晚报或冲突", "特征"),
    Field("listing_age", "上市时长", "listing_date / signal_date", "候选自然日差", "整数，天", "信号截点", "首次上市时点未知", "特征"),
    Field("listing_status", "历史上市状态", "SPT_LTDSTACHG / SPT_Trdchg", "公告与执行均满足截点，保留未知/冲突", "分类字符串", "事件可知且生效", "期初或证据不足", "特征"),
    Field("st_status", "历史 ST 状态", "SPT_Trdchg / TRD_Dalyr.Trdsta", "事件向后匹配，与当日状态交叉核验", "分类字符串", "信号截点", "无证据或冲突", "特征"),
    Field("trading_status", "行情交易状态", "TRD_Dalyr.Trdsta", "保留信号日原状态码，禁止用前日代替", "分类字符串", "信号日行情可用后", "没有该日可用报价", "特征"),
    Field("universe_eligible", "选股样本资格", "历史市场、事件与基础资格规则", "只用信号截点信息按层筛选", "布尔，可空", "信号形成时", "待确认或信息不足", "质量"),
    Field("tradability_status", "执行可交易状态", "执行日行情及已知状态", "确定限制、观测到报价或未知分开", "分类字符串", "执行时点之后核验", "缺成交限制信息", "交易质量"),
    Field("industry_code", "历史行业代码", "STK_INDUSTRYCLASS.IndustryCode", "固定体系按 ImplementDate 向后匹配", "分类字符串", "已生效，真实公开时点待查", "未匹配或同日冲突", "特征"),
    Field("industry_name", "历史行业名称", "STK_INDUSTRYCLASS.IndustryName", "与代码同一有效记录", "字符串", "同 industry_code", "未匹配或同日冲突", "特征"),
    Field("close_price", "信号日收盘价", "TRD_Dalyr.Clsprc", "准确证券日匹配，核验 A 股单位", "浮点，人民币元", "信号日收盘值可用后", "无报价或无效价格", "特征"),
    Field("total_market_cap", "总市值", "TRD_Dalyr.Dsmvtll", "按原始单位核验后统一，信号日匹配", "浮点，千元人民币候选", "信号日收盘值可用后", "无报价或无效市值", "特征"),
    Field("float_market_cap", "流通市值", "TRD_Dalyr.Dsmvosd", "同总市值，区分口径", "浮点，千元人民币候选", "信号日收盘值可用后", "无报价或无效市值", "特征"),
    Field("monthly_return", "截至当月的历史收益", "TRD_Dalyr.Dretwd 候选", "完整月内日收益复利", "浮点，小数", "当月结束且行情可用后", "窗口不全或收益未知", "特征"),
    Field("analyst_coverage_flag", "当时有可用分析师覆盖", "AF_Forecast", "按平台发布日期映射、候选有效窗口和目标期检查", "布尔，可空", "信号截点", "覆盖或窗口无法核验", "质量"),
    Field("data_quality_flags", "输入质量标记", "逐输入校验", "记录缺行、冲突与时点问题，限信号可知信息", "字符串集合", "信号截点", "未执行核验", "质量"),
    Field("industry_match_flag", "历史行业匹配状态", "行业 As-of 诊断", "记录匹配、未匹配或冲突", "分类字符串", "信号截点", "未执行匹配", "质量"),
    Field("state_known_flag", "历史状态已核对标记", "事件与行情证据", "区分已知、未知与冲突", "分类字符串", "信号截点", "未执行核验", "质量"),
    *dated_label(1), *dated_label(3), *dated_label(6),
)


FORMAL_FIELDS = (
    *PANEL_FIELDS,
    Field("sample_split_main", "主研究分段", "研究配置", "按信号月年份", "字符串", "信号日", "禁止缺失", "信号元数据"),
    Field("sample_split_extended", "扩展研究分段", "研究配置", "按信号月年份", "字符串", "信号日", "禁止缺失", "信号元数据"),
    Field("listing_date_source", "上市日期来源", "AF_Co 或已见 A 股报价", "记录历史证据或可证下界", "分类字符串", "信号日", "日期未知", "质量"),
    Field("historical_universe_flag", "可验证的历史上市资格", "状态与行情", "历史 A 股且上市状态有当时证据", "布尔", "信号日", "未知不取真", "质量"),
    Field("st_known_flag", "ST 状态可确认", "状态与行情", "已知 ST 或非 ST", "布尔", "信号日", "未知不取真", "质量"),
    Field("quote_valid_flag", "必要行情有效", "当日价格、市值与成交金额", "必要正值齐全", "布尔", "信号日", "不可用不取真", "质量"),
    Field("eligibility_reason", "首个资格结果", "研究股票池规则", "按固定漏斗顺序分类", "字符串", "信号日", "禁止缺失", "质量"),
    Field("execution_close", "执行日观测收盘价", "TRD_Dalyr.Clsprc", "准确匹配执行日，未推定实际成交", "人民币元", "执行日后", "无有效报价", "交易质量"),
    Field("execution_trade_status", "执行日状态码", "TRD_Dalyr.Trdsta", "准确匹配执行日", "字符串", "执行日后", "无记录", "交易质量"),
    Field("return_start_date", "持有起点日期", "参考执行时钟", "信号之后首个参考会话", "日期", "执行日后", "会话未观测", "标签元数据"),
    *(Field(f"{prefix}_{horizon}m", meaning, "窗口与分区校验", "按 Stage 03-B 标签规则", dtype,
            "窗口结束后", "标签或边界不可判定", role)
      for horizon in (1, 3, 6)
      for prefix, meaning, dtype, role in (
          ("return_missing_reason", "收益窗口状态", "字符串", "标签质量"),
          ("return_cross_main", "跨主研究分段", "布尔", "标签质量"),
          ("return_cross_extended", "跨扩展研究分段", "布尔", "标签质量"),
          ("return_usable_main", "主分段标签可使用", "布尔", "标签质量"),
          ("return_usable_extended", "扩展分段标签可使用", "布尔", "标签质量"))),
)

PARTITION_ROLES = {"features": {"主键", "特征", "质量", "信号元数据"},
                   "labels": {"主键", "标签", "标签质量", "标签元数据"},
                   "execution": {"主键", "交易元数据", "交易质量"}}


def validate_partition(rows: Iterable[Mapping], partition: str, field_spec: tuple[Field, ...] = PANEL_FIELDS) -> None:
    """Validate the joint key and an explicit column whitelist for a panel partition."""
    allowed = {field.name for field in field_spec if field.role in PARTITION_ROLES[partition]}
    keys = set()
    for row in rows:
        if set(row) - allowed:
            raise ValueError(f"{partition} 包含未允许的列")
        security, month = (row.get(key) for key in PANEL_KEY)
        if not isinstance(security, str) or not security.strip() or not isinstance(month, str):
            raise ValueError("面板联合主键缺失或类型不正确")
        if len(month) != 7 or date.fromisoformat(month + "-01").isoformat()[:7] != month:
            raise ValueError("月份须为 YYYY-MM")
        key = security, month
        if key in keys:
            raise ValueError("面板联合主键重复")
        keys.add(key)
