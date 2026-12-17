"""Render local validation, dictionary, download reconciliation and stage decisions."""

from collections import Counter, defaultdict
from pathlib import Path
import json
import re

from .inventory import date_summary, table
from .research_feasibility import factor_rows, TEACHING


def save(path: Path, sections: list[str]) -> None:
    path.write_text("\n\n".join(sections) + "\n", encoding="utf-8")


def official_fields(path: Path) -> dict:
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            text = path.read_text(encoding=encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        return {}
    pattern = r"^\s*([A-Za-z]\w*)\s*\[([^\]\r\n]+)\]\s*-[ \t]*(.*)$"
    return {field: (label, detail.strip()) for field, label, detail in re.findall(pattern, text, re.M)}


def dictionary(assets: list[dict], results: dict, schema: dict, config: dict) -> list[str]:
    descriptions = defaultdict(lambda: defaultdict(set))
    for asset in assets:
        path = asset.get("resolved")
        code = asset["source_table"]
        if not path or asset["file_format"] != "txt" or asset["completeness_status"] != "dictionary" or code not in results["tables"]:
            continue
        for field, definition in official_fields(path).items():
            descriptions[code][field].add(definition)
    sections = ["官方定义以本地 CSMAR 字段说明为据。未给单位或仅指向外部手册的列保留待确认。内部名称仅为候选。缺失率按可用 CSV 原始行中该字段存在的行计，空字符串或全空白为缺失；标识符保持字符串。"]
    for code, item in results["tables"].items():
        definition = schema["tables"][code]
        rule = config["rules"][code]
        rows = []
        for field, measured in item["columns"].items():
            definitions = sorted(descriptions[code][field])
            label = " / ".join(dict.fromkeys(record[0] for record in definitions)) or "待确认"
            description = " / ".join(dict.fromkeys(record[1] or "当地字段说明未补充定义" for record in definitions)) or "未找到当地官方定义"
            unit = schema.get("units", {}).get(code, {}).get(field, "官方导出说明未明确或不适用")
            if field in rule["dates"]:
                dtype, use = "日期文本，解析后用于审计", "日期覆盖与历史时点核验"
            elif field in definition.get("numeric", []):
                dtype, use = "数值文本，审计时解析有限值", rule["purpose"]
            else:
                dtype, use = "字符串", "候选联合主键" if field in definition["key"] else rule["purpose"]
            fraction = measured["missing"] / measured["rows_with_field"] if measured["rows_with_field"] else 0
            standardized = definition.get("names", {}).get(field, field.lower())
            audit = []
            if measured["invalid_dates"]:
                audit.append(f'无效或不完整日期 {measured["invalid_dates"]:,}')
            if measured["invalid_numeric"]:
                audit.append(f'不可转有限数值 {measured["invalid_numeric"]:,}')
            if len(definitions) > 1:
                audit.append("官方定义存在多个版本")
            rows.append((field, label, description, unit, dtype, f'{measured["missing"]:,} / {fraction:.3%}', standardized, use, "、".join(audit)))
        sections += [f'### {rule["name"]}（`{code}`）',
                     f'观测粒度为{definition["grain"]}。候选主键为 `{" + ".join(definition["key"])}`。',
                     table(["官方字段", "中文名称", "当地官方定义", "官方单位或待确认", "审计类型", "缺失数 / 率", "候选内部字段", "用途", "附注"], rows)]
    return sections


def completeness(results: dict) -> list[str]:
    threshold = results["threshold_files"]
    orders = []
    for folder in results["supporting_orders"]:
        order = re.search(r"[0-9]{6,}", folder)
        order_ref = order.group() if order else "未识别"
        number_of_files = sum(f"/{folder}/" in asset["original"] for data in results["tables"].values() for asset in data["files"])
        counts = [asset["rows"] for data in results["tables"].values() for asset in data["files"] if f"/{folder}/" in asset["original"]]
        observed = "、".join(f"{count:,}" for count in counts) or "仅有字节级副本或支持文件"
        orders.append((folder, order_ref, number_of_files, observed, "核对原查询总数、查询过滤条件、导出分卷列表及最后一卷"))
    sections = ["所有活跃 CSV 均按字段说明与哈希核验后读取。本地订单文件夹名可作人工核对线索。目录内版权声明不提供查询总记录数。以下各订单的导出完整性均为**尚未确认**。",
        table(["订单目录", "目录中订单编号候选", "参与审计的 CSV", "观察到的有效分卷行数", "人工核对"], orders),
        f"盘点共有 {len(threshold)} 个 CSV 恰好达到 1,000,000 行，其中 {sum(bool(row['exact_copy_of']) for row in threshold)} 个是字节级副本。不能由行数或文件名推断截断，也不能以找到一份小尾卷就证明订单没有漏卷。",
        table(["表", "原下载文件", "同内容副本对应主文件"], ((row["table"], row["original"], row["exact_copy_of"]) for row in threshold))]
    for code, item in results["tables"].items():
        if not item["files"]:
            continue
        sections += [f"### {code} 分卷",
            table(["原路径", "归档名", "行数", "各日期范围", "坏行"], ((file["original"], file["file"], f'{file["rows"]:,}', date_summary(file["ranges"]), file["malformed"]) for file in item["files"]))]
        shared = [pair for pair in item["relationships"] if pair["shared_distinct"]]
        if shared:
            sections.append(table(["分卷 A", "分卷 B", "全字段相同的不同记录数"], ((item["files"][pair["left"]]["file"],
                            item["files"][pair["right"]]["file"], f'{pair["shared_distinct"]:,}') for pair in shared)))
        sections.append(f'该表 {len(item["field_versions"])} 种字段版本。跨文件完全相同的不同记录 {item["shared_distinct_rows"]:,} 条。同候选键有不同内容 {item["conflicting_keys"]:,} 组。')
    return sections


def reconciliation(results: dict) -> list[str]:
    data = results["tables"].get("AF_Forecast")
    if not data:
        return ["本轮没有可审计的分析师预测文件。"]
    rows = []
    for pair in data["relationships"]:
        shared = pair["shared_distinct"]
        left = data["files"][pair["left"]]["original"]
        right = data["files"][pair["right"]]["original"]
        rows.append((left, right, f"{shared:,}", f"{pair['left_distinct'] - shared:,}", f"{pair['right_distinct'] - shared:,}"))
    supplements = [index for index, file in enumerate(data["files"]) if file["rows"] == 137814]
    statements = ["以全字段文本逐条做 SHA-256 指纹比对；不合并不同目标财年，也不把证券代码或长 ID 转成数值。"]
    if len(supplements) == 1:
        index = supplements[0]
        file = data["files"][index]
        statements.append(f'找到 137,814 行候选补充分卷 `{file["original"]}`，SHA-256 为 `{file["sha256"]}`。逐对交集见下表。缺少此前被怀疑遗漏的原文件指纹或订单查询总数，无法确认与历史文件完全相同，或声明原订单全量补齐。')
        related = [pair for pair in data["relationships"] if index in (pair["left"], pair["right"])]
        overlaps = [pair["shared_distinct"] for pair in related]
        distinct = next((pair["left_distinct"] if pair["left"] == index else pair["right_distinct"] for pair in related), None)
        if distinct == file["rows"] and sum(value > 0 for value in overlaps) <= 1:
            statements.append(f'该分卷与其他两份活跃文件的全部交集为 {sum(overlaps):,} 条。它对本地历史批次补入 {file["rows"] - sum(overlaps):,} 条记录（该分卷本身无全字段重复）。')
    else:
        statements.append("当前找不到唯一可由行数识别的 137,814 行候选分卷；仍需旧文件或订单证据。")
    statements.append(table(["分卷 A", "分卷 B", "共同不同记录数", "A 独有", "B 独有"], rows))
    statements.append(f'去掉隔离区字节副本后读取 {data["rows"]:,} 行，全字段去重后 {data["distinct_rows"]:,} 行。同一候选键出现不同全字段内容 {data["conflicting_keys"]:,} 组，未擅自选取版本。')
    return statements


def requirements(results: dict) -> list[tuple[str, str, str]]:
    observed = results["tables"]
    options = [
        ("A01 分析师 EPS 明细", "AF_Forecast", "已获得，但存在质量风险", "确认报告可用日、目标截止、联合署名、机构与版本。现有导出仅见 Feps，无额外盈利预测指标。"),
        ("B01 日个股回报率", "TRD_Dalyr", "已获得，但存在质量风险", "先核对订单、键冲突、币种、可比价与收益率口径。"),
        ("B02 上市公司基本情况", "AF_Co", "已获得，初步验收通过", "作为代码和首次上市日期辅助；更新日与完整历史股票池另审。"),
        ("B03 国内指数日行情", "IDX_Idxtrd", "已获得，但存在质量风险", "核对六个候选指数、日期和价格/全收益口径。"),
        ("C01 上市状态变动", "SPT_LTDSTACHG", "已获得，但存在质量风险", "核对原状态/新状态编码、公告与执行时点，补期初状态及事件历史。"),
        ("C02 证券简称变动", "SPT_Trdchg", "已获得，初步验收通过", "有变动前后简称、公布日与执行日。核对覆盖和事件顺序。"),
        ("D 历史行业分类", "STK_INDUSTRYCLASS", "已获得，但存在质量风险", "核验体系层级、最早生效日和同日冲突。先比较各体系覆盖，标准待确认。"),
    ]
    return [(label, state if code in observed else "尚未获得，必须补充", note) for label, code, state, note in options] + [
        ("C03 历史 ST、*ST", "可以部分替代，但存在限制", "SPT_Trdchg 的 B=ST、D=*ST 等事件与日行情 Trdsta 可交叉核验。仍需核对期初、缺档及停牌期间状态。"),
        ("C04 日常停复牌", "尚未获得，必须补充", "需要证券代码、起止日期或时间、类型及可用时间。SPT_Trdchg 的 S 是暂停上市事件。缺行不能判定停牌。"),
        ("C05 涨跌停及交易限制", "尚未获得，必须补充", "需要涨跌停价或逐时期、板块和证券状态适用规则及例外。固定百分比收益不能识别成交可执行性。"),
        ("E01 利润表", "尚未获得，必须补充", "证券代码、会计期末、报表类型、营业收入、营业利润、净利润、归母净利润、基本及稀释 EPS、版本键。"),
        ("E02 资产负债表", "尚未获得，必须补充", "证券代码、会计期末、报表类型、总资产、总负债、总权益、归母权益、版本键。"),
        ("E03 财务公告实际日期", "尚未获得，必须补充", "证券、会计期、报表类型、原始披露日期、更正公告日期、版本与关联键。财务输入须以公告时点为基准。"),
        ("E04 其他财务及扩展数据", "尚未获得，可以暂缓", "现金流、无风险利率、评级、目标价、净利润预测及官方一致预期可按 RQ 设计扩展。公司行为及股本调整在 EPS 与实际价格统一口径前需要核对。"),
    ]


def annual_blocks(results: dict) -> list[str]:
    sections = []
    for code, data in results["tables"].items():
        sections += [f"### `{code}` 年度覆盖",
                     table(["年", "全字段不同记录", "代码数"], ((item["period"], f'{item["records"]:,}', item["codes"]) for item in data["annual"]))]
    return sections


def write_validation_documents(project: Path, results: dict, assets: list[dict], config: dict, schema: dict) -> None:
    docs = project / "docs"
    fields = dictionary(assets, results, schema, config)
    downloads = completeness(results)
    revisions = reconciliation(results)
    needs = table(["需求", "实际验收状态", "后续核对或必需字段"], requirements(results))
    matrix = table(["中文因子", "英文", "经济含义", "表与必要字段", "数据支持和缺口", "主要口径风险", "建议角色与截面可比性"], factor_rows())
    save(docs / "data_dictionary.md", ["# CSMAR 字段字典", *fields])
    save(docs / "data_requirements.md", ["# Stage 02-D 数据需求验收", needs])
    save(docs / "download_completeness_check.md", ["# 下载完整性核对", *downloads, *annual_blocks(results)])
    save(docs / "analyst_data_reconciliation.md", ["# 分析师新旧分卷核对", *revisions])
    save(docs / "data_audit_plan.md", ["# 实际执行的数据审计口径",
        "重新盘点已登记桌面来源、项目 incoming、raw 与 quarantine。归档前后校验 SHA-256，隔离区仅核对指纹。可用 CSV 通过分块与本地临时 SQLite 精确汇总，长 ID 与证券代码保留文本。",
        "全字段重复按表头与解析文本识别。候选键冲突为同键有多种全字段内容。空白字段按活跃 CSV 原始行数计算。行情日期和行业匹配等分析显式使用可解析日期，并保留冲突记录供审计。",
        "行业审计使用每年每只 A 股最后一条无冲突行情向后取有效分类，并报告同日冲突；这仍需历史版本和发布时点核验。日历仅比较本地上证指数和个股实际观测。导出总数必须另查原订单。"])

    path = project / "data/organization/moves.jsonl"
    moves = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.is_file() else []
    verified = [move for move in moves if move["status"] == "verified"]
    move_counts = Counter(move["action"] for move in verified)
    save(docs / "data_organization_log.md", ["# 数据文件归档核验记录",
        f'归档 {move_counts["organize"]} 份，隔离 {move_counts["quarantine_exact_copy"]} 份。版权声明等未纳入移动计划的文件保留在来源目录。',
        table(["原路径", "归档位置", "类别", "SHA-256", "核验时间 UTC"], ((f'{item["source_root"]}/{item["source"]}',
            item["target"], item["action"], item["sha256"], item["time_utc"]) for item in verified))])

    tables = results["tables"]
    overview = table(["名称", "代码", "归档文件", "文件数", "读取行", "全字段不同记录", "代码数", "日期范围", "同键冲突", "状态"], (
        (config["rules"][code]["name"], code, "、".join(file["file"] for file in item["files"]), len(item["files"]),
         f'{item["rows"]:,}', f'{item["distinct_rows"]:,}', item["code_count"], f'{item["first"]} 至 {item["last"]}',
         f'{item["conflicting_keys"]:,}', "可读，订单总数待核对") for code, item in tables.items()))
    matches = table(["方向", "分母", "命中", "未命中", "比例"], ((key, value["base"], value["matched"],
        value["unmatched"], rate(value["rate"])) for key, value in results["cross_table"]["code_matches"].items()))
    annual_matches = table(["平台发布年", "有预测证券", "同年有行情", "未命中", "比例"], ((year, value["base"], value["matched"],
        value["unmatched"], rate(value["rate"])) for year, value in results["cross_table"]["forecast_publication_year_matches"].items()))
    industry = table(["年份", "体系编码", "A 股样本", "期末历史匹配", "同日冲突", "覆盖率"], ((item["year"], item["system"], item["stocks"],
        item["matched"], item["conflicted"], rate(item["coverage"])) for item in results["cross_table"]["annual_industry"]))
    risk = table(["优先级", "问题", "通过条件"], [
        ("P0", "分析师订单总数、键冲突、报告可用日", "按订单核对分卷。解释冲突并制定同证券/机构/目标财年的版本规则。确认日期粒度只能使用保守时点。"),
        ("P0", "EPS 口径与股票/财年对齐", "确认股本事件、预测财年与定价日。多分析师联合署名按可验证的键处理。"),
        ("P1", "历史可投资样本及重复行情", "确认行情全量和候选主键；核对期初上市/退市、历史 ST、日常停复牌、价格限制与交易成本。"),
        ("P1", "财务控制因子及实际 EPS", "补利润表、资产负债表和公告版本。准备报告期、公告日、版本匹配及口径说明。"),
        ("P1", "指数基准与行业中性化", "验证价格/全收益口径，确认行业体系与历史可用性，选择可复现的基准。"),
        ("P2", "扩展信号与更细公司行动", "评级、目标价和官方一致预期按研究优先级补。基于实际需求扩展。"),
    ])
    stages = table(["下一阶段任务", "结论", "依据"], [
        ("一致预期构建", "可设计及试做诊断，正式构建待 P0", "已具报告日、平台发布日期、EPS、目标截止、券商与研报标识"),
        ("分析师单因子", "待确认", "优先一致预期、修正、分歧和券商/研报覆盖。正式输入待订单和可用时点核验"),
        ("传统基准因子", "核心行情口径有输入，财务项暂缓", "市值、动量、反转、波动率、流动性可设计。BP、EP、ROE 等待财务公告版本"),
        ("因子预处理", "可定规则，正式执行待信号", "缺失、去极值、中性化都应对齐每个可投资截面"),
        ("行业与市值中性化", "可做回溯覆盖诊断", "历史行业表和总市值可用；行业体系、可用日期与样本口径待确认"),
        ("增量预测检验", "暂缓完整规格", "缺估值和财务控制变量、最终样本与时点规约"),
        ("多因子合成", "暂缓", "先确认数据输入和单因子诊断，再固定合成与样本外规则"),
        ("带实际交易约束回测", "暂缓", "缺可核实的停复牌和涨跌停信息及交易成本口径"),
    ])

    forecast, quotes, index = (tables.get(code, {}) for code in ("AF_Forecast", "TRD_Dalyr", "IDX_Idxtrd"))
    core = [tables.get(code, {}) for code in ("AF_Forecast", "TRD_Dalyr", "IDX_Idxtrd", "STK_INDUSTRYCLASS")]
    if all(item.get("first") and item.get("last") for item in core):
        common = f'{max(item["first"] for item in core)} 至 {min(item["last"] for item in core)}'
    else:
        common = "无可核实交集"
    analyst = forecast.get("analyst", {})
    diagnostics = [
        f'分析师审计统计基于全字段去重。平台发布日期早于撰写日 {analyst.get("checks", {}).get("publication_before_report", 0):,} 条，'
        f'存在多个目标财年的研报 {analyst.get("multiple_target_year_reports", 0):,} 份，距发布日期超过审计阈值 {results["diagnostics"]["forecast_far_days"]:,} 日的目标期记录 {analyst.get("lead", {}).get("beyond_diagnostic_horizon", 0):,} 条。负 EPS 是可出现的经济观测。',
        f'可按当前分隔符解析的署名 {analyst.get("checks", {}).get("parseable_signature", 0):,} 条，其中多分析师署名 '
        f'{analyst.get("checks", {}).get("multi_analyst_signature", 0):,} 条。缺失和无法解析的署名单列，未将其按一人计。另见 Notebook 中年度研报、月度证券、券商/分析师分布、滞后与 EPS 分箱。',
        f'预测目标截止日早于发布日期的记录 {analyst.get("lead", {}).get("target_before_publication", 0):,} 条。这可能是基于已经结束但尚未披露的财年作预测，需要与实际公告日期区分。',
        f'日行情无冲突键的可比收盘价相邻交易日对照共 {quotes.get("quality", {}).get("comparable_return_checked", 0):,} 次，其中与 Dretwd 的绝对偏差超过候选审计容差 {results["diagnostics"]["adjusted_return_tolerance"]} 的有 {quotes.get("quality", {}).get("comparable_return_disagreement", 0):,} 次。此项用于核查收益口径，价格跳变需公司行为证据。'
        f'首次上市前行情 {quotes.get("quality", {}).get("before_first_listing_keys", 0):,} 键，涉及 {quotes.get("prelisting_codes", 0):,} 只。'
        f'从简称/状态表的 AX、SX、TX 识别出 {tables.get("SPT_Trdchg", {}).get("terminal_codes", 0):,} 只有终止上市事件的证券，其中 {quotes.get("terminated_codes_with_quotes", 0):,} 只在行情文件中出现。'
        f'在其最后一条终止执行日之后仍有行情的证券 {quotes.get("after_termination_codes", 0):,} 只，需核对复牌、代码重用、事件与日期口径。',
        table(["行情诊断", "数量"], ((name, f'{quotes.get("quality", {}).get(key, 0):,}') for name, key in (
            ("开高低收非正值（原始行）", "nonpositive_ohlc"), ("开高低收关系异常（原始行）", "ohlc_order"),
            ("成交量、金额或市值负值（原始行）", "negative_turnover_or_cap"),
            ("相邻确认参考交易日原始收盘价变动绝对值超过 30%", "absolute_close_jumps_over_30pct")))),
        f'对照本地上证指数 {quotes.get("calendar", {}).get("reference_days", 0):,} 个参考交易日，整天没有个股行情的天数为 {len(quotes.get("calendar", {}).get("reference_days_without_quotes", [])):,}。行情实际包含 B 股市场代码 2、8。正式研究需先确定 A 股样本范围，不能将代码匹配率当成 A 股覆盖率。',
        table(["候选指数代码", "实际简称", "行数", "覆盖"], ((code, "、".join(index.get("indexes", {}).get(code, {}).get("names", [])) or "未发现",
            index.get("indexes", {}).get(code, {}).get("records", 0), f'{index.get("indexes", {}).get(code, {}).get("start", "")} 至 {index.get("indexes", {}).get(code, {}).get("end", "")}')
            for code in results["diagnostics"]["candidate_index_codes"])),
        "本地指数说明没有给出足以确认全收益口径的完整定义。行业快照依据生效日，不能证明同日已对市场公布。历史上市状态事件期初和编码未独立验明，因此不给出完整可重建起点。事件执行日可晚于采集日，历史快照需验证生效日和信息可用日。",
    ]
    forecast_matches = results["cross_table"]["forecast_publication_year_matches"]
    early_period = "、".join(f'{year} {rate(value["rate"])}' for year, value in forecast_matches.items() if year in {"2017", "2018", "2019"})
    later_period = [value["rate"] for year, value in forecast_matches.items() if "2020" <= year <= "2025" and value["rate"] is not None]
    periods = [f"仅对已持有的预测发布日期、行情、指数及行业生效日计算端点交集为 **{common}**。这是可审计覆盖上界，包含空档、控制变量缺口和历史可用性风险。财务报表、财务公告及独立交易限制数据未发现，因此全部正式核心输入尚无可确认的共同研究区间。",
        "2016 年行情预热、2017 年分析师预热、2018—2022 样本内、2023—2024 验证、2025 测试、2026 扩展仍作为候选。若发现日历或订单缺口，先核对相应年份。资料目前支持进行逐年覆盖和样本设计审计，可靠与最长正式研究区间均待确认。",
        f'以按平台发布年在同年行情文件中能否找到证券衡量，早期匹配率为 {early_period or "未统计"}。2020—2025 年最低值为 {rate(min(later_period) if later_period else None)}。后段可以作为覆盖相对稳定的敏感性对照，尚不能据此裁掉候选样本早段。',
        "12 个月动量至少需要 12 个有效历史月，若排除最近一个月则还需额外一个月缓冲。一致预期须在首次形成信号前保留完整的预测有效窗和可用日期，修正加速度须再留一段可比窗口。未来 1、3、6 个月标签分别要求相应月份行情，且不得跨越样本切分后被训练用于参数选择；2026 年延伸样本须按实际最后完整月裁切。",
        "需要补下载的财务报表、公告、停复牌和涨跌停，若沿用候选样本，至少覆盖 2018—2025，并按用途向前覆盖 2016—2017 的历史/期初状态和向后覆盖 2026 年观察。实际财务数据需全年报表、原披露、更正、版本与公告键。现有指数、行情及预测优先核对原订单及说明，再针对证实的缺口补档。ST 先验证可用事件历史与行情状态。评级、目标价及额外财务可暂缓。"]
    counts = Counter(asset["file_format"] for asset in assets)
    save(docs / "final_data_validation_report.md", ["# Stage 02-D｜CSMAR 数据最终验收",
        f'本地盘点 {results["asset_count"]} 份文件，共 {results["asset_bytes"]:,} 字节。CSV {counts["csv"]} 份、TXT {counts["txt"]} 份、PDF {counts["pdf"]} 份。经哈希核验已归档 {move_counts["organize"]} 份、隔离 {move_counts["quarantine_exact_copy"]} 份。隔离数据不参与正式质量统计。',
        "## 1. 数据验收汇总", overview, needs, "## 2. 完整字段字典", *fields,
        "## 3. 下载完整性与分析师分卷", *downloads, *revisions, "## 4. 数据质量与跨表匹配",
        "证券匹配按字符串精确匹配，其分母是左表可解析的不同代码。事件表按未匹配比率解读时必须考虑只有发生事件才有记录。", matches, annual_matches, industry,
        *diagnostics, "财务匹配、公告日期关联和实际 EPS 对齐没有输入文件，因此缺少可报告分母。", *annual_blocks(results),
        "## 5. 风险优先级", risk, "## 6. 因子输入可行性", matrix, "## 7. 研究期限候选", *periods,
        "## 8. 阶段准入结论", stages, "## 9. 学习与面试要点", TEACHING])
    status_path = docs / "data_status_report.md"
    marker = "## Stage 02-D 正式质量审计"
    if status_path.is_file():
        status_text = status_path.read_text(encoding="utf-8").split(marker, 1)[0].rstrip()
        save(status_path, [status_text, marker, overview, matches,
                          "订单总量完整性、分析师可用时点及正式样本区间仍待确认。请以本节的精确记录与 [最终验收报告](final_data_validation_report.md) 为准。"])


def rate(value: float | None) -> str:
    return f"{value:.2%}" if value is not None else "无分母"
