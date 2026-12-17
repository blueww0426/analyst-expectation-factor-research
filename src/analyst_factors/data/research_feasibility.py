"""Document data prerequisites and stage gates, without computing research signals."""


def factor_rows() -> list[tuple[str, ...]]:
    """Map candidates to observed inputs, portfolio role and comparability checks."""
    exp = "AF_Forecast：Stkcd、ReportID、DeclareDate、Fenddt、Feps"
    broker = exp + "、Brokern"
    quote = "TRD_Dalyr：Stkcd、Trddt"
    finance = "需实际利润表、资产负债表或公告版本链"
    common = "同目标财年；跨股需固定目标/窗口，核对每股股本口径"
    revised = "同证券、机构及目标财年；控制版本、更换券商与财年切换"
    return [
        ("一致预期 EPS", "Consensus EPS", "聚合市场预期盈利水平", broker, "有字段，待确认可用日和窗口", common, "核心候选；原始 EPS 跨股可比性低"),
        ("预期盈利增长率", "Expected Earnings Growth", "市场预测的盈利增速", broker + "；不同目标财年或实际 EPS", "双预测期可探索；实际基期缺失", "同股本口径；零及负基期约束、财年切换及已公布基期", "扩展；待定义后可比较"),
        ("预期盈利收益率", "Forward Earnings Yield", "每元股价对应预测盈利", broker + "；" + quote + "、Clsprc", "字段在，需核对同日股本及价格口径", common + "；股价也须在信号时点可得", "扩展；口径一致后适合截面"),
        ("预测市盈率", "Forward P/E", "市场为每元预测利润支付的价格", broker + "；" + quote + "、Clsprc", "字段在，需处理近零及非正 EPS", common + "；核对分母与股本事件", "扩展；有效分母内比较"),
        ("盈利预测修正幅度", "Earnings Forecast Revision Magnitude", "已覆盖机构改变盈利预期的幅度", broker, "字段在，需唯一记录及修正配对", revised + "；对原始 EPS 或尺度作同口径处理", "核心候选；标准化后比较"),
        ("盈利预测上调比例", "Upward Revision Ratio", "上调机构倾向", broker, "字段在，待确定可比机构分母", revised, "核心候选；最小覆盖后可比"),
        ("盈利预测下调比例", "Downward Revision Ratio", "下调机构倾向", broker, "字段在，待确定可比机构分母", revised, "核心候选；最小覆盖后可比"),
        ("盈利预测净上调比例", "Net Upward Revision Ratio", "同口径分母下上调与下调净差", broker, "字段在，需确认配对、窗口和分母", revised, "核心候选；最小覆盖后可比"),
        ("盈利预测修正加速度", "Revision Acceleration", "前后窗口修正速度变化", broker, "字段在，需要连续双窗口与稳定覆盖", revised + "；较易受稀疏性扰动", "扩展；先验证连续窗口"),
        ("盈利预测分歧度", "Earnings Forecast Dispersion", "同一目标的预测分散程度", broker, "字段在，需最小独立机构数", common + "；用尺度归一化或适当定义", "核心候选；可比口径后适合截面"),
        ("盈利预测分歧度变化", "Change in Forecast Dispersion", "市场意见分散程度随时间变化", broker, "字段在，需连续窗口和覆盖变化诊断", common + "；区分样本构成变化", "扩展；稀疏覆盖时暂缓"),
        ("券商机构覆盖度", "Broker Coverage", "有研究跟踪的独立券商数", broker, "字段在，需券商别名与机构变更映射", "固定窗口及目标口径；不需要实际财务公告", "核心候选；控制规模关注效应"),
        ("分析师覆盖度", "Analyst Coverage", "提供预测的独立分析师数", exp + "、AnanmID", "需核验联合署名分隔和标识稳定性", "按字符串处理；不可将联合署名单元直接计为一个人", "扩展；验证后可截面比较"),
        ("覆盖度变化", "Change in Coverage", "跟踪主体的增减", broker + " 或 AnanmID", "字段在；要求连续稳定窗口", "区分下载截断、别名变更和实际覆盖变化", "扩展；先审覆盖批次"),
        ("研报关注度", "Research Report Attention", "可用期内独立研报数量", exp, "字段在；按研报去重，注意同报告多个财年", "区分报告日与平台可用日", "核心候选；控制规模或覆盖基数"),
        ("历史预测准确度", "Historical Forecast Accuracy", "历史预测误差的绝对大小", exp + "；实际基本/稀释 EPS与公告版本", "缺实际 EPS、会计期间和公告版本", "目标财年、每股口径及可知日期同时对齐", "暂缓；误差需尺度化"),
        ("历史预测乐观偏差", "Historical Optimism Bias", "预测误差的平均方向", exp + "；实际 EPS 与公告版本", "缺实际 EPS 和历史时点版本", "同股本口径；只能使用当时已揭晓的误差", "暂缓；尺度化后可比"),
        ("按准确度给机构加权", "Accuracy-Weighted Forecast", "提高已验证历史准确机构权重", broker + "；实际 EPS 与公告版本", "缺实际 EPS 和历史时点版本", "只用当时已知误差；禁止全样本反推权重", "暂缓；还需历史表现支持"),
        ("市值", "Size", "公司股权市场规模", quote + "、Dsmvtll、Markettype", "字段在，需过滤市场并统一市值单位", "同日、币种、总市值口径；不涉及 EPS", "核心控制；适合截面"),
        ("动量", "Momentum", "中期累计表现延续", quote + "、Dretwd、Adjprcwd", "字段在，需连续预热及窗口规格", "同收益口径；诊断停牌、公司行动和跳过最近月规则", "核心控制；窗口一致后可比"),
        ("反转", "Short-Term Reversal", "短期收益回补或反向持续", quote + "、Dretwd", "字段在，需确认窗口与可交易性", "禁止将缺失行情隐式记为零", "扩展控制；可比窗口"),
        ("波动率", "Volatility", "已实现收益波动", quote + "、Dretwd", "字段在，需确定最低有效天数", "交易日期共同定义，缺失显式处理", "扩展控制；同窗可比"),
        ("流动性", "Liquidity", "成交及价格冲击代理", quote + "、Dnvaltrd、Dnshrtrd、Dretwd、Dsmvosd", "字段在，可做成交金额或冲击代理，缺盘口", "统一币种和单位；处理零成交、停牌", "扩展控制；代理口径一致后比较"),
        ("账面市值比", "Book-to-Market (BP)", "账面净资产相对市值", quote + "、Dsmvtll；归母权益", finance, "实际公告、合并报表、单位和版本", "暂缓；PIT 后可截面"),
        ("盈利市值比", "Earnings-to-Price (EP)", "已实现盈利相对市值", quote + "、Dsmvtll；归母净利润/实际 EPS", finance, "公告版本和过去十二个月口径；与预测收益率区分", "暂缓；PIT 后可截面"),
        ("净资产收益率", "Return on Equity (ROE)", "权益资本盈利能力", "归母利润、归母权益与公告日期", finance, "一致报表类型、会计期和公告版本", "暂缓；PIT 后可截面"),
        ("盈利增长", "Realized Earnings Growth", "已实现盈利跨期增速", "归母净利润、可比报告期和公告日期", finance, "公告时点、累计与单季、负基期和修订", "暂缓；口径统一后可比"),
        ("财务杠杆", "Financial Leverage", "债务相对资产或权益的规模", "总资产、总负债或归母权益及公告日期", finance, "口径、版本和公告有效性", "暂缓；PIT 后可截面"),
    ]


TEACHING = """1. **数据可用性（Data Availability）。** 文件能打开只能证明本地格式可读。分析师信号要知道何时可见，成交模拟还需要真实交易约束。`DeclareDate` 只有日期，仍需为无盘中时间的报告定义保守可用时间。
2. **下载完整性（Export Completeness）。** 一百万行的分卷可以每天都有记录，同时漏掉一批证券。订单查询总数、分卷列表与键级交集必须一起核对。
3. **观测粒度（Grain）。** 行情是一只证券一个交易日，分析师表在一份研报内可以有多个目标财年。把它们直接按证券连接，会把同一天行情重复乘以多份报告。
4. **联合主键（Composite Key）。** 若同一证券、报告与目标截止日有两种 EPS，直接保留第一行会把文件顺序当成研究规则。先区分字节副本、全字段重复与同键冲突。
5. **历史时点（Point-in-Time, PIT）。** 预测期间截止日描述预测的对象。即使实际 EPS 的报告期相同，预测误差也只能在财报真实公告且该版本当时可获得后进入历史统计。
6. **匹配率（Match Rate）。** 以左表不同证券代码数为分母。若 100 只预测股票里有 90 只可接上行情，匹配率是 90%。还要检查被丢掉的 10 只是否集中于退市、规模或行业，否则预测检验会改变样本。
7. **历史股票池与行业。** 对每个交易时点向后查找截至当日的行业生效记录。用今天的行业或仍在上市名单回填过去，会引入分类前视或幸存者偏差。
8. **预热与观察窗（Warm-up and Forward Observation）。** 12 个月动量要求过去至少 12 个月有效收益。做 6 个月未来收益时，2025 年 12 月的锚点需要到 2026 年 6 月的完整观察数据。样本切割需防止标签跨段泄漏。
9. **因子可实施性（Implementability）。** 预测 EPS 分歧需要同一目标财年、同一时点可用的独立机构预测、足够覆盖以及明确尺度。拥有 EPS 一列只是其中一个条件。
10. **预测有效性（Predictive Validity）。** 有数据可以定义信号后，仍需预先约定样本外和稳健性检验，控制多重比较及交易摩擦。可计算本身没有证明任何预测能力。"""
