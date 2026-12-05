import io
import math
import re
from datetime import datetime
from pathlib import Path
from uuid import uuid4
from xml.sax.saxutils import escape

import numpy as np
import pandas as pd
from reportlab.graphics.shapes import Circle, Drawing, Line, PolyLine, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    CondPageBreak,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from debt_analysis import build_debt_strategy_comparison_df
from charts import CLIENT_BASE_LINE_COLOUR, build_cashflow_breakdown, cashflow_asset_funding_need, client_base_metric
from module_config import active_module_names
from results_story import cashflow_year_change, first_unfunded_year, latest_shared_wealth, percentile_explanation_points
from strategy_analysis import build_assumption_change_df, build_strategy_comparison_df


PDF_CHART_KEYS = (
    "wealth_projection",
    "income_spending",
    "percentile_paths",
    "failure_probability",
    "final_wealth_distribution",
    "tax_breakdown",
    "total_tax",
)


CHART_LABELS = {
    "wealth_projection": ("Total wealth projection", "总财富预测"),
    "income_spending": ("Income, spending and net cash flow", "收入、支出与净现金流"),
    "percentile_paths": ("Monte Carlo percentile paths", "蒙特卡洛百分位路径"),
    "failure_probability": ("Probability of running out of money", "资金耗尽概率"),
    "final_wealth_distribution": ("Distribution of final wealth", "最终财富分布"),
    "tax_breakdown": ("Tax breakdown", "税务构成"),
    "total_tax": ("Total tax paid", "年度总税款"),
}


CHART_EXPLANATIONS = {
    "wealth_projection": (
        "Shows the deterministic path of total household wealth. Retirement and pension-start years are important points for reviewing the change from accumulation to drawdown.",
        "展示家庭总财富的确定性变化路径。退休及养老金开始年份是检视资产由累积转为提取的重要节点。",
    ),
    "income_spending": (
        "Compares projected household income sources with spending. Periods where spending is not met from income require asset drawdowns.",
        "比较预计家庭收入来源与支出。收入不足以覆盖支出的时期，需要通过提取资产补足现金流。",
    ),
    "percentile_paths": (
        "P10, P50 and P90 show downside, median and upside Monte Carlo wealth paths. They are scenarios, not guaranteed outcomes.",
        "P10、P50 和 P90 分别展示蒙特卡洛模拟中的下行情景、中位情景及上行情景，并非保证结果。",
    ),
    "failure_probability": (
        "Shows the cumulative proportion of simulations with an unmet spending shortfall by each year. A rising line indicates increasing sustainability risk.",
        "展示截至各年度出现支出缺口的累计模拟比例。曲线上升代表退休资金可持续性风险增加。",
    ),
    "final_wealth_distribution": (
        "Shows the range of simulated wealth remaining at the end of the projection. A wide range indicates greater outcome uncertainty.",
        "展示预测期末剩余财富的模拟分布。分布范围越宽，代表最终结果的不确定性越高。",
    ),
    "tax_breakdown": (
        "Groups projected tax into personal tax, Medicare levy, super tax and CGT/trust minimum-tax items. Draft policy estimates should be reviewed separately.",
        "将预计税款分为个人所得税、Medicare Levy、养老金税及 CGT/信托最低税。政策草案估算应另行审阅。",
    ),
    "total_tax": (
        "Shows total projected tax paid each year across the household and investment structures included in the model.",
        "展示模型所涵盖家庭成员及投资结构每年的预计总税款。",
    ),
}


JBW_NAVY = colors.HexColor("#00205B")
JBW_DEEP_NAVY = colors.HexColor("#00163F")
JBW_BLUE = colors.HexColor("#34657F")
JBW_TEAL = colors.HexColor("#5B91A4")
JBW_SKY = colors.HexColor("#DDEEF4")
JBW_MIST = colors.HexColor("#F4F8FA")
JBW_INK = colors.HexColor("#182A3A")
JBW_MUTED = colors.HexColor("#53697A")
JBW_GRID = colors.HexColor("#C7D6DE")

_PALETTE = [
    JBW_NAVY,
    JBW_TEAL,
    colors.HexColor("#7AAFC0"),
    colors.HexColor("#334B5C"),
    colors.HexColor("#8AA0AE"),
    colors.HexColor("#4D7890"),
]


def _is_chinese(inputs):
    language_value = str(inputs.get("ui_language", ""))
    return "中文" in language_value or "CN" in language_value.upper()


def _language_is_chinese(language_value):
    language_value = str(language_value or "")
    return "中文" in language_value or "CN" in language_value.upper() or language_value.lower().startswith("zh")


def _text(is_chinese, en, zh):
    return zh if is_chinese else en


def _scenario_label(value, is_chinese):
    if not is_chinese:
        return str(value)
    return {
        "Base Case": "基础情景",
        "Conservative": "保守情景",
        "Optimistic": "乐观情景",
        "Custom": "自定义情景",
    }.get(str(value), str(value))


def _report_detail_label(value, is_chinese):
    if not is_chinese:
        return str(value)
    return {
        "Client Summary": "客户摘要",
        "Advice Support Report": "建议支持报告",
        "Technical Appendix": "技术附录",
    }.get(str(value), str(value))


def _household_display_name(inputs, is_chinese):
    names = [str(inputs.get("person1_name", "")).strip()]
    if str(inputs.get("household_mode", "Two People")) == "Two People":
        names.append(str(inputs.get("person2_name", "")).strip())
    names = [name for name in names if name]
    if not names:
        return _text(is_chinese, "Private client", "私人客户")
    return " & ".join(names) if not is_chinese else "、".join(names)


def _localise_warning(value, is_chinese):
    value = str(value)
    if not is_chinese or any("\u4e00" <= character <= "\u9fff" for character in value):
        return value
    translations = {
        "Residential rental losses are quarantined from 2027-28 under the modelled legislated rule and carried forward against future residential income.": "根据模型采用的已立法规则，住宅出租亏损自 2027-28 财年起被隔离，并结转以抵减未来住宅收入。",
        "Residential property modelling is an aggregate projection. Property equity is included in net wealth but is not sold or refinanced to fund spending unless the property source is selected; scheduled loan amortisation, depreciation schedules, sale costs outside a disposal strategy, and property CGT are not modelled.": "住宅物业采用汇总预测。物业净值计入净财富；除非选择物业作为资金来源，否则不会通过出售或再融资支付支出。定期摊还、折旧明细、出售策略以外的出售成本及物业 CGT 均未建模。",
        "Debt strategies are annual cashflow estimates. Deductibility depends on the use of borrowed funds, not the security; confirm loan purpose, offset/redraw structure, refinancing terms and lender requirements before relying on the comparison.": "债务策略属于年度现金流估算。利息能否抵扣取决于借款资金用途而非担保物；依赖比较结果前，应确认贷款用途、Offset／Redraw 结构、再融资条款及贷款机构要求。",
        "Residential property sale proceeds are an annual strategic estimate. Partial disposals proportionally reduce value and debt after estimated selling costs; legal feasibility, refinancing requirements, transaction-specific costs, and property CGT are not modelled.": "住宅物业出售所得属于年度策略估算。部分出售会在计入预计出售成本后按比例减少物业价值及贷款；法律可行性、再融资要求、交易特定成本及物业 CGT 均未建模。",
        "The selected drawdown order is a strategic funding assumption. Confirm preservation age, retirement status and all conditions of release before relying on a super withdrawal result.": "所选资产提取顺序属于策略资金假设。依赖 Super 提取结果前，应确认保存年龄、退休状态及所有提取条件。",
        "The discretionary trust 30% minimum tax is based on the September 2026 exposure draft and is not enacted law. Final legislation may change the result.": "全权信托 30% 最低税基于 2026 年 9 月的征求意见稿，尚未成为正式法律；最终立法可能改变结果。",
        "The enacted CGT reform is modelled using one homogeneous non-super pool. The 1 July 2027 transition allocation, annual CPI indexation, loss ordering, and partial disposals are planning estimates and must be reconciled to asset-level records for tax return work.": "已立法的 CGT 改革以单一同质的非养老金资产池建模。2027 年 7 月 1 日的过渡分配、年度 CPI 指数化、亏损抵减顺序及部分出售均为规划估算，报税时必须与单项资产记录核对。",
        "The selected new/affordable housing CGT method is a scenario choice. Confirm statutory eligibility and compare the 50% discount with indexation using actual records at disposal.": "所选新建／可负担住房 CGT 方法属于情景选择。出售时应确认法定资格，并依据实际记录比较 50% 折扣法与指数化方法。",
        "Person 1 is scheduled to retire within 5 years. Small assumption changes may have a larger impact.": "人物 1 计划在 5 年内退休，较小的假设变化也可能产生较大影响。",
        "Person 2 is scheduled to retire within 5 years. Small assumption changes may have a larger impact.": "人物 2 计划在 5 年内退休，较小的假设变化也可能产生较大影响。",
        "At least one retirement age is relatively early. This may increase portfolio sustainability risk.": "至少一人的退休年龄相对较早，可能增加投资组合的可持续性风险。",
        "Super Capital Return Std is relatively high. This may produce a wide range of outcomes.": "养老金资本回报波动率相对较高，可能导致结果区间较宽。",
        "Non-Super Capital Return Std is relatively high. This may produce a wide range of outcomes.": "非养老金资本回报波动率相对较高，可能导致结果区间较宽。",
        "Number of Simulations is relatively low. Results may be less stable.": "模拟次数相对较少，结果可能不够稳定。",
        "Non-super withdrawals use a pooled average-cost method; individual tax parcels and exact disposal ordering are not modelled.": "非养老金资产提取采用汇总平均成本法；模型未处理单项税务批次及精确出售顺序。",
        "Salary income is indexed annually using the inflation rate while the person remains in working phase.": "人物处于工作阶段时，工资收入按通胀率逐年调整。",
        "Pension transfer is triggered from pension start age and is applied up to the person's transfer balance cap. Minimum pension drawdown is then applied from pension assets.": "达到养老金开始年龄后触发转入养老金阶段，并以个人 Transfer Balance Cap 为上限；随后从养老金资产中执行最低提取。",
        "Personal deductible contributions reduce taxable income and also flow through concessional contribution tax inside super.": "个人可扣税缴款会降低应税收入，同时在养老金账户内适用优惠缴款税。",
        "Non-super cost base is lower than market value, so future withdrawals may crystallise capital gains.": "非养老金资产成本基础低于市场价值，因此未来提取可能实现资本利得。",
        "CGT discount rate has been changed from the default 50% assumption. Confirm this is intended.": "CGT 折扣率已偏离默认的 50% 假设，请确认该设置符合预期。",
        "Success Rate is below 50%. The plan may have a high risk of failure.": "成功率低于 50%，该方案可能存在较高失败风险。",
        "Success Rate is below 75%. The plan may require further review or stress testing.": "成功率低于 75%，该方案可能需要进一步审阅或压力测试。",
        "P10 Final Wealth is below zero. Downside outcomes may be severe.": "P10 最终财富低于零，下行情景可能较为严重。",
        "Median Final Wealth is below zero. The central case may not be sustainable.": "最终财富中位数低于零，中位情景可能不可持续。",
        "The deterministic projection shows unmet shortfall in at least one year.": "确定性预测显示至少有一个年度出现未满足的资金缺口。",
        "Failure probability rises sharply at some point in the projection. Review sequencing and spending assumptions.": "预测期间某一阶段的失败概率明显上升，请审阅回报顺序风险及支出假设。",
        "The deterministic projection realises capital gains on non-super withdrawals in at least one year.": "确定性预测显示至少有一个年度的非养老金资产提取实现了资本利得。",
        "Non-super cost base falls materially below market value in the projection, which may increase future CGT on withdrawals.": "预测中的非养老金成本基础明显低于市场价值，可能提高未来提取时的 CGT。",
        "Division 293 tax is an estimate based on income components available in this model. Confirm reportable fringe benefits, net investment or rental losses, defined benefit contributions, and the final ATO assessment before relying on it for advice.": "Division 293 税额基于模型可用收入项目估算。用于建议前，应确认应申报附加福利、净投资或出租亏损、固定福利缴款及 ATO 最终评税结果。",
    }
    if value in translations:
        return translations[value]
    if value.startswith("Published indexed super thresholds are currently configured through "):
        year_match = re.search(r"through\s+(\d+)FY", value)
        year = year_match.group(1) if year_match else "最新公布年度"
        return f"目前已公布的指数化养老金门槛仅配置至 {year}FY。后续预测年度继续采用最新已知的缴款上限、一般 Transfer Balance Cap 及 SG 最高收入基础，直至政策设置更新。"
    failure_match = re.match(r"Cumulative failure probability reaches 25% by (\d+)FY\.", value)
    if failure_match:
        return f"累计失败概率在 {failure_match.group(1)}FY 前达到 25%。"
    contribution_match = re.match(r"(Person [12]) in (\d+)FY: (.+)", value)
    if contribution_match:
        person = "人物 1" if contribution_match.group(1) == "Person 1" else "人物 2"
        detail = contribution_match.group(3)
        if "estimated concessional contributions exceed the annual cap" in detail:
            return f"{person} 在 {contribution_match.group(2)}FY 的预计优惠缴款超过年度上限，请审阅结转未使用优惠缴款额度的适用资格。"
        if "personal deductible contribution entered at age 67 or above" in detail:
            return f"{person} 在 {contribution_match.group(2)}FY 于 67 岁或以上录入个人可扣税缴款，请审阅相关资格及工作测试要求。"
        if "personal deductible contribution entered at age 75 or above" in detail:
            return f"{person} 在 {contribution_match.group(2)}FY 于 75 岁或以上录入个人可扣税缴款，请仔细审阅接收及资格规则。"
        if "non-concessional contributions exceed the annual cap" in detail:
            return f"{person} 在 {contribution_match.group(2)}FY 的非优惠缴款超过年度上限，请审阅提前使用未来年度额度的适用资格。"
        if "non-concessional contribution entered at age 75 or above" in detail:
            return f"{person} 在 {contribution_match.group(2)}FY 于 75 岁或以上录入非优惠缴款，请仔细审阅接收及资格规则。"
    return "模型检测到一项需要进一步审阅的事项，请在 APP 中核对相关输入、假设及输出。"


def _safe_number(value, default=0.0):
    try:
        numeric = float(value)
        return numeric if math.isfinite(numeric) else default
    except (TypeError, ValueError):
        return default


def _money(value):
    value = _safe_number(value)
    sign = "-" if value < 0 else ""
    value = abs(value)
    if value >= 1_000_000:
        return f"{sign}${value / 1_000_000:.2f}m"
    if value >= 1_000:
        return f"{sign}${value / 1_000:.0f}k"
    return f"{sign}${value:,.0f}"


def _percentage(value):
    return f"{_safe_number(value):.1%}"


def _row_for_year(det_df, year):
    if det_df.empty or "financial_year_end" not in det_df.columns:
        return None
    exact = det_df.loc[det_df["financial_year_end"] == int(year)]
    if not exact.empty:
        return exact.iloc[0]
    index = (det_df["financial_year_end"].astype(float) - float(year)).abs().idxmin()
    return det_df.loc[index]


def build_key_milestones(det_df, inputs, is_chinese=False, *, nominal_det_df=None):
    if det_df is None or det_df.empty:
        return []

    start_year = int(det_df["financial_year_end"].iloc[0])
    end_year = int(det_df["financial_year_end"].iloc[-1])
    milestones = []

    def add(label_en, label_zh, year, note_en, note_zh):
        if year < start_year or year > end_year:
            return
        row = _row_for_year(det_df, year)
        wealth = _safe_number(row.get("total_wealth", 0)) if row is not None else 0
        milestones.append({
            "event": _text(is_chinese, label_en, label_zh),
            "year": int(year),
            "wealth": wealth,
            "note": _text(is_chinese, note_en, note_zh),
        })

    add("Projection starts", "预测开始", start_year, "Opening projection position", "预测期初状况")

    people = [("person1", inputs.get("person1_name"), "Person 1", "人物 1")]
    if str(inputs.get("household_mode", "Two People")) != "One Person":
        people.append(("person2", inputs.get("person2_name"), "Person 2", "人物 2"))

    for prefix, supplied_name, english_fallback, chinese_fallback in people:
        name = str(supplied_name or _text(is_chinese, english_fallback, chinese_fallback))
        current_age = int(inputs.get(f"{prefix}_current_age", 0))
        retirement_age = int(inputs.get(f"{prefix}_retirement_age", current_age))
        pension_age = int(inputs.get(f"{prefix}_pension_start_age", retirement_age))
        retirement_year = start_year + retirement_age - current_age
        pension_year = start_year + pension_age - current_age
        add(
            f"{name} retires",
            f"{name} 退休",
            retirement_year,
            f"Planned retirement at age {retirement_age}",
            f"计划于 {retirement_age} 岁退休",
        )
        add(
            f"{name} pension starts",
            f"{name} 开始领取养老金",
            pension_year,
            f"Pension phase starts at age {pension_age}",
            f"于 {pension_age} 岁进入养老金阶段",
        )

    if "total_wealth" in det_df.columns:
        minimum_index = det_df["total_wealth"].astype(float).idxmin()
        minimum_row = det_df.loc[minimum_index]
        minimum_year = int(minimum_row["financial_year_end"])
        if minimum_year not in {start_year, end_year}:
            add(
                "Lowest deterministic wealth",
                "确定性财富最低点",
                minimum_year,
                "Lowest projected total wealth during the horizon",
                "预测期内预计总财富的最低点",
            )

    first_shortfall_year = first_unfunded_year(det_df if nominal_det_df is None else nominal_det_df)
    if first_shortfall_year is not None:
        add(
            "First deterministic shortfall",
            "首次确定性资金缺口",
            first_shortfall_year,
            "Modelled spending could not be fully funded",
            "模型显示支出未能得到全额资金支持",
        )

    add("Projection ends", "预测结束", end_year, "End of the selected modelling horizon", "所选预测期间终点")

    seen = set()
    unique = []
    for milestone in sorted(milestones, key=lambda item: (item["year"], item["event"])):
        key = (milestone["event"], milestone["year"])
        if key not in seen:
            seen.add(key)
            unique.append(milestone)
    return unique


def _line_chart(x_values, series, font_name, percent_axis=False, width=169 * mm, height=76 * mm):
    drawing = Drawing(width, height)
    left, right, bottom, top = 16 * mm, 5 * mm, 13 * mm, (7 + 4 * ((len(series) - 1) // 3)) * mm
    plot_width = width - left - right
    plot_height = height - bottom - top
    x_values = list(x_values)
    if not x_values:
        return drawing

    all_values = [_safe_number(value) for _, values, _ in series for value in values if value is not None]
    y_min = min([0.0] + all_values)
    y_max = max([1.0] + all_values)
    if y_max <= y_min:
        y_max = y_min + 1.0
    padding = (y_max - y_min) * 0.08
    y_max += padding
    if y_min < 0:
        y_min -= padding

    drawing.add(Line(left, bottom, left, bottom + plot_height, strokeColor=JBW_BLUE, strokeWidth=0.8))
    drawing.add(Line(left, bottom, left + plot_width, bottom, strokeColor=JBW_BLUE, strokeWidth=0.8))

    for tick in range(5):
        ratio = tick / 4
        y = bottom + plot_height * ratio
        value = y_min + (y_max - y_min) * ratio
        drawing.add(Line(left, y, left + plot_width, y, strokeColor=JBW_GRID, strokeWidth=0.5))
        label = f"{value:.0%}" if percent_axis else _money(value)
        drawing.add(String(left - 2 * mm, y - 2, label, textAnchor="end", fontName=font_name, fontSize=8, fillColor=JBW_MUTED))

    tick_indexes = sorted(set([0, len(x_values) // 4, len(x_values) // 2, 3 * len(x_values) // 4, len(x_values) - 1]))
    for index in tick_indexes:
        x = left + plot_width * (index / max(len(x_values) - 1, 1))
        drawing.add(String(x, bottom - 5 * mm, str(x_values[index]), textAnchor="middle", fontName=font_name, fontSize=8, fillColor=JBW_MUTED))

    for series_index, (label, raw_values, colour) in enumerate(series):
        values = list(raw_values)
        dash = [5, 3] if colour == colors.HexColor(CLIENT_BASE_LINE_COLOUR) else None
        points = []
        for index, value in enumerate([*values, None]):
            if value is None:
                if len(points) >= 4:
                    drawing.add(PolyLine(points, strokeColor=colour, strokeWidth=1.7, fillColor=None, strokeDashArray=dash))
                elif points:
                    drawing.add(Circle(*points, 2, fillColor=colour, strokeColor=None))
                points = []
            else:
                x = left + plot_width * (index / max(len(x_values) - 1, 1))
                y = bottom + plot_height * ((_safe_number(value) - y_min) / (y_max - y_min))
                points.extend([x, y])
        legend_x = left + (series_index % 3) * (plot_width / 3)
        legend_y = height - 3 * mm - (series_index // 3) * 4 * mm
        drawing.add(Line(legend_x, legend_y, legend_x + 5 * mm, legend_y, strokeColor=colour, strokeWidth=2, strokeDashArray=dash))
        drawing.add(String(legend_x + 6 * mm, legend_y - 2, str(label), fontName=font_name, fontSize=8, fillColor=JBW_INK))
    return drawing


def _histogram_chart(values, font_name, width=175 * mm, height=76 * mm, *, baseline=None, baseline_label=""):
    drawing = Drawing(width, height)
    left, right, bottom, top = 16 * mm, 5 * mm, 13 * mm, 7 * mm
    plot_width = width - left - right
    plot_height = height - bottom - top
    values = np.asarray([_safe_number(v) for v in values], dtype=float)
    if values.size == 0:
        return drawing
    extent = None if baseline is None else (min(values.min(), baseline), max(values.max(), baseline))
    counts, edges = np.histogram(values, bins=min(20, max(8, int(math.sqrt(values.size)))), range=extent)
    maximum = max(int(counts.max()), 1)
    bar_width = plot_width / max(len(counts), 1)
    drawing.add(Line(left, bottom, left, bottom + plot_height, strokeColor=JBW_BLUE, strokeWidth=0.8))
    drawing.add(Line(left, bottom, left + plot_width, bottom, strokeColor=JBW_BLUE, strokeWidth=0.8))
    for index, count in enumerate(counts):
        height_value = plot_height * count / maximum
        drawing.add(Rect(left + index * bar_width + 0.5, bottom, max(bar_width - 1, 1), height_value, fillColor=JBW_TEAL, strokeColor=None))
    for ratio in [0, 0.5, 1]:
        value = edges[0] + (edges[-1] - edges[0]) * ratio
        x = left + plot_width * ratio
        drawing.add(String(x, bottom - 5 * mm, _money(value), textAnchor="middle", fontName=font_name, fontSize=8, fillColor=JBW_MUTED))
    median = float(np.median(values))
    if edges[-1] > edges[0]:
        median_x = left + plot_width * (median - edges[0]) / (edges[-1] - edges[0])
        drawing.add(Line(median_x, bottom, median_x, bottom + plot_height, strokeColor=JBW_NAVY, strokeWidth=1.5))
        drawing.add(String(median_x, bottom + plot_height + 2, "P50", textAnchor="middle", fontName=font_name, fontSize=8, fillColor=JBW_NAVY))
    if baseline is not None:
        colour = colors.HexColor(CLIENT_BASE_LINE_COLOUR)
        baseline_x = left + plot_width * (baseline - edges[0]) / (edges[-1] - edges[0])
        drawing.add(Line(baseline_x, bottom, baseline_x, bottom + plot_height, strokeColor=colour, strokeWidth=1.6, strokeDashArray=[5, 3]))
        drawing.add(String(left, height - 2 * mm, baseline_label, fontName=font_name, fontSize=8, fillColor=colour))
    return drawing


def _tax_series(det_df, is_chinese):
    groups = [
        (
            _text(is_chinese, "Personal income tax", "个人所得税"),
            ["person1_income_tax", "person2_income_tax", "person1_income_tax_on_non_super_earnings", "person2_income_tax_on_non_super_earnings"],
        ),
        (
            "Medicare Levy" if not is_chinese else "Medicare Levy",
            ["person1_medicare_levy", "person2_medicare_levy", "person1_medicare_levy_on_non_super_earnings", "person2_medicare_levy_on_non_super_earnings"],
        ),
        (
            _text(is_chinese, "Super tax", "养老金税"),
            ["person1_division_293_tax", "person2_division_293_tax", "person1_super_contributions_tax", "person2_super_contributions_tax", "person1_total_super_earnings_tax", "person2_total_super_earnings_tax"],
        ),
        (
            _text(is_chinese, "CGT / trust minimum tax", "CGT／信托最低税"),
            ["total_cgt_minimum_tax", "total_discretionary_trust_minimum_tax"],
        ),
    ]
    result = []
    for index, (label, columns) in enumerate(groups):
        available = [column for column in columns if column in det_df.columns]
        if available:
            values = det_df[available].fillna(0).sum(axis=1).tolist()
            if any(abs(_safe_number(value)) > 0.01 for value in values):
                result.append((label, values, _PALETTE[index]))
    return result


def _chart_flowable(chart_key, selected_result, comparison_results, selected_scenario, value_mode, font_name, is_chinese):
    det_df = selected_result["det_df"].copy()
    percentile_df = selected_result["percentile_df"].copy()
    failure_df = selected_result["failure_prob_df"].copy()
    summary_df = selected_result["summary_df"].copy()
    inputs = selected_result["inputs"]
    years = det_df["financial_year_end"].astype(int).tolist()
    baseline = selected_result.get("client_base")
    baseline_label = _text(is_chinese, "Client Base Scenario", "客户基础情景")

    def add_baseline(series, chart_kind, chart_years):
        if baseline is not None:
            values_by_year = client_base_metric(baseline, chart_kind)
            values = [values_by_year.get(year) for year in chart_years]
            if any(value is not None for value in values):
                series.append((baseline_label, values, colors.HexColor(CLIENT_BASE_LINE_COLOUR)))
        return series

    if chart_key == "wealth_projection":
        series = []
        what_if = selected_result.get("what_if")
        if what_if:
            series = [
                (_text(is_chinese, "Base plan", "基准方案"), det_df["total_wealth"].tolist(), _PALETTE[0]),
                (_text(is_chinese, "Adjusted plan", "调整方案"), what_if["det_df"]["total_wealth"].tolist(), _PALETTE[1]),
            ]
        else:
            for index, (scenario, result) in enumerate(comparison_results.items()):
                series.append((_scenario_label(scenario, is_chinese), result["det_df"]["total_wealth"].tolist(), _PALETTE[index % len(_PALETTE)]))
        drawing = _line_chart(years, add_baseline(series, "wealth", years), font_name)
    elif chart_key == "income_spending":
        _, totals = _cashflow_report_data(det_df, inputs, is_chinese)
        inflow = totals["employment"] + totals["investment"]
        net = inflow + totals["spending"] + totals["tax"]
        series = [
            (_text(is_chinese, "Inflows incl. withdrawals", "流入（含提款）"), inflow.tolist(), _PALETTE[0]),
            (_text(is_chinese, "Spending and scheduled debt", "支出及计划还款"), totals["spending"].tolist(), _PALETTE[1]),
            (_text(is_chinese, "Household cash taxes", "家庭现金税款"), totals["tax"].tolist(), _PALETTE[3]),
            (_text(is_chinese, "Net before allocation", "配置前净现金流"), net.tolist(), _PALETTE[4]),
        ]
        drawing = _line_chart(years, add_baseline(series, "cashflow", years), font_name)
    elif chart_key == "percentile_paths":
        percentile_years = percentile_df["financial_year_end"].astype(int).tolist()
        series = [("P10", percentile_df["p10"].tolist(), _PALETTE[1]), ("P50", percentile_df["p50"].tolist(), _PALETTE[0]), ("P90", percentile_df["p90"].tolist(), _PALETTE[2])]
        drawing = _line_chart(percentile_years, add_baseline(series, "percentile", percentile_years), font_name)
    elif chart_key == "failure_probability":
        failure_years = failure_df["financial_year_end"].astype(int).tolist()
        series = [(_text(is_chinese, "Failure probability", "资金耗尽概率"), failure_df["failure_probability"].tolist(), _PALETTE[1])]
        drawing = _line_chart(failure_years, add_baseline(series, "failure", failure_years), font_name, percent_axis=True)
    elif chart_key == "final_wealth_distribution":
        comparable = baseline is not None and years[-1] == baseline["det_df"]["financial_year_end"].iloc[-1]
        drawing = _histogram_chart(
            summary_df["final_wealth"].tolist(), font_name,
            baseline=client_base_metric(baseline, "histogram") if comparable else None,
            baseline_label=baseline_label,
        )
    elif chart_key == "tax_breakdown":
        drawing = _line_chart(years, add_baseline(_tax_series(det_df, is_chinese), "tax", years), font_name)
    elif chart_key == "total_tax":
        values = det_df["total_tax_paid"].tolist() if "total_tax_paid" in det_df.columns else [0] * len(det_df)
        series = [(_text(is_chinese, "Total tax", "总税款"), values, _PALETTE[3])]
        drawing = _line_chart(years, add_baseline(series, "tax", years), font_name)
    else:
        raise ValueError(f"Unknown chart key: {chart_key}")

    label = CHART_LABELS[chart_key][1 if is_chinese else 0]
    explanation = _chart_explanation(chart_key, selected_result, is_chinese)
    return label, drawing, explanation


def _cashflow_report_data(det_df, inputs, is_chinese):
    detail = build_cashflow_breakdown(det_df, {**inputs, "ui_language": "中文" if is_chinese else "English"})
    totals = {group: sum(amounts for _, amounts in rows) for group, rows in detail.items()}
    return detail, totals


def _explanation_amount(value, cn, *, signed=False):
    if 0 < abs(value) < 0.005:
        return _text(cn, "less than $0.01", "不到 0.01 澳元") if not signed else _text(
            cn, "rounds to $0.00", "取整后为 $0.00",
        )
    sign = "-" if value < 0 else "+" if signed and value > 0 else ""
    return f"{sign}${abs(value):,.2f}"


def _client_result_readings(result, cn):
    det_df = result["det_df"]
    if det_df.empty:
        return []
    years = det_df["financial_year_end"]
    first_gap = first_unfunded_year(result.get("nominal_det_df", det_df))
    if first_gap is None:
        funding = _text(cn,
            f"No unfunded shortfall is shown from FY{int(years.iloc[0])} to FY{int(years.iloc[-1])} in the deterministic projection.",
            f"确定性预测在 FY{int(years.iloc[0])} 至 FY{int(years.iloc[-1])} 期间未显示资金缺口。")
    else:
        gap_amount = _explanation_amount(det_df.loc[years.eq(first_gap), "unmet_shortfall"].iloc[0], cn)
        funding = _text(cn,
            f"FY{first_gap} is the first funding shortfall. {gap_amount} remains unfunded after available withdrawals in the deterministic projection.",
            f"首个资金缺口出现在 FY{first_gap}。确定性预测计入可用提款后，仍有 {gap_amount} 未获资金覆盖。")
    readings = [(_text(cn, "First funding shortfall", "首个资金缺口"), funding)]

    if len(years) > 1:
        retirement_year, _, _ = percentile_explanation_points(det_df, result["inputs"])
        later_years = years.iloc[1:]
        year = next(
            (candidate for candidate in (first_gap, retirement_year) if later_years.eq(candidate).any()),
            int(years.iloc[-1]),
        )
        idx = years.index[years.eq(year)][0]
        prior_idx = years.index[years.index.get_loc(idx) - 1]
        prior = int(years.loc[prior_idx])
        breakdown = build_cashflow_breakdown(
            det_df, {**result["inputs"], "ui_language": "中文" if cn else "English"},
        )
        change, drivers = cashflow_year_change(breakdown, idx, prior_idx)
        amount = _explanation_amount(change, cn, signed=True)
        movement = _text(cn,
            f"FY{prior} to FY{year}: Change in net cash flow before allocation: {amount}.",
            f"FY{prior} 至 FY{year}，配置前净现金流变动为 {amount}。")
        if drivers:
            changes = " / ".join(f"{label} ({_explanation_amount(delta, cn, signed=True)})" for label, delta in drivers)
            movement += _text(cn, f" Largest contributors: {changes}.", f" 影响最大的项目为 {changes}。")
    else:
        movement = _text(cn, "The projection contains one financial year, so there is no prior year to compare.",
                         "预测只包含一个财年，没有可供比较的上一年。")
    readings.append((_text(cn, "Why cash flow changed", "现金流变动原因"), movement))

    if result.get("client_base") is not None:
        shared = latest_shared_wealth(det_df, result["client_base"]["det_df"])
        if shared is None:
            comparison = _text(cn, "The scenarios have no financial years in common.",
                               "两个情景没有共同的财年。")
        else:
            year, named, baseline = shared
            named_amount = _explanation_amount(named, cn)
            base_amount = _explanation_amount(baseline, cn)
            delta = _explanation_amount(named - baseline, cn, signed=True)
            comparison = _text(cn,
                f"At the end of FY{year}, the last shared financial year, wealth is {named_amount} in this scenario and {base_amount} in the client base scenario. Difference (this scenario minus client base): {delta}. These are the run results before any chart sensitivity adjustments.",
                f"FY{year} 是最后一个共同财年。本情景期末财富为 {named_amount}，客户基础情景为 {base_amount}，差额（本情景减客户基础情景）为 {delta}。金额取自已运行的情景结果，未计入图表中的临时调整。")
        readings.append((_text(cn, "Compared with the client base scenario", "与客户基础情景比较"), comparison))
    return readings


def _chart_explanation(chart_key, result, cn):
    det_df = result["det_df"]
    inputs = result["inputs"]
    default = CHART_EXPLANATIONS[chart_key][1 if cn else 0]
    def amount(value):
        return f"{'-' if value < 0 else ''}${abs(value):,.0f}"

    if chart_key == "wealth_projection" and result.get("what_if"):
        summary = result["what_if"]["summary"]
        base = amount(summary["baseline_final_wealth"])
        adjusted = amount(summary["adjusted_final_wealth"])
        delta = amount(summary["final_wealth_delta"])
        year = int(det_df["financial_year_end"].iloc[-1])
        return _text(cn,
            f"At FY{year}, the base plan ends at {base} and the adjusted plan at {adjusted}. The combined difference is {delta} (adjusted minus base). The other report charts use the selected base scenario.",
            f"FY{year} 期末，基准方案为 {base}，调整方案为 {adjusted}，合计差额为 {delta}（调整减基准）。报告其他图表采用所选基准情景。")
    if chart_key == "percentile_paths" and not result["percentile_df"].empty:
        paths = result["percentile_df"]
        _, retirement, end = percentile_explanation_points(
            paths, {"start_financial_year": int(paths["financial_year_end"].iloc[0]), **inputs},
        )
        lines = [_text(cn, "The band from P10 to P90 spans the middle 80% of simulated wealth in each year. P50 is the median.",
                       "P10 至 P90 涵盖各财年模拟财富中间 80% 的范围，P50 为中位数。")]
        points = [(_text(cn, "Projection end", "预测期末"), end)]
        if retirement is not None:
            points.insert(0, (_text(cn, "Retirement spending starts", "退休支出开始"), retirement))
        for label, row in points:
            amounts = " / ".join(f"{key.upper()} {amount(row[key])}" for key in ("p10", "p50", "p90"))
            lines.append(f"{label} (FY{int(row['financial_year_end'])}) - {amounts}.")
        return " ".join(lines)
    if chart_key == "income_spending" and not det_df.empty:
        detail, totals = _cashflow_report_data(det_df, inputs, cn)
        years = det_df["financial_year_end"]
        target_year, _, _ = percentile_explanation_points(
            det_df, {"start_financial_year": int(years.iloc[0]), **inputs},
        )
        idx = years.index[years.eq(target_year)][0] if years.eq(target_year).any() else years.index[-1]
        net = sum(totals[key].loc[idx] for key in ("employment", "investment", "spending", "tax"))
        year = int(years.loc[idx])
        sentence = _text(cn,
            f"FY{year} net cash flow before allocation is {amount(net)}, after spending and household cash taxes and including any asset withdrawals.",
            f"FY{year} 计入资产提款、支出及家庭现金税款后，配置前净现金流为 {amount(net)}。")
        position = years.index.get_loc(idx)
        if position > 0:
            _, drivers = cashflow_year_change(detail, idx, years.index[position - 1])
            if drivers:
                label, change = drivers[0]
                sentence += _text(cn, f" Largest change versus the prior year: {label} ({amount(change)} effect on net cash flow).",
                                  f" 较上年变化最大的项目为{label}（对净现金流影响 {amount(change)}）。")
        return sentence
    return default


def _register_arial_compatible_font():
    font_candidates = [
        (Path("C:/Windows/Fonts/arial.ttf"), Path("C:/Windows/Fonts/arialbd.ttf")),
        (Path("/usr/share/fonts/truetype/msttcorefonts/Arial.ttf"), Path("/usr/share/fonts/truetype/msttcorefonts/Arial_Bold.ttf")),
        (Path("/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf"), Path("/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf")),
        (Path("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"), Path("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf")),
    ]
    for regular_path, bold_path in font_candidates:
        if not regular_path.exists():
            continue
        try:
            pdfmetrics.registerFont(TTFont("ArialReport", str(regular_path)))
            if bold_path.exists():
                pdfmetrics.registerFont(TTFont("ArialReport-Bold", str(bold_path)))
                pdfmetrics.registerFontFamily(
                    "ArialReport",
                    normal="ArialReport",
                    bold="ArialReport-Bold",
                    italic="ArialReport",
                    boldItalic="ArialReport-Bold",
                )
            return "ArialReport"
        except Exception:
            continue
    return "Helvetica"


def _register_cjk_compatible_font():
    font_candidates = [
        (Path("C:/Windows/Fonts/msyh.ttc"), Path("C:/Windows/Fonts/msyhbd.ttc"), 0),
        (Path("C:/Windows/Fonts/simsun.ttc"), Path("C:/Windows/Fonts/simhei.ttf"), 0),
        (Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"), Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"), 0),
        (Path("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"), Path("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"), 0),
        (Path("/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"), Path("/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"), 0),
    ]
    for regular_path, bold_path, subfont_index in font_candidates:
        if not regular_path.exists():
            continue
        try:
            pdfmetrics.registerFont(TTFont("CJKReport", str(regular_path), subfontIndex=subfont_index))
            if bold_path.exists():
                pdfmetrics.registerFont(TTFont("CJKReport-Bold", str(bold_path), subfontIndex=subfont_index))
                pdfmetrics.registerFontFamily(
                    "CJKReport",
                    normal="CJKReport",
                    bold="CJKReport-Bold",
                    italic="CJKReport",
                    boldItalic="CJKReport-Bold",
                )
            return "CJKReport"
        except Exception:
            continue
    try:
        pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))
        return "STSong-Light"
    except Exception:
        return "Helvetica"


def _pdf_text(value, is_chinese):
    """Escape text and keep Latin runs compact when a CID CJK fallback is used."""
    escaped_value = escape(str(value))
    if not is_chinese:
        return escaped_value
    return re.sub(
        r"[A-Za-z0-9][A-Za-z0-9 .,/$%()+:_\-]*",
        lambda match: f'<font name="Helvetica">{match.group(0)}</font>',
        escaped_value,
    )


def _styles(is_chinese):
    if is_chinese:
        font_name = _register_cjk_compatible_font()
        body_size = 11.0
        small_size = 9.5
    else:
        font_name = _register_arial_compatible_font()
        body_size = 12.0
        small_size = 10.0

    base = getSampleStyleSheet()
    return font_name, {
        "cover_kicker": ParagraphStyle("PdfCoverKicker", parent=base["Normal"], fontName=font_name, fontSize=10, leading=13, textColor=JBW_BLUE, spaceAfter=8),
        "cover_title": ParagraphStyle("PdfCoverTitle", parent=base["Title"], fontName=font_name, fontSize=30, leading=36, textColor=JBW_NAVY, alignment=TA_LEFT, spaceAfter=14),
        "cover_name": ParagraphStyle("PdfCoverName", parent=base["Normal"], fontName=font_name, fontSize=18, leading=23, textColor=JBW_DEEP_NAVY, spaceAfter=4),
        "cover_meta": ParagraphStyle("PdfCoverMeta", parent=base["BodyText"], fontName=font_name, fontSize=body_size, leading=18, textColor=JBW_INK, spaceAfter=2),
        "cover_note": ParagraphStyle("PdfCoverNote", parent=base["BodyText"], fontName=font_name, fontSize=small_size, leading=14, textColor=JBW_MUTED, spaceAfter=0),
        "title": ParagraphStyle("PdfTitle", parent=base["Title"], fontName=font_name, fontSize=24, leading=29, textColor=JBW_NAVY, alignment=TA_LEFT, spaceAfter=9),
        "subtitle": ParagraphStyle("PdfSubtitle", parent=base["Normal"], fontName=font_name, fontSize=body_size, leading=17, textColor=JBW_MUTED, spaceAfter=13),
        "h1": ParagraphStyle("PdfH1", parent=base["Heading1"], fontName=font_name, fontSize=18, leading=22, textColor=JBW_NAVY, spaceBefore=9, spaceAfter=7),
        "h2": ParagraphStyle("PdfH2", parent=base["Heading2"], fontName=font_name, fontSize=14, leading=18, textColor=JBW_DEEP_NAVY, spaceBefore=6, spaceAfter=5),
        "body": ParagraphStyle("PdfBody", parent=base["BodyText"], fontName=font_name, fontSize=body_size, leading=17, textColor=JBW_INK, spaceAfter=8),
        "small": ParagraphStyle("PdfSmall", parent=base["BodyText"], fontName=font_name, fontSize=small_size, leading=13, textColor=JBW_MUTED, spaceAfter=4),
        "table_header": ParagraphStyle("PdfTableHeader", parent=base["BodyText"], fontName=font_name, fontSize=small_size, leading=13, textColor=colors.white, spaceAfter=0),
        "metric": ParagraphStyle("PdfMetric", parent=base["BodyText"], fontName=font_name, fontSize=12, leading=15, alignment=TA_CENTER, textColor=JBW_DEEP_NAVY),
    }


def _footer(canvas, doc, font_name, is_chinese):
    canvas.saveState()
    canvas.setFillColor(JBW_NAVY)
    canvas.rect(0, A4[1] - 5 * mm, A4[0], 5 * mm, fill=1, stroke=0)
    canvas.setStrokeColor(JBW_GRID)
    canvas.setLineWidth(0.5)
    canvas.line(18 * mm, 14 * mm, A4[0] - 18 * mm, 14 * mm)
    canvas.setFont(font_name, 8)
    canvas.setFillColor(JBW_MUTED)
    canvas.drawString(18 * mm, 9 * mm, _text(is_chinese, "Financial modelling report - indicative only", "财务模型报告 - 仅供参考"))
    canvas.drawRightString(A4[0] - 18 * mm, 9 * mm, f"{doc.page}")
    canvas.restoreState()


def build_bilingual_report_snapshot(**report_options):
    """Render both languages from the same inputs and retain the finished bytes."""
    reference = uuid4().hex[:12].upper()
    generated_at = datetime.now()
    files = {
        language: build_pdf_report_bytes(
            **report_options, report_language=language, report_reference=reference, generated_at=generated_at,
        )
        for language in ("English", "中文")
    }
    return {
        "reference": reference,
        "generated_at": generated_at,
        "scenario": report_options["selected_scenario"],
        "value_mode": report_options["value_mode"],
        "files": files,
    }


def client_cover_readings(result, comparisons, selected, cn):
    det = result["det_df"]
    if det.empty:
        return []
    years = det["financial_year_end"]
    first_gap = first_unfunded_year(result.get("nominal_det_df", det))
    if first_gap is None:
        funding = _text(cn, "The fixed-return projection covers all planned bills.", "按固定回报预测，所有预计开支都能付清。")
    else:
        gap = "A$" + format(det.loc[years.eq(first_gap), "unmet_shortfall"].iloc[0], ",.0f")
        funding = _text(cn, f"FY{first_gap} is the first year with bills still unpaid ({gap}).",
                        f"FY{first_gap} 首次出现付不起的开支，金额为 {gap}。")
    if result.get("success_rate") is not None:
        rate = _percentage(result["success_rate"])
        funding += _text(cn, f" In market simulations, {rate} of runs cover every planned bill.",
                         f"考虑市场波动后，{rate} 的模拟路径能全程付清开支。")
    breakdown = build_cashflow_breakdown(det, result["inputs"])
    needs = cashflow_asset_funding_need(det, breakdown)
    positive = needs[needs >= 0.005]
    if positive.empty:
        timing = _text(cn, "Projected income covers spending and tax in every year before withdrawals or property sales.",
                       "预测期内，每年的收入都能覆盖开支和税款。")
    else:
        first_need, largest_need = int(years.loc[positive.index[0]]), int(years.loc[positive.idxmax()])
        peak = "A$" + format(positive.max(), ",.0f")
        timing = _text(cn, f"From FY{first_need}, the plan needs assets or other funding to help pay bills. The largest annual need is {peak} in FY{largest_need}.",
                       f"从 FY{first_need} 起，至少有一年需要动用资产或另筹资金来付账。FY{largest_need} 的需求最高，为 {peak}。")
    baseline = float(det["total_wealth"].iloc[-1])
    current_key = result.get("comparison_key", selected)
    candidates = [(name, item["det_df"]) for name, item in comparisons.items()
                  if name != current_key and item["det_df"] is not det]
    if (client_base := result.get("client_base")) is not None:
        candidates.append((_text(cn, "Client base scenario", "客户基础情景"), client_base["det_df"]))
    if (what_if := result.get("what_if")) and what_if.get("changes"):
        candidates.append((_text(cn, "Chart sensitivity test", "图表敏感度试算"), what_if["det_df"]))
    differences = [(name, float(frame["total_wealth"].iloc[-1]) - baseline)
                   for name, frame in candidates if frame["financial_year_end"].tolist() == years.tolist()]
    if differences:
        title, delta = max(differences, key=lambda item: abs(item[1]))
        amount = "A$" + format(abs(delta), ",.0f")
        label = _scenario_label(title, cn)
        adjustment = _text(cn, f"{label} leaves {amount} {'less' if delta < 0 else 'more'} at the end of the projection.",
                           f"「{label}」的预测期末财富{'少' if delta < 0 else '多'} {amount}。")
        if abs(delta) < 0.005:
            adjustment = _text(cn, "The tested alternatives have the same projected ending wealth.",
                               "已试算的方案预计期末财富相同。")
    else:
        adjustment = _text(cn, "This report contains one plan for this projection period.",
                           "同一预测期内，本报告目前只有一个方案。")
    return [
        (_text(cn, "Can the plan cover its bills?", "预计开支能付清吗？"), funding),
        (_text(cn, "Which years need attention?", "哪几年值得留意？"), timing),
        (_text(cn, "Largest tested impact on ending wealth", "已试算方案中对期末财富影响最大的一项"), adjustment),
    ]


def build_pdf_report_bytes(
    selected_result,
    comparison_results,
    selected_scenario,
    selected_chart_keys,
    value_mode="Future Value",
    input_warnings=None,
    output_warnings=None,
    report_language=None,
    report_detail="Client Summary",
    adviser_notes="",
    report_reference="",
    generated_at=None,
):
    selected_chart_keys = [key for key in selected_chart_keys if key in PDF_CHART_KEYS]
    inputs = selected_result["inputs"]
    det_df = selected_result["det_df"]
    summary_df = selected_result["summary_df"]
    is_chinese = _language_is_chinese(report_language) if report_language is not None else _is_chinese(inputs)
    font_name, styles = _styles(is_chinese)
    report_detail = report_detail if report_detail in {
        "Client Summary", "Advice Support Report", "Technical Appendix"
    } else "Client Summary"

    output = io.BytesIO()
    document = SimpleDocTemplate(
        output,
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=20 * mm,
        bottomMargin=19 * mm,
        title=str(inputs.get("report_title") or _text(is_chinese, "Financial Projection Report", "财务预测报告")),
        author="Retirement Modelling Suite (Australia)",
    )
    story = []

    report_title = str(inputs.get("report_title") or _text(is_chinese, "Financial Projection Report", "财务预测报告"))
    title_style = styles["cover_title"]
    if is_chinese and not any("\u4e00" <= character <= "\u9fff" for character in report_title):
        _, latin_styles = _styles(False)
        title_style = latin_styles["cover_title"]

    generated_at = generated_at or datetime.now()
    prepared_for = _household_display_name(inputs, is_chinese)
    is_client = report_detail == "Client Summary"
    story.append(Spacer(1, (7 if is_client else 20) * mm))
    story.append(Paragraph(
        _text(is_chinese, "FINANCIAL MODELLING REPORT", "财务模型报告"),
        styles["cover_kicker"],
    ))
    story.append(Paragraph(_pdf_text(report_title, is_chinese), title_style))
    story.append(Spacer(1, 7 * mm))
    story.append(Paragraph(_text(is_chinese, "Prepared for", "为以下客户编制"), styles["cover_kicker"]))
    story.append(Paragraph(_pdf_text(prepared_for, is_chinese), styles["cover_name"]))
    story.append(Spacer(1, 10 * mm))

    cover_details = [
        (_text(is_chinese, "Scenario", "分析情景"), _scenario_label(selected_scenario, is_chinese)),
        (_text(is_chinese, "Report detail", "报告详细程度"), _report_detail_label(report_detail, is_chinese)),
        (_text(is_chinese, "Value basis", "价值口径"), _text(is_chinese, "Present Value", "现值") if value_mode == "Present Value" else _text(is_chinese, "Future Value", "终值")),
        (_text(is_chinese, "Report date", "报告日期"), generated_at.strftime("%d %B %Y") if not is_chinese else generated_at.strftime("%Y年%m月%d日")),
    ]
    if report_reference:
        cover_details.append((_text(is_chinese, "Report reference", "报告编号"), report_reference))
    cover_rows = [
        [
            Paragraph(f"<b>{_pdf_text(label, is_chinese)}</b>", styles["cover_meta"]),
            Paragraph(_pdf_text(value, is_chinese), styles["cover_meta"]),
        ]
        for label, value in cover_details
    ]
    cover_table = Table(cover_rows, colWidths=[39 * mm, 121 * mm], rowHeights=[12 * mm] * len(cover_rows))
    cover_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), JBW_MIST),
        ("LINEBELOW", (0, 0), (-1, -2), 0.5, JBW_GRID),
        ("BOX", (0, 0), (-1, -1), 0.6, JBW_GRID),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(cover_table)
    if is_client:
        story.append(Spacer(1, 4 * mm))
        for label, explanation in client_cover_readings(selected_result, comparison_results, selected_scenario, is_chinese):
            story.append(Paragraph(f"<b>{_pdf_text(label, is_chinese)}</b>", styles["body"]))
            story.append(Paragraph(_pdf_text(explanation, is_chinese), styles["body"]))
    story.append(Spacer(1, (4 if is_client else 18) * mm))

    confidentiality = Table([[Paragraph(
        _text(
            is_chinese,
            "<b>PRIVATE &amp; CONFIDENTIAL</b><br/>Prepared for discussion with the named client. This document contains indicative modelling outcomes and should be read with the important notes in this report.",
            "<b>私人及保密</b><br/>本报告仅供与上述客户讨论使用，其中包含示意性模型结果，并应结合报告中的重要说明一并阅读。",
        ),
        styles["cover_note"],
    )]], colWidths=[160 * mm])
    confidentiality.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), JBW_SKY),
        ("BOX", (0, 0), (-1, -1), 0.7, JBW_TEAL),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
        ("TOPPADDING", (0, 0), (-1, -1), 9),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 9),
    ]))
    story.append(confidentiality)
    story.append(PageBreak())

    story.append(Paragraph(_text(is_chinese, "Executive summary", "执行摘要"), styles["title"]))
    story.append(Paragraph(
        _text(
            is_chinese,
            "This concise report summarises the selected projection, key lifecycle points and the charts chosen before export.",
            "本简要报告概述所选预测情景、关键生命周期节点，以及导出前勾选的图表。",
        ),
        styles["body"],
    ))

    success_rate = _safe_number(selected_result.get("success_rate"))
    final_values = summary_df["final_wealth"] if "final_wealth" in summary_df.columns else pd.Series(dtype=float)
    median_final = _safe_number(final_values.median()) if not final_values.empty else 0
    p10_final = _safe_number(final_values.quantile(0.10)) if not final_values.empty else 0
    p90_final = _safe_number(final_values.quantile(0.90)) if not final_values.empty else 0
    end_wealth = _safe_number(det_df.iloc[-1].get("total_wealth", 0)) if not det_df.empty else 0

    metric_data = [
        [
            Paragraph(_text(is_chinese, "Success rate", "成功率"), styles["small"]),
            Paragraph(_text(is_chinese, "Median final wealth", "最终财富中位数"), styles["small"]),
            Paragraph(_pdf_text(_text(is_chinese, "P10 / P90 range", "P10 / P90 区间"), is_chinese), styles["small"]),
            Paragraph(_text(is_chinese, "Deterministic final wealth", "确定性最终财富"), styles["small"]),
        ],
        [
            Paragraph(f"<b>{_pdf_text(_percentage(success_rate), is_chinese)}</b>", styles["metric"]),
            Paragraph(f"<b>{_pdf_text(_money(median_final), is_chinese)}</b>", styles["metric"]),
            Paragraph(f"<b>{_pdf_text(f'{_money(p10_final)} / {_money(p90_final)}', is_chinese)}</b>", styles["metric"]),
            Paragraph(f"<b>{_pdf_text(_money(end_wealth), is_chinese)}</b>", styles["metric"]),
        ],
    ]
    metric_table = Table(metric_data, colWidths=[43 * mm] * 4, rowHeights=[11 * mm, 13 * mm])
    metric_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), JBW_SKY),
        ("BOX", (0, 0), (-1, -1), 0.5, JBW_GRID),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, JBW_GRID),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(metric_table)
    story.append(Spacer(1, 4 * mm))
    active_scope = active_module_names(inputs, is_chinese=is_chinese)
    story.append(Paragraph(
        f"<b>{_pdf_text(_text(is_chinese, 'Included client modules', '已纳入客户模块'), is_chinese)}:</b> {_pdf_text(', '.join(active_scope), is_chinese)}",
        styles["small"],
    ))
    story.append(Spacer(1, 3 * mm))

    story.append(Paragraph(_text(is_chinese, "Assumptions at export", "导出时采用的假设"), styles["h1"]))
    if not det_df.empty:
        first_year, last_year = det_df["financial_year_end"].iloc[[0, -1]]
        period = f"FY{int(first_year)} - FY{int(last_year)}"
        story.append(Paragraph(_pdf_text(_text(is_chinese,
            f"{_scenario_label(selected_scenario, is_chinese)} | {period} | "
            + ("Start-year purchasing power (present value)." if value_mode == "Present Value" else "Dollars of each projected year (future value)."),
            f"{_scenario_label(selected_scenario, is_chinese)} | {period} | "
            + ("按起始财年购买力（现值）。" if value_mode == "Present Value" else "按各预测财年金额（终值）。"),
        ), is_chinese), styles["body"]))
    assumptions = []
    for key, en, zh, formatter in (
        ("annual_living_expenses", "Current annual spending", "当前年度支出", _money),
        ("retirement_spending", "Annual retirement spending", "退休年度支出", _money),
        ("inflation_rate", "Annual inflation", "年通胀率", _percentage),
        ("person1_retirement_age", "Person 1 retirement age", "人物 1 退休年龄", str),
        ("person2_retirement_age", "Person 2 retirement age", "人物 2 退休年龄", str),
    ):
        if key in inputs and (key != "person2_retirement_age" or inputs.get("household_mode") != "One Person"):
            assumptions.append(f"{_text(is_chinese, en, zh)}: {formatter(inputs[key])}")
    story.append(Paragraph(_pdf_text(" | ".join(assumptions), is_chinese), styles["body"]))
    if selected_result.get("what_if"):
        what_if = selected_result["what_if"]
        if what_if["changes"]:
            changes = " | ".join(
                f"{_text(is_chinese, en, zh)}: {value.replace(' -> ', ' / ')}"
                for en, zh, value in what_if["changes"]
            )
            story.append(Paragraph(_pdf_text(_text(is_chinese, "Sensitivity settings (base / adjusted): ", "敏感度调整（基准 / 调整）：") + changes, is_chinese), styles["body"]))
    review = list(output_warnings or []) + list(input_warnings or [])
    review_note = (_localise_warning(review[0], is_chinese) if review else
                   _text(is_chinese, "Confirm that the spending budget and retirement timing reflect the household plan.",
                         "请确认支出预算和退休时间与家庭规划一致。"))
    story.append(Paragraph(_text(is_chinese, "First review item", "优先核对事项"), styles["h1"]))
    story.append(Paragraph(_pdf_text(review_note, is_chinese), styles["body"]))
    story.append(PageBreak())

    strategy_df = build_strategy_comparison_df(comparison_results, is_chinese=is_chinese)
    if not strategy_df.empty and len(strategy_df) > 1:
        story.append(Paragraph(_text(is_chinese, "Strategy outcomes", "策略结果"), styles["h1"]))
        strategy_rows = [[
            Paragraph(_text(is_chinese, "Scenario", "情景"), styles["table_header"]),
            Paragraph(_text(is_chinese, "Retirement wealth", "退休时财富"), styles["table_header"]),
            Paragraph(_text(is_chinese, "Final wealth", "最终财富"), styles["table_header"]),
            Paragraph(_text(is_chinese, "Failure", "失败概率"), styles["table_header"]),
            Paragraph(_text(is_chinese, "Cumulative tax", "累计税款"), styles["table_header"]),
            Paragraph(_text(is_chinese, "Break-even", "收支平衡年"), styles["table_header"]),
        ]]
        for _, row in strategy_df.iterrows():
            strategy_rows.append([
                Paragraph(_pdf_text(row["scenario"], is_chinese), styles["small"]),
                Paragraph(_pdf_text(_money(row["retirement_wealth"]), is_chinese), styles["small"]),
                Paragraph(_pdf_text(_money(row["final_wealth"]), is_chinese), styles["small"]),
                Paragraph(_pdf_text(_percentage(row["failure_probability"]), is_chinese), styles["small"]),
                Paragraph(_pdf_text(_money(row["cumulative_tax"]), is_chinese), styles["small"]),
                Paragraph(_pdf_text("-" if pd.isna(row["break_even_year"]) else f"FY{int(row['break_even_year'])}", is_chinese), styles["small"]),
            ])
        strategy_table = Table(strategy_rows, colWidths=[29 * mm, 31 * mm, 31 * mm, 23 * mm, 31 * mm, 27 * mm], repeatRows=1)
        strategy_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), JBW_NAVY),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.4, JBW_GRID),
            ("BACKGROUND", (0, 1), (-1, -1), JBW_MIST),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 3),
            ("RIGHTPADDING", (0, 0), (-1, -1), 3),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))
        story.append(strategy_table)
        best_row = strategy_df.sort_values(["failure_probability", "final_wealth"], ascending=[True, False]).iloc[0]
        best_summary = _text(
            is_chinese,
            f"On the modelled outcomes, {best_row['scenario']} has the lowest failure probability, with final wealth of {_money(best_row['final_wealth'])}. This is a comparison result, not a recommendation.",
            f"根据模型结果，{best_row['scenario']} 的失败概率最低，最终财富为 {_money(best_row['final_wealth'])}。这属于比较结果，并非建议。",
        )
        story.append(Paragraph(_pdf_text(best_summary, is_chinese), styles["small"]))

    debt_strategy_df = build_debt_strategy_comparison_df(comparison_results, is_chinese=is_chinese)
    if not debt_strategy_df.empty and (
        len(debt_strategy_df) > 1
        or float(selected_result["inputs"].get("non_deductible_debt_balance", 0.0)) > 0
        or float(selected_result["inputs"].get("investment_deductible_debt_balance", 0.0)) > 0
        or float(selected_result["inputs"].get("residential_property_loan_balance", 0.0)) > 0
        or float(selected_result["inputs"].get("main_residence_loan_balance", 0.0)) > 0
    ):
        story.append(Paragraph(_text(is_chinese, "Debt strategy outcomes", "债务策略结果"), styles["h1"]))
        debt_rows = [[
            Paragraph(_text(is_chinese, "Scenario", "情景"), styles["table_header"]),
            Paragraph(_text(is_chinese, "Interest", "累计利息"), styles["table_header"]),
            Paragraph(_text(is_chinese, "Home loan", "自住房贷款"), styles["table_header"]),
            Paragraph(_text(is_chinese, "Property loan", "投资物业贷款"), styles["table_header"]),
            Paragraph(_text(is_chinese, "Other non-deductible", "其他不可抵扣"), styles["table_header"]),
            Paragraph(_text(is_chinese, "Other deductible", "其他可抵扣"), styles["table_header"]),
            Paragraph(_text(is_chinese, "Final wealth", "最终财富"), styles["table_header"]),
        ]]
        for _, row in debt_strategy_df.iterrows():
            debt_rows.append([
                Paragraph(_pdf_text(row["scenario"], is_chinese), styles["small"]),
                Paragraph(_pdf_text(_money(row["cumulative_interest"]), is_chinese), styles["small"]),
                Paragraph(_pdf_text(_money(row["ending_home_loan"]), is_chinese), styles["small"]),
                Paragraph(_pdf_text(_money(row["ending_property_loan"]), is_chinese), styles["small"]),
                Paragraph(_pdf_text(_money(row["ending_non_deductible_debt"]), is_chinese), styles["small"]),
                Paragraph(_pdf_text(_money(row["ending_deductible_debt"]), is_chinese), styles["small"]),
                Paragraph(_pdf_text(_money(row["final_wealth"]), is_chinese), styles["small"]),
            ])
        debt_table = Table(debt_rows, colWidths=[25 * mm, 23 * mm, 24 * mm, 25 * mm, 25 * mm, 25 * mm, 25 * mm], repeatRows=1)
        debt_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), JBW_NAVY),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.4, JBW_GRID),
            ("BACKGROUND", (0, 1), (-1, -1), JBW_MIST),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 3),
            ("RIGHTPADDING", (0, 0), (-1, -1), 3),
        ]))
        story.append(debt_table)
        debt_note = _text(
            is_chinese,
            "The home loan and residential-investment-property loan are modelled separately from other investment debt. Interest deductibility must be confirmed from the use of borrowed funds and actual loan records.",
            "自住房贷款及住宅投资物业贷款与其他投资债务分别建模。利息能否抵扣必须根据借款资金用途及实际贷款记录确认。",
        )
        story.append(Paragraph(_pdf_text(debt_note, is_chinese), styles["small"]))

    story.append(CondPageBreak(75 * mm))
    story.append(Paragraph(_text(is_chinese, "Future outlook", "未来情况概述"), styles["h1"]))
    start_year = int(det_df["financial_year_end"].iloc[0]) if not det_df.empty else 0
    end_year = int(det_df["financial_year_end"].iloc[-1]) if not det_df.empty else 0
    start_wealth = _safe_number(det_df.iloc[0].get("total_wealth", 0)) if not det_df.empty else 0
    start_amount, end_amount = _money(start_wealth), _money(end_wealth)
    if start_wealth == end_wealth:
        wealth_summary = _text(
            is_chinese,
            f"Deterministic total wealth is {end_amount} in both FY{start_year} and FY{end_year}.",
            f"确定性预测中，FY{start_year} 和 FY{end_year} 的总财富均为 {end_amount}。",
        )
    elif start_amount == end_amount:
        wealth_summary = _text(
            is_chinese,
            f"Deterministic total wealth rounds to {end_amount} in both FY{start_year} and FY{end_year}.",
            f"按报告精度取整后，FY{start_year} 和 FY{end_year} 的确定性总财富均为 {end_amount}。",
        )
    else:
        wealth_direction = _text(is_chinese, "increases", "增加") if end_wealth > start_wealth else _text(is_chinese, "decreases", "减少")
        wealth_summary = _text(
            is_chinese,
            f"From FY{start_year} to FY{end_year}, deterministic total wealth {wealth_direction} from {start_amount} to {end_amount}.",
            f"从 FY{start_year} 至 FY{end_year}，确定性总财富预计由 {start_amount}{wealth_direction}至 {end_amount}。",
        )
    outlook = _text(
        is_chinese,
        f"{wealth_summary} The Monte Carlo success rate is {_percentage(success_rate)}, with final wealth centred around {_money(median_final)} and a P10-P90 range of {_money(p10_final)} to {_money(p90_final)}.",
        f"{wealth_summary}蒙特卡洛成功率为 {_percentage(success_rate)}，期末财富中位数约为 {_money(median_final)}，P10-P90 区间为 {_money(p10_final)} 至 {_money(p90_final)}。",
    )
    story.append(Paragraph(_pdf_text(outlook, is_chinese), styles["body"]))
    for label, explanation in _client_result_readings(selected_result, is_chinese):
        story.append(Paragraph(label, styles["h2"]))
        story.append(Paragraph(_pdf_text(explanation, is_chinese), styles["body"]))

    story.append(Paragraph(_text(is_chinese, "Key milestones", "关键节点"), styles["h1"]))
    milestones = build_key_milestones(
        det_df, inputs, is_chinese=is_chinese, nominal_det_df=selected_result.get("nominal_det_df"),
    )
    milestone_rows = [[
        Paragraph(_text(is_chinese, "Event", "事件"), styles["table_header"]),
        Paragraph(_text(is_chinese, "FY", "财年"), styles["table_header"]),
        Paragraph(_text(is_chinese, "Total wealth", "总财富"), styles["table_header"]),
        Paragraph(_text(is_chinese, "Interpretation", "说明"), styles["table_header"]),
    ]]
    for item in milestones:
        milestone_rows.append([
            Paragraph(_pdf_text(item["event"], is_chinese), styles["small"]),
            Paragraph(_pdf_text(item["year"], is_chinese), styles["small"]),
            Paragraph(_pdf_text(_money(item["wealth"]), is_chinese), styles["small"]),
            Paragraph(_pdf_text(item["note"], is_chinese), styles["small"]),
        ])
    milestone_table = Table(milestone_rows, colWidths=[43 * mm, 18 * mm, 30 * mm, 81 * mm], repeatRows=1)
    milestone_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), JBW_NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.4, JBW_GRID),
        ("BACKGROUND", (0, 1), (-1, -1), JBW_MIST),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(milestone_table)
    expenses = inputs.get("large_expenses", [])
    if expenses:
        expense_heading = _text(
            is_chinese, "Scheduled one-off expenses (amounts in the year paid)", "计划内一次性大额支出（按支付财年的金额列示）",
        )
        story.append(Paragraph(expense_heading, styles["h2"]))
        projected_years = set(det_df["financial_year_end"])
        for expense in expenses:
            year = expense["financial_year"]
            label = f"FY{year} · ${expense['amount']:,.2f}"
            if expense["note"]:
                label += f" · {expense['note']}"
            if year not in projected_years:
                label += _text(is_chinese, " (outside projection)", "（超出预测期）")
            story.append(Paragraph(_pdf_text(label, is_chinese), styles["body"]))

    combined_warnings = list(input_warnings or []) + list(output_warnings or [])
    if combined_warnings:
        story.append(Paragraph(_text(is_chinese, "Items requiring review", "需要审阅的事项"), styles["h1"]))
        for warning in combined_warnings[:8]:
            story.append(Paragraph(f"- {_pdf_text(_localise_warning(warning, is_chinese), is_chinese)}", styles["body"]))

    if report_detail in {"Advice Support Report", "Technical Appendix"}:
        story.append(PageBreak())
        story.append(Paragraph(_text(is_chinese, "Advice support analysis", "建议支持分析"), styles["title"]))
        if not strategy_df.empty:
            story.append(Paragraph(_text(is_chinese, "Key risks and downside observations", "关键风险及不利情景"), styles["h1"]))
            for _, row in strategy_df.iterrows():
                story.append(Paragraph(
                    f"<b>{_pdf_text(row['scenario'], is_chinese)}:</b> {_pdf_text(row['key_risks'], is_chinese)}",
                    styles["body"],
                ))

            assumption_df = build_assumption_change_df(comparison_results, is_chinese=is_chinese)
            if not assumption_df.empty:
                story.append(Paragraph(_text(is_chinese, "Key assumption changes", "关键假设变化"), styles["h1"]))
                assumption_rows = [[
                    Paragraph(_text(is_chinese, "Scenario", "情景"), styles["table_header"]),
                    Paragraph(_text(is_chinese, "Withdrawal order", "提取顺序"), styles["table_header"]),
                    Paragraph(_text(is_chinese, "Cash floor", "现金底线"), styles["table_header"]),
                    Paragraph(_text(is_chinese, "Non-super reserve", "非养老金保留"), styles["table_header"]),
                    Paragraph(_text(is_chinese, "Property reserve", "物业保留"), styles["table_header"]),
                ]]
                for _, row in assumption_df.iterrows():
                    assumption_rows.append([
                        Paragraph(_pdf_text(row["scenario"], is_chinese), styles["small"]),
                        Paragraph(_pdf_text(row["withdrawal_order"], is_chinese), styles["small"]),
                        Paragraph(_pdf_text(_money(row["cash_reserve_floor"]), is_chinese), styles["small"]),
                        Paragraph(_pdf_text(_money(row["non_super_estate_reserve"]), is_chinese), styles["small"]),
                        Paragraph(_pdf_text(_money(row["property_estate_reserve"]), is_chinese), styles["small"]),
                    ])
                assumption_table = Table(assumption_rows, colWidths=[25 * mm, 69 * mm, 24 * mm, 27 * mm, 27 * mm], repeatRows=1)
                assumption_table.setStyle(TableStyle([
                    ("BACKGROUND", (0, 0), (-1, 0), JBW_NAVY),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("GRID", (0, 0), (-1, -1), 0.4, JBW_GRID),
                    ("BACKGROUND", (0, 1), (-1, -1), JBW_MIST),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 3),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                ]))
                story.append(assumption_table)

        story.append(Paragraph(_text(is_chinese, "Adviser notes", "顾问备注"), styles["h1"]))
        notes_text = str(adviser_notes or "").strip()
        story.append(Paragraph(
            _pdf_text(notes_text, is_chinese) if notes_text else _text(is_chinese, "No adviser notes were entered.", "未填写顾问备注。"),
            styles["body"],
        ))

    if report_detail == "Technical Appendix":
        story.append(PageBreak())
        story.append(Paragraph(_text(is_chinese, "Technical appendix", "技术附录"), styles["title"]))
        story.append(Paragraph(_text(is_chinese, "Policy status", "政策状态"), styles["h1"]))
        policy_rows = [
            (_text(is_chinese, "Personal tax and super settings", "个人税及 Super 设置"), _text(is_chinese, "Current configured policy", "当前已配置政策")),
        ]
        if inputs.get("module_non_super_enabled", True):
            policy_rows.extend([
                (_text(is_chinese, "2026 Budget CGT core reform", "2026 Budget CGT 核心改革"), _text(is_chinese, "Enacted", "已立法")),
                (_text(is_chinese, "CGT transition allocation", "CGT 过渡分配"), _text(is_chinese, "Annual pooled estimate", "年度汇总估算")),
            ])
        if inputs.get("module_property_enabled", False):
            policy_rows.extend([
                (_text(is_chinese, "Residential negative-gearing restriction", "住宅负扣税限制"), _text(is_chinese, "Enacted; aggregate estimate", "已立法；汇总估算")),
                (_text(is_chinese, "Property sale CGT", "物业出售 CGT"), _text(is_chinese, "Not modelled", "尚未建模")),
            ])
        if inputs.get("module_trust_enabled", False):
            policy_rows.append((_text(is_chinese, "Discretionary trust minimum tax", "Discretionary trust 最低税"), _text(is_chinese, "Exposure draft - not enacted", "征求意见稿 - 尚未立法")))
        if inputs.get("module_investment_debt_enabled", False):
            policy_rows.append((_text(is_chinese, "Debt deductibility", "债务利息抵扣资格"), _text(is_chinese, "User-confirmed loan-purpose assumption", "由用户确认借款资金用途")))
        policy_table = Table(
            [[Paragraph(f"<b>{_pdf_text(label, is_chinese)}</b>", styles["small"]), Paragraph(_pdf_text(status, is_chinese), styles["small"])] for label, status in policy_rows],
            colWidths=[86 * mm, 86 * mm],
        )
        policy_table.setStyle(TableStyle([
            ("GRID", (0, 0), (-1, -1), 0.4, JBW_GRID),
            ("BACKGROUND", (0, 0), (-1, -1), JBW_MIST),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ]))
        story.append(policy_table)

        story.append(Paragraph(_text(is_chinese, "Calculation methodology", "计算方法"), styles["h1"]))
        methodology_items = [
            _text(is_chinese, "Annual deterministic projection models salary, spending, tax, cash and each selected client module.", "年度确定性预测会建模工资、支出、税务、现金及每个已选择的客户模块。"),
            _text(is_chinese, "Monte Carlo paths use the selected return assumptions and a fixed seed for reproducibility.", "蒙特卡洛路径采用所选回报假设，并使用固定随机种子以便复现。"),
            _text(is_chinese, "Asset drawdown follows the selected source order and respects nominated reserves where possible.", "资产提取遵循所选资金来源顺序，并在可能范围内保留指定储备。"),
        ]
        if inputs.get("module_cash_surplus_enabled", True) and (
            inputs.get("module_investment_debt_enabled", False)
            or float(inputs.get("main_residence_loan_balance", 0.0)) > 0
            or float(inputs.get("residential_property_loan_balance", 0.0)) > 0
        ):
            methodology_items.append(_text(is_chinese, "Annual cash surplus follows the selected debt, offset and investment allocation order. Offsets reduce interest while remaining liquid; direct repayments reduce principal and may not remain redrawable.", "年度现金盈余按照所选债务、Offset 及投资分配顺序处理。Offset 在保持流动性的同时减少利息；直接还款会降低本金且未必可以再次提取。"))
        if float(inputs.get("main_residence_loan_balance", 0.0)) > 0:
            methodology_items.append(_text(is_chinese, "The main-residence loan is reduced using the entered annual principal-and-interest repayment.", "自住房贷款按输入的年度本息还款额减少。"))
        if inputs.get("module_property_enabled", False):
            methodology_items.append(_text(is_chinese, "The residential-investment-property loan is reduced using the entered annual principal-and-interest repayment. Partial property disposals proportionally reduce value and debt after estimated selling costs. Property CGT is not included.", "住宅投资物业贷款按输入的年度本息还款额减少。部分物业出售会在计入预计出售成本后，按比例减少物业价值及贷款；物业 CGT 未纳入。"))
        if inputs.get("module_investment_debt_enabled", False):
            methodology_items.append(_text(is_chinese, "Other deductible and non-deductible investment debts are reduced using their separately entered annual principal-and-interest repayments.", "其他可抵扣及不可抵扣投资债务分别按所输入的年度本息还款额减少。"))
        for item in methodology_items:
            story.append(Paragraph(f"- {escape(item)}", styles["body"]))

        story.append(Paragraph(_text(is_chinese, "Data sources and reconciliation", "数据来源及对账"), styles["h1"]))
        story.append(Paragraph(_text(
            is_chinese,
            "Policy parameters and source links are maintained in the application's policy configuration and Budget modelling notes. Advice and tax-return work must be reconciled to current legislation, ATO guidance, actual asset records, published CPI and client source documents.",
            "政策参数及来源链接维护于应用的政策配置和 Budget 建模说明中。用于建议及报税时，必须与现行法规、ATO 指引、实际资产记录、正式 CPI 及客户原始文件进行对账。",
        ), styles["body"]))

    if selected_chart_keys:
        story.append(PageBreak())
        story.append(Paragraph(_text(is_chinese, "Selected charts and interpretation", "所选图表及解释"), styles["h1"]))
        for index, chart_key in enumerate(selected_chart_keys):
            if index > 0:
                story.append(PageBreak())
            label, drawing, explanation = _chart_flowable(
                chart_key,
                selected_result,
                comparison_results,
                selected_scenario,
                value_mode,
                font_name,
                is_chinese,
            )
            story.append(Paragraph(label, styles["h2"]))
            story.append(drawing)
            story.append(Paragraph(_pdf_text(explanation, is_chinese), styles["small"]))
            story.append(Spacer(1, 3 * mm))

    story.append(CondPageBreak(55 * mm))
    story.append(Paragraph(_text(is_chinese, "Important notes", "重要说明"), styles["h1"]))
    story.append(Paragraph(
        _text(
            is_chinese,
            "This report is generated from modelling assumptions and simulated outcomes. It is for planning and educational purposes only, is not personal financial or tax advice, and should be reviewed against client objectives, risk tolerance, current legislation and asset-level records. CGT transition allocations and draft trust-tax results are estimates where noted in the application.",
            "本报告基于模型假设和模拟结果生成，仅用于规划及教育目的，不构成个人财务或税务建议。使用前应结合客户目标、风险承受能力、现行法规及单项资产记录进行审阅。APP 中标注的 CGT 过渡分配及信托税草案结果均属于估算。",
        ),
        styles["small"],
    ))

    document.build(
        story,
        onFirstPage=lambda canvas, doc: _footer(canvas, doc, font_name, is_chinese),
        onLaterPages=lambda canvas, doc: _footer(canvas, doc, font_name, is_chinese),
    )
    return output.getvalue()
