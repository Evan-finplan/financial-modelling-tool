import math
import re
from html import escape

import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio

from results_story import round_aud_to_ten_thousand


_CURRENCY_HOVER = re.compile(r"\$%\{(x|y|customdata):,\.0f\}|%\{(x|y):\$,\.0f\}")


def round_currency_hover(fig, *, monetary_y=False):
    """Update tooltip amounts while preserving geometry, years and percentages."""
    for trace in fig.data:
        template = trace.hovertemplate or ""
        match = _CURRENCY_HOVER.search(template)
        if match:
            # Each monetary tooltip in these figures uses a single data series.
            field = match.group(1) or match.group(2)
            template = _CURRENCY_HOVER.sub("%{customdata}", template)
        elif monetary_y and "%{y}" in template:
            field = "y"
            template = template.replace("%{y}", "%{customdata}")
        else:
            continue
        labels = []
        for amount in getattr(trace, field):
            if amount is None or not math.isfinite(amount):
                labels.append("—")
            else:
                rounded = round_aud_to_ten_thousand(amount)
                labels.append(f"{'-' if rounded < 0 else ''}${abs(rounded):,}")
        trace.customdata = labels
        trace.hovertemplate = template
    return fig


VIVID_COLOURWAY = [
    "#1F77B4",
    "#FF7F0E",
    "#2CA02C",
    "#D62728",
    "#9467BD",
    "#8C564B",
    "#E377C2",
    "#17BECF",
    "#BCBD22",
    "#636EFA",
    "#EF553B",
    "#00CC96",
    "#AB63FA",
    "#FFA15A",
    "#19D3F3",
    "#FF6692",
]

pio.templates["jbwere"] = go.layout.Template(
    layout=go.Layout(
        colorway=VIVID_COLOURWAY,
        font=dict(family="Arial, sans-serif", size=13, color="#243746"),
        title=dict(font=dict(family="Arial, sans-serif", size=20, color="#00205B")),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        xaxis=dict(gridcolor="#DDE6EB", linecolor="#5B91A4", zerolinecolor="#C7D6DE"),
        yaxis=dict(gridcolor="#DDE6EB", linecolor="#5B91A4", zerolinecolor="#C7D6DE"),
        legend=dict(bgcolor="rgba(255,255,255,0)", font=dict(size=13, color="#243746")),
    )
)
pio.templates.default = "plotly_white+jbwere"
px.defaults.color_discrete_sequence = VIVID_COLOURWAY


# ============================================================
# SECTION: CHART HELPERS
# ============================================================

def _person_label(inputs, key, fallback):
    name = str(inputs.get(key, "") or "").strip()
    return name if name else fallback


def _short_milestone_name(name):
    return name if len(name) <= 16 else name[:15].rstrip() + "…"


def _is_chinese_chart(inputs):
    language_value = str(inputs.get("ui_language", ""))
    return "中文" in language_value or "CN" in language_value.upper()


def _chart_text(inputs, en, zh):
    return zh if _is_chinese_chart(inputs) else en


CLIENT_BASE_LINE_COLOUR = "#945119"
DEBT_BALANCE_COLUMNS = (
    "non_deductible_debt_balance", "residential_property_loan_balance",
    "main_residence_loan_balance", "investment_deductible_debt_balance",
)
DEBT_OFFSET_COLUMNS = (
    "non_deductible_offset_balance", "deductible_offset_balance",
    "main_residence_offset_balance", "investment_deductible_offset_balance",
)


def net_debt_series(frame):
    return sum(frame.get(field, 0) for field in DEBT_BALANCE_COLUMNS) - sum(
        frame.get(field, 0) for field in DEBT_OFFSET_COLUMNS
    )


def client_base_metric(result, chart_kind):
    if chart_kind in {"histogram", "median_comparison"}:
        return float(result["summary_df"]["final_wealth"].median())
    if chart_kind == "success_rate":
        return float(result["success_rate"])
    frame = result["det_df"]
    if chart_kind == "cashflow":
        breakdown = build_cashflow_breakdown(frame, result["inputs"])
        values = sum(amounts for group, rows in breakdown.items() if group != "allocation" for _, amounts in rows)
    elif chart_kind == "adviser_cashflow":
        values = create_cashflow_chart(frame, result["inputs"], "").data[-1].y
    elif chart_kind == "net_debt":
        values = net_debt_series(frame)
    elif chart_kind == "percentile":
        frame, values = result["percentile_df"], result["percentile_df"]["p50"]
    elif chart_kind == "failure":
        frame, values = result["failure_prob_df"], result["failure_prob_df"]["failure_probability"]
    else:
        fields = {"wealth": "total_wealth", "spending": "spending", "tax": "total_tax_paid"}
        values = frame[fields[chart_kind]]
    return dict(zip(frame["financial_year_end"], values, strict=True))


def add_client_base_overlay(fig, result, chart_kind, label, years=None, *, reference_value=None):
    if result is None and reference_value is None:
        return
    metric = client_base_metric(result, chart_kind) if reference_value is None else reference_value
    line = dict(color=CLIENT_BASE_LINE_COLOUR, dash="dash", width=3)
    if chart_kind == "histogram":
        fig.add_vline(x=metric, line=line, name=label, showlegend=True)
    elif chart_kind in {"success_rate", "median_comparison"} or reference_value is not None:
        fig.update_layout(showlegend=True)
        fig.add_hline(y=metric, line=line, name=label, showlegend=True)
    else:
        matching_years = [year for year in years if year in metric]
        if matching_years:
            value_format = "%{y:.1%}" if chart_kind == "failure" else "$%{y:,.0f}"
            fig.add_trace(go.Scatter(
                name=label, x=matching_years, y=[metric[year] for year in matching_years],
                mode="markers" if len(matching_years) == 1 else "lines", line=line,
                marker=dict(color=CLIENT_BASE_LINE_COLOUR, size=9, symbol="diamond"),
                hovertemplate=f"{label}: {value_format}<extra></extra>",
            ))


def _style_primary_projection_chart(fig):
    """Apply the shared high-readability layout used by the three client charts."""
    fig.update_layout(
        font=dict(family="Arial, sans-serif", size=14, color="#243746"),
        title_font=dict(family="Arial, sans-serif", size=21, color="#102A43"),
        title_y=0.96,
        title_yanchor="top",
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.42,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(255,255,255,0)",
            font=dict(size=13, color="#243746"),
        ),
        margin=dict(t=130, b=165),
    )
    fig.update_xaxes(
        title_font=dict(size=16, color="#344A5E"),
        tickfont=dict(size=13, color="#526675"),
        title_standoff=18,
    )
    fig.update_yaxes(
        title_font=dict(size=16, color="#344A5E"),
        tickfont=dict(size=13, color="#526675"),
        title_standoff=16,
    )
    return fig


def _add_lifecycle_markers(fig, inputs, projection_years):
    start_fy_end = int(str(inputs["start_financial_year"]).replace("FY", ""))
    one_person_mode = str(inputs.get("household_mode", "Two People")) == "One Person"

    p1_label = _person_label(inputs, "person1_name", "P1")
    p2_label = _person_label(inputs, "person2_name", "P2")
    if not one_person_mode and _short_milestone_name(p1_label).casefold() == _short_milestone_name(p2_label).casefold():
        p1_label = f"P1 · {p1_label}"
        p2_label = f"P2 · {p2_label}"

    retirement_label = _chart_text(inputs, "Retirement", "退休")
    pension_start_label = _chart_text(inputs, "Pension Start", "退休金开始")

    raw_markers = [
        (start_fy_end + (inputs["person1_retirement_age"] - inputs["person1_current_age"]), p1_label, retirement_label),
        (start_fy_end + (inputs["person1_pension_start_age"] - inputs["person1_current_age"]), p1_label, pension_start_label),
    ]

    if not one_person_mode:
        raw_markers.extend([
            (start_fy_end + (inputs["person2_retirement_age"] - inputs["person2_current_age"]), p2_label, retirement_label),
            (start_fy_end + (inputs["person2_pension_start_age"] - inputs["person2_current_age"]), p2_label, pension_start_label),
        ])

    visible_years = set(projection_years)
    if 0 < len(visible_years) <= 5:
        years = sorted(visible_years)
        fig.update_xaxes(tickmode="array", tickvals=years, ticktext=[str(year) for year in years])
    year_groups = {}
    seen = set()
    for x_value, name, event in raw_markers:
        dedupe_key = (x_value, name, event)
        if x_value not in visible_years or dedupe_key in seen:
            continue
        seen.add(dedupe_key)
        year_groups.setdefault(x_value, []).append((name, event))

    # Keep every visible event on a separate line, even when years are adjacent.
    label_row = 0
    if year_groups:
        fig.update_layout(margin_t=max(fig.layout.margin.t or 0, 130))
        first_year, last_year = min(visible_years), max(visible_years)
    for x_value, labels in sorted(year_groups.items()):
        anchor = "center"
        if first_year != last_year:
            offset = (x_value - first_year) / (last_year - first_year)
            if offset < 0.2:
                anchor = "left"
            elif offset > 0.8:
                anchor = "right"
        fig.add_vline(
            x=x_value,
            line_dash="dot",
            line_width=1,
            line_color="rgba(82,102,117,0.38)",
        )
        for name, event in labels:
            display_name = _short_milestone_name(name)
            fig.add_annotation(
                x=x_value,
                y=1,
                yshift=12 + label_row * 18,
                xref="x",
                yref="paper",
                text=f"{escape(display_name)} {event}",
                hovertext=f"{escape(name)} {event}" if display_name != name else None,
                showarrow=False,
                xanchor=anchor,
                align="center",
                bgcolor="rgba(255,255,255,0)",
                borderwidth=0,
                borderpad=0,
                font=dict(size=11, color="#526675"),
            )
            label_row += 1

    return fig


def _format_currency_axis(fig, axis_name="y"):
    if axis_name == "y":
        fig.update_yaxes(tickprefix="$", separatethousands=True)
    elif axis_name == "x":
        fig.update_xaxes(tickprefix="$", separatethousands=True)
    return fig


# ============================================================
# SECTION: CORE COMPARISON CHARTS
# ============================================================

def create_deterministic_wealth_chart_comparison(det_scenarios_df, inputs):
    fig = px.line(
        det_scenarios_df,
        x="financial_year_end",
        y="total_wealth",
        color="scenario",
        title=_chart_text(inputs, "Deterministic Total Wealth Projection", "确定性总财富预测"),
    )

    fig = _add_lifecycle_markers(fig, inputs, det_scenarios_df["financial_year_end"])

    fig.update_layout(
        xaxis_title=_chart_text(inputs, "Financial Year", "财政年度"),
        yaxis_title=_chart_text(inputs, "Total Wealth", "总财富"),
        hovermode="x unified",
    )

    for trace in fig.data:
        trace.hovertemplate = (
            "Financial Year: %{x}FY<br>"
            + "Total Wealth: $%{y:,.0f}<br>"
            + "Scenario: %{fullData.name}<extra></extra>"
        )

    return _format_currency_axis(fig, "y")


def create_deterministic_what_if_chart(comparison_df, inputs, title_text, composition_df=None):
    """Show plan paths over an optional stacked view of adjusted-plan assets."""
    plan_names = list(dict.fromkeys(comparison_df["plan"].tolist()))
    if len(plan_names) != 2:
        raise ValueError("Deterministic what-if chart requires exactly two plans")

    fig = go.Figure()

    if composition_df is not None and not composition_df.empty:
        years = composition_df["financial_year_end"]

        def values(column):
            if column in composition_df.columns:
                return composition_df[column].fillna(0.0).astype(float)
            return years * 0.0

        investment_property_equity = values("residential_property_net_equity")
        home_equity = values("main_residence_net_equity")
        property_equity_label = _chart_text(inputs, "Home equity", "自住房净值")
        if investment_property_equity.abs().sum() > 0.01:
            property_equity_label = (
                _chart_text(inputs, "Property equity", "物业净值")
                if home_equity.abs().sum() > 0.01
                else _chart_text(inputs, "Investment property equity", "投资物业净值")
            )

        components = [
            (
                _chart_text(inputs, "Super", "养老金"),
                values("ending_total_super_balance"),
                "#4C78A8",
            ),
            (
                _chart_text(inputs, "Investments & cash", "投资与现金"),
                values("ending_non_super_balance")
                + values("ending_cash_reserve_balance")
                + values("ending_discretionary_trust_balance")
                + values("non_deductible_offset_balance")
                + values("deductible_offset_balance")
                + values("main_residence_offset_balance")
                + values("investment_deductible_offset_balance"),
                "#59A14F",
            ),
            (
                property_equity_label,
                investment_property_equity + home_equity,
                "#F2CF5B",
            ),
            (
                _chart_text(inputs, "Other debt", "其他债务"),
                -(values("non_deductible_debt_balance") + values("investment_deductible_debt_balance")),
                "#E45756",
            ),
        ]
        for label, component_values, colour in components:
            if component_values.abs().sum() > 0.01:
                fig.add_trace(go.Bar(
                    x=years,
                    y=component_values,
                    name=label,
                    marker=dict(color=colour, line=dict(color="#FFFFFF", width=0.4)),
                    opacity=0.78,
                    hovertemplate=(
                        f"{_chart_text(inputs, 'Financial Year', '财政年度')}: %{{x}}FY<br>"
                        f"{label}: $%{{y:,.0f}}<extra></extra>"
                    ),
                ))
    styles = [
        dict(color="#526675", width=3, dash="dash"),
        dict(color="#007F86", width=4, dash="solid"),
    ]
    for index, plan_name in enumerate(plan_names):
        path = comparison_df[comparison_df["plan"] == plan_name]
        fig.add_trace(go.Scatter(
            x=path["financial_year_end"],
            y=path["total_wealth"],
            mode="markers" if len(path) == 1 else "lines",
            name=plan_name,
            line=styles[index],
            hovertemplate=(
                f"{_chart_text(inputs, 'Financial Year', '财政年度')}: %{{x}}FY<br>"
                f"{plan_name}: $%{{y:,.0f}}<extra></extra>"
            ),
        ))

    fig = _add_lifecycle_markers(fig, inputs, comparison_df["financial_year_end"])
    fig.update_layout(
        title=title_text,
        xaxis_title=_chart_text(inputs, "Financial Year", "财政年度"),
        yaxis_title=_chart_text(inputs, "Total Wealth", "总财富"),
        hovermode="x unified",
        barmode="relative",
    )
    fig = _style_primary_projection_chart(fig)
    return _format_currency_axis(fig, "y")


# ============================================================
# SECTION: MONTE CARLO CHARTS
# ============================================================

def create_percentile_paths_chart(percentile_df, inputs, title_text):
    fig = go.Figure()
    single_year = len(percentile_df) == 1
    mode = "markers" if single_year else "lines"

    fig.add_trace(
        go.Scatter(
            x=percentile_df["financial_year_end"],
            y=percentile_df["p10"],
            mode=mode,
            name="P10",
            line=dict(color="rgba(31, 119, 180, 0.25)", width=1),
            marker=dict(color="#527AA3", size=8),
            hovertemplate="Financial Year: %{x}FY<br>P10: $%{y:,.0f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=percentile_df["financial_year_end"],
            y=percentile_df["p90"],
            mode=mode,
            name="P90" if single_year else "P10-P90 range",
            line=dict(color="rgba(31, 119, 180, 0.25)", width=1),
            marker=dict(color="#527AA3", size=8),
            fill=None if single_year else "tonexty",
            fillcolor="rgba(31, 119, 180, 0.18)",
            hovertemplate="Financial Year: %{x}FY<br>P90: $%{y:,.0f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=percentile_df["financial_year_end"],
            y=percentile_df["p50"],
            mode=mode,
            name="P50 median",
            line=dict(color="#007F86", width=4),
            marker=dict(color="#007F86", size=10),
            hovertemplate="Financial Year: %{x}FY<br>P50: $%{y:,.0f}<extra></extra>",
        )
    )

    fig = _add_lifecycle_markers(fig, inputs, percentile_df["financial_year_end"])

    fig.update_layout(
        title=title_text,
        xaxis_title=_chart_text(inputs, "Financial Year", "财政年度"),
        yaxis_title=_chart_text(inputs, "Total Wealth", "总财富"),
        hovermode="x unified",
    )

    fig = _style_primary_projection_chart(fig)
    return _format_currency_axis(fig, "y")


def build_cashflow_breakdown(det_df, inputs):
    """Signed cash movements using the household cash solver's accounting boundary."""
    years = det_df["financial_year_end"]

    def raw_values(column):
        if column in det_df.columns:
            return det_df[column].fillna(0.0).astype(float)
        return years * 0.0

    def row(en, zh, amounts):
        return (_chart_text(inputs, en, zh), amounts)

    p1 = raw_values("person1_gross_income")
    gross = raw_values("household_gross_income")
    rent = raw_values("residential_property_net_cashflow")
    trust = raw_values("discretionary_trust_net_income")
    salary_tax = raw_values("person1_salary_tax_total") + raw_values("person2_salary_tax_total")
    div293 = raw_values("total_division_293_tax")
    cgt_topup = raw_values("total_cgt_minimum_tax")
    trustee_tax = raw_values("total_discretionary_trust_minimum_tax")
    # Cash-basis adjustment used by the solver, before any investment-account tax.
    cash_tax = gross + rent + trust - raw_values("household_net_income")
    adjustment = cash_tax - salary_tax - div293 - cgt_topup - trustee_tax
    return {
        "employment": [
            row("Person 1 gross pay", "人物 1 税前工资", p1),
            row("Person 2 gross pay", "人物 2 税前工资", gross - p1),
        ],
        "investment": [
            row("Net rental cash inflow", "租赁净流入", rent.clip(lower=0)),
            row("Trust income", "信托收入", trust),
            row("Minimum pension drawdowns", "最低养老金提取", raw_values("total_minimum_pension_drawdown")),
            row("Cash reserve and offset withdrawals", "现金储备及抵消账户提取", raw_values("cash_reserve_withdrawal")),
            row("Non-Super withdrawals", "非 Super 投资提取", raw_values("non_super_withdrawal")),
            row("Extra Super withdrawals", "额外 Super 提取", raw_values("total_extra_super_withdrawal")),
            row("Net property sale proceeds", "物业出售净款", raw_values("residential_property_sale_proceeds")),
        ],
        "spending": [
            row("Living expenses", "生活支出", -raw_values("spending") + raw_values("one_off_spending")),
            row("Large one-off expenses", "一次性大额支出", -raw_values("one_off_spending")),
            row("Net rental cash deficit", "租赁现金缺口", rent.clip(upper=0)),
            row("Scheduled home loan payment", "自住房贷款计划还款", -raw_values("main_residence_scheduled_loan_payment")),
            row("Scheduled rental loan principal", "出租物业贷款计划偿还本金", -raw_values("residential_property_scheduled_principal")),
            row("Non-deductible loan interest and scheduled principal", "非抵税贷款利息及计划偿还本金",
                -raw_values("non_deductible_debt_interest") - raw_values("non_deductible_scheduled_principal")),
            row("Scheduled deductible investment loan payment", "抵税投资贷款计划还款", -raw_values("investment_deductible_scheduled_loan_payment")),
        ],
        "tax": [
            row("Employment tax and Medicare levy", "工资税及 Medicare Levy", -salary_tax),
            row("Division 293 tax", "Division 293 税", -div293),
            row("CGT minimum-tax top-up", "CGT 最低税补缴", -cgt_topup),
            row("Trustee minimum tax", "受托人最低税", -trustee_tax),
            row("Property and trust personal tax adjustment", "物业及信托个人税调整", -adjustment),
        ],
        "allocation": [
            row("Personal Super contributions", "个人 Super 缴款", -raw_values("total_cash_contributions")),
            row("Non-Super investments", "非 Super 投资配置", -raw_values("surplus_cash_to_non_super")),
            row("Cash reserve top-up", "现金储备补充", -raw_values("cash_reserve_top_up")),
            row("Offset deposits", "抵消账户存款", -sum(raw_values(key) for key in (
                "non_deductible_offset_contribution", "deductible_offset_contribution",
                "main_residence_offset_contribution", "investment_deductible_offset_contribution",
            ))),
            row("Extra principal repayments", "额外偿还本金", -sum(raw_values(key) for key in (
                "non_deductible_principal_repayment", "deductible_principal_repayment",
                "main_residence_extra_principal_repayment", "investment_deductible_principal_repayment",
            ))),
        ],
    }


def cashflow_asset_funding_need(det_df, breakdown):
    """Cash needed before withdrawals and property sales cover the year's bills."""
    cashflow = sum(values for group in ("employment", "investment", "spending", "tax")
                   for _, values in breakdown[group])
    for column in ("cash_reserve_withdrawal", "non_super_withdrawal", "total_minimum_pension_drawdown",
                   "total_extra_super_withdrawal", "residential_property_sale_proceeds"):
        if column in det_df:
            cashflow -= det_df[column].fillna(0)
    return (-cashflow).clip(lower=0)


def create_income_spending_cashflow_chart(det_df, inputs, title_text, *, breakdown=None, round_amounts=False):
    """Show household cash flow before allocations, including funding withdrawals."""
    years = det_df["financial_year_end"]
    if breakdown is None:
        breakdown = build_cashflow_breakdown(det_df, inputs)
    work_income, investment_income, spending, taxation = (
        sum(amounts for _, amounts in breakdown[group])
        for group in ("employment", "investment", "spending", "tax")
    )
    net_cashflow = work_income + investment_income + spending + taxation

    work_label = _chart_text(inputs, "Employment income", "工作收入")
    investment_label = _chart_text(inputs, "Investment income & withdrawals", "投资收入与提取")
    spending_label = _chart_text(inputs, "Spending", "支出")
    tax_label = _chart_text(inputs, "Taxation", "税款")
    net_label = _chart_text(inputs, "Net cash flow before allocation", "配置前净现金流")
    need = cashflow_asset_funding_need(det_df, breakdown)
    unfunded = det_df.get("unmet_shortfall", years * 0).fillna(0)

    def hover_amount(value):
        if round_amounts:
            rounded = round_aud_to_ten_thousand(value)
            if rounded == 0 and value > 0:
                return _chart_text(inputs, "under $10,000", "不足 $10,000")
            value = rounded
        return f"${value:,.0f}" if value >= 0.5 or value == 0 else _chart_text(inputs, "under $1", "不足 $1")

    funding_label = _chart_text(inputs, "Needed from assets or other funding", "需从资产或其他来源补足")
    gap_label = _chart_text(inputs, "Bills still unpaid", "仍付不起的开支")
    funding_text = [
        f"<b>{funding_label}: {hover_amount(amount)}</b>"
        + (f"<br>{gap_label}: {hover_amount(gap)}" if gap >= 0.005 else "")
        for amount, gap in zip(need, unfunded)
    ]
    fig = go.Figure([
        go.Bar(
            x=years,
            y=work_income,
            name=work_label,
            marker=dict(color="#4C78A8"),
            text=funding_text,
            textposition="none",
            hovertemplate=f"%{{text}}<br>{work_label}: $%{{y:,.0f}}<extra></extra>",
        ),
        go.Bar(
            x=years,
            y=investment_income,
            name=investment_label,
            marker=dict(color="#76B7B2"),
            hovertemplate=f"%{{x}}FY<br>{investment_label}: $%{{y:,.0f}}<extra></extra>",
        ),
        go.Bar(
            x=years,
            y=spending,
            name=spending_label,
            marker=dict(color="#F28E2B"),
            hovertemplate=f"%{{x}}FY<br>{spending_label}: %{{y:$,.0f}}<extra></extra>",
        ),
        go.Bar(
            x=years,
            y=taxation,
            name=tax_label,
            marker=dict(color="#E15759"),
            hovertemplate=f"%{{x}}FY<br>{tax_label}: %{{y:$,.0f}}<extra></extra>",
        ),
        go.Scatter(
            x=years,
            y=net_cashflow,
            mode="lines+markers",
            name=net_label,
            line=dict(color="#007F86", width=4),
            marker=dict(size=7, color="#FFFFFF", line=dict(color="#007F86", width=2)),
            hovertemplate=f"%{{x}}FY<br>{net_label}: $%{{y:,.0f}}<extra></extra>",
        ),
    ])
    fig = _add_lifecycle_markers(fig, inputs, det_df["financial_year_end"])
    fig.add_hline(y=0, line_color="#182A3A", line_width=1)
    fig.update_layout(
        title=title_text,
        barmode="relative",
        xaxis_title=_chart_text(inputs, "Financial Year", "财政年度"),
        yaxis_title=_chart_text(inputs, "Annual cash flow", "年度现金流"),
        hovermode="x unified",
    )
    fig = _style_primary_projection_chart(fig)
    return _format_currency_axis(fig, "y")


def create_failure_probability_chart(failure_prob_df, inputs, title_text):
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=failure_prob_df["financial_year_end"],
            y=failure_prob_df["failure_probability"],
            mode="lines",
            name="Failure Probability",
            line=dict(color="#D62728", width=4),
            hovertemplate="Financial Year: %{x}FY<br>Failure Probability: %{y:.1%}<extra></extra>",
        )
    )

    fig = _add_lifecycle_markers(fig, inputs, failure_prob_df["financial_year_end"])

    fig.update_layout(
        title=title_text,
        xaxis_title=_chart_text(inputs, "Financial Year", "财政年度"),
        yaxis_title=_chart_text(inputs, "Failure Probability", "资金耗尽概率"),
        hovermode="x unified",
    )
    fig.update_yaxes(tickformat=".0%")
    return fig


# ============================================================
# SECTION: TAX AND CASHFLOW CHARTS
# ============================================================

def create_tax_breakdown_chart(det_df, inputs, title_text):
    one_person_mode = str(inputs.get("household_mode", "Two People")) == "One Person"

    tax_columns = [
        "person1_income_tax",
        "person1_medicare_levy",
        "person1_income_tax_on_non_super_earnings",
        "person1_medicare_levy_on_non_super_earnings",
        "person1_division_293_tax",
        "person1_super_contributions_tax",
        "person1_total_super_earnings_tax",
        "total_cgt_minimum_tax",
        "total_discretionary_trust_minimum_tax",
    ]

    if not one_person_mode:
        tax_columns.extend([
            "person2_income_tax",
            "person2_medicare_levy",
            "person2_income_tax_on_non_super_earnings",
            "person2_medicare_levy_on_non_super_earnings",
            "person2_division_293_tax",
            "person2_super_contributions_tax",
            "person2_total_super_earnings_tax",
        ])

    pretty_names = {
        "person1_income_tax": "P1 Salary Income Tax",
        "person1_medicare_levy": "P1 Salary Medicare Levy",
        "person1_income_tax_on_non_super_earnings": "P1 Non-Super Income Tax",
        "person1_medicare_levy_on_non_super_earnings": "P1 Non-Super Medicare Levy",
        "person2_income_tax": "P2 Salary Income Tax",
        "person2_medicare_levy": "P2 Salary Medicare Levy",
        "person2_income_tax_on_non_super_earnings": "P2 Non-Super Income Tax",
        "person2_medicare_levy_on_non_super_earnings": "P2 Non-Super Medicare Levy",
        "person1_division_293_tax": "P1 Division 293 Tax",
        "person2_division_293_tax": "P2 Division 293 Tax",
        "person1_super_contributions_tax": "P1 Super Contributions Tax",
        "person2_super_contributions_tax": "P2 Super Contributions Tax",
        "person1_total_super_earnings_tax": "P1 Super Earnings Tax",
        "person2_total_super_earnings_tax": "P2 Super Earnings Tax",
        "total_cgt_minimum_tax": "CGT Minimum-Tax Top-Up",
        "total_discretionary_trust_minimum_tax": "Trustee Minimum Tax (Draft)",
    }

    available_columns = [col for col in tax_columns if col in det_df.columns]
    if not available_columns:
        return go.Figure()

    fig = go.Figure()

    for col in available_columns:
        colour = VIVID_COLOURWAY[len(fig.data) % len(VIVID_COLOURWAY)]
        fig.add_trace(
            go.Bar(
                x=det_df["financial_year_end"],
                y=det_df[col],
                name=pretty_names.get(col, col),
                marker=dict(color=colour, line=dict(color="#FFFFFF", width=0.6)),
                hovertemplate="Financial Year: %{x}FY<br>"
                + f"{pretty_names.get(col, col)}: "
                + "$%{y:,.0f}<extra></extra>",
            )
        )

    fig = _add_lifecycle_markers(fig, inputs, det_df["financial_year_end"])

    fig.update_layout(
        title=title_text,
        barmode="stack",
        xaxis_title=_chart_text(inputs, "Financial Year", "财政年度"),
        yaxis_title=_chart_text(inputs, "Annual Tax", "年度税款"),
        hovermode="x unified",
    )

    return _format_currency_axis(fig, "y")


def create_income_vs_spending_chart(det_df, inputs, title_text):
    fig = go.Figure()
    one_person_mode = str(inputs.get("household_mode", "Two People")) == "One Person"

    series = [
        ("person1_gross_income", "P1 Gross Income"),
        ("person1_net_income", "P1 Net Income"),
        ("taxable_non_super_earnings_p1", "P1 Taxable Non-Super Income Return"),
        ("person1_min_pension_drawdown", "P1 Minimum Pension Drawdown"),
        ("spending", "Household Spending"),
        ("surplus_cash_to_non_super", "Surplus Cash to Non-Super"),
    ]

    if not one_person_mode:
        series[2:2] = [
            ("person2_gross_income", "P2 Gross Income"),
            ("person2_net_income", "P2 Net Income"),
        ]
        series.extend([
            ("taxable_non_super_earnings_p2", "P2 Taxable Non-Super Income Return"),
            ("person2_min_pension_drawdown", "P2 Minimum Pension Drawdown"),
        ])

    for column, label in series:
        if column in det_df.columns:
            colour = VIVID_COLOURWAY[len(fig.data) % len(VIVID_COLOURWAY)]
            fig.add_trace(
                go.Scatter(
                    x=det_df["financial_year_end"],
                    y=det_df[column],
                    mode="lines",
                    name=label,
                    line=dict(color=colour, width=3),
                    hovertemplate=f"Financial Year: %{{x}}FY<br>{label}: $%{{y:,.0f}}<extra></extra>",
                )
            )

    fig = _add_lifecycle_markers(fig, inputs, det_df["financial_year_end"])

    fig.update_layout(
        title=title_text,
        xaxis_title=_chart_text(inputs, "Financial Year", "财政年度"),
        yaxis_title=_chart_text(inputs, "Annual Amount", "年度金额"),
        hovermode="x unified",
    )

    return _format_currency_axis(fig, "y")


def create_cashflow_chart(det_df, inputs, title_text):
    years = det_df["financial_year_end"]

    def values(column):
        if column in det_df.columns:
            return det_df[column].fillna(0.0).astype(float)
        return years * 0.0

    inflows = [
        ("household_net_income", "Net Household Income", "家庭税后净收入", "#1F77B4"),
        ("total_minimum_pension_drawdown", "Minimum Pension Drawdown", "最低退休金提取", "#2CA02C"),
        ("cash_reserve_withdrawal", "Cash Reserve", "现金储备提取", "#00CC96"),
        ("non_super_withdrawal", "Non-Super Withdrawal", "非养老金资产提取", "#17BECF"),
        ("total_extra_super_withdrawal", "Extra Super Withdrawal", "额外养老金提取", "#9467BD"),
        ("residential_property_sale_proceeds", "Property Sale Proceeds", "物业出售所得", "#FFA15A"),
    ]
    outflows = [
        ("spending", "Household Spending", "家庭支出", "#D62728"),
        ("total_cash_contributions", "Cash Contributions", "现金缴款", "#FF7F0E"),
        ("non_deductible_debt_interest", "Non-deductible Interest", "不可抵扣债务利息", "#B22222"),
        ("non_deductible_principal_repayment", "Non-deductible Principal", "不可抵扣债务本金偿还", "#E45756"),
        ("deductible_principal_repayment", "Deductible Principal", "可抵扣债务本金偿还", "#F58518"),
        ("non_deductible_offset_contribution", "Non-deductible Offset", "不可抵扣 Offset 存入", "#7A5195"),
        ("deductible_offset_contribution", "Deductible Offset", "可抵扣债务 Offset 存入", "#BC5090"),
        ("cash_reserve_top_up", "Cash Reserve Top-up", "现金储备补充", "#4C78A8"),
        ("surplus_cash_to_non_super", "Non-Super Investment", "非养老金投资", "#59A14F"),
        ("non_super_tax_paid", "Non-Super Tax", "非养老金投资税", "#8C564B"),
        ("total_super_withdrawal_cgt_tax", "Super Withdrawal CGT", "养老金提取资本利得税", "#E377C2"),
    ]

    fig = go.Figure()
    total_inflow = values("household_net_income") * 0.0
    total_outflow = values("household_net_income") * 0.0

    for column, english_label, chinese_label, colour in inflows:
        series_values = values(column).clip(lower=0.0)
        total_inflow = total_inflow + series_values
        if series_values.abs().sum() > 0.01:
            label = _chart_text(inputs, english_label, chinese_label)
            fig.add_trace(go.Bar(
                x=years,
                y=series_values,
                name=label,
                marker=dict(color=colour, line=dict(color="#FFFFFF", width=0.7)),
                hovertemplate=f"{_chart_text(inputs, 'Financial Year', '财政年度')}: %{{x}}FY<br>{label}: $%{{y:,.0f}}<extra></extra>",
            ))

    for column, english_label, chinese_label, colour in outflows:
        series_values = values(column).clip(lower=0.0)
        total_outflow = total_outflow + series_values
        if series_values.abs().sum() > 0.01:
            label = _chart_text(inputs, english_label, chinese_label)
            fig.add_trace(go.Bar(
                x=years,
                y=-series_values,
                name=label,
                marker=dict(color=colour, line=dict(color="#FFFFFF", width=0.7)),
                hovertemplate=f"{_chart_text(inputs, 'Financial Year', '财政年度')}: %{{x}}FY<br>{label}: $%{{customdata:,.0f}}<extra></extra>",
                customdata=series_values,
            ))

    net_cashflow = total_inflow - total_outflow
    net_label = _chart_text(inputs, "Net Cash Flow", "净现金流")
    fig.add_trace(go.Scatter(
        x=years,
        y=net_cashflow,
        mode="lines+markers",
        name=net_label,
        line=dict(color="#111111", width=4),
        marker=dict(color="#FFFFFF", line=dict(color="#111111", width=2), size=7),
        hovertemplate=f"{_chart_text(inputs, 'Financial Year', '财政年度')}: %{{x}}FY<br>{net_label}: $%{{y:,.0f}}<extra></extra>",
    ))

    fig = _add_lifecycle_markers(fig, inputs, det_df["financial_year_end"])
    fig.add_hline(y=0, line_color="#182A3A", line_width=1.2)
    fig.update_layout(
        title=title_text,
        barmode="relative",
        xaxis_title=_chart_text(inputs, "Financial Year", "财政年度"),
        yaxis_title=_chart_text(inputs, "Annual Cash Flow", "年度现金流"),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.30, xanchor="left", x=0),
        margin=dict(t=170),
    )
    return _format_currency_axis(fig, "y")


def create_total_tax_paid_chart(det_df, inputs, title_text):
    if "total_tax_paid" not in det_df.columns:
        return go.Figure()

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=det_df["financial_year_end"],
            y=det_df["total_tax_paid"],
            mode="lines",
            name="Total Tax Paid",
            hovertemplate="Financial Year: %{x}FY<br>Total Tax Paid: $%{y:,.0f}<extra></extra>",
        )
    )

    fig = _add_lifecycle_markers(fig, inputs, det_df["financial_year_end"])

    fig.update_layout(
        title=title_text,
        xaxis_title=_chart_text(inputs, "Financial Year", "财政年度"),
        yaxis_title=_chart_text(inputs, "Annual Tax", "年度税款"),
        hovermode="x unified",
    )

    return _format_currency_axis(fig, "y")


# ============================================================
# SECTION: HISTOGRAM
# ============================================================

def create_histogram(
    summary_df,
    show_p10=True,
    show_p50=True,
    show_p90=True,
    title_text="Distribution of Final Wealth",
):
    if summary_df is None or summary_df.empty:
        return px.histogram(title=title_text)

    fig = px.histogram(
        summary_df,
        x="final_wealth",
        nbins=50,
        title=title_text,
    )

    p10 = summary_df["final_wealth"].quantile(0.10)
    p50 = summary_df["final_wealth"].quantile(0.50)
    p90 = summary_df["final_wealth"].quantile(0.90)

    if show_p10:
        fig.add_vline(
            x=p10,
            line_dash="dot",
            annotation_text="P10",
            annotation_position="top",
        )

    if show_p50:
        fig.add_vline(
            x=p50,
            line_dash="dash",
            annotation_text="Median",
            annotation_position="top",
        )

    if show_p90:
        fig.add_vline(
            x=p90,
            line_dash="dot",
            annotation_text="P90",
            annotation_position="top",
        )

    fig.update_layout(
        xaxis_title="Final Wealth",
        yaxis_title="Frequency",
    )

    fig.update_traces(
        hovertemplate="Final Wealth: $%{x:,.0f}<br>Count: %{y}<extra></extra>"
    )

    fig.update_xaxes(tickprefix="$", separatethousands=True)

    return fig


# ============================================================
# SECTION: COMPARISON SUMMARY CHARTS
# ============================================================

def create_success_rate_comparison_chart(comparison_df):
    fig = px.bar(
        comparison_df,
        x="scenario",
        y="success_rate",
        title="Success Rate by Scenario",
        text="success_rate_label" if "success_rate_label" in comparison_df.columns else None,
    )

    fig.update_layout(
        xaxis_title="Scenario",
        yaxis_title="Success Rate",
    )
    fig.update_yaxes(tickformat=".0%")

    fig.update_traces(
        hovertemplate="Scenario: %{x}<br>Success Rate: %{y:.1%}<extra></extra>"
    )

    return fig


def create_median_wealth_comparison_chart(comparison_df):
    fig = px.bar(
        comparison_df,
        x="scenario",
        y="median_final_wealth",
        title="Median Final Wealth by Scenario",
        text="median_final_wealth_label" if "median_final_wealth_label" in comparison_df.columns else None,
    )

    fig.update_layout(
        xaxis_title="Scenario",
        yaxis_title="Median Final Wealth",
    )

    fig.update_traces(
        hovertemplate="Scenario: %{x}<br>Median Final Wealth: $%{y:,.0f}<extra></extra>"
    )

    fig.update_yaxes(tickprefix="$", separatethousands=True)

    return fig
