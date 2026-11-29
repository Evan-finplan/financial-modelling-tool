
import copy
import io
import math
import re
from datetime import datetime
from html import escape

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from client_archive import MAX_ARCHIVE_BYTES, decode_client_archive, encode_client_archive

from debt_analysis import (
    DEBT_STRATEGY_PROFILES,
    apply_debt_strategy_profile,
    build_debt_strategy_comparison_df,
)
from charts import (
    DEBT_BALANCE_COLUMNS,
    DEBT_OFFSET_COLUMNS,
    add_client_base_overlay,
    build_cashflow_breakdown,
    create_deterministic_what_if_chart,
    create_deterministic_wealth_chart_comparison,
    create_failure_probability_chart,
    create_histogram,
    create_income_spending_cashflow_chart,
    create_income_vs_spending_chart,
    create_median_wealth_comparison_chart,
    create_percentile_paths_chart,
    create_success_rate_comparison_chart,
    create_tax_breakdown_chart,
    create_total_tax_paid_chart,
    net_debt_series,
    round_currency_hover,
)

# Streamlit Cloud can briefly reload app.py before charts.py during a deploy.
# Keep the app available during that window; the chart appears automatically
# once the updated charts module is loaded on the next rerun.
try:
    from charts import create_cashflow_chart
except ImportError:
    create_cashflow_chart = None
from model import (
    MAX_MODEL_AGE,
    MAX_PROJECTION_YEARS,
    MIN_MODEL_AGE,
    apply_preset_to_inputs,
    build_failure_probability_by_age,
    build_percentile_table,
    generate_input_warnings,
    generate_output_warnings,
    get_assumption_presets,
    normalise_contribution_events,
    normalise_large_expenses,
    run_deterministic_projection,
    run_monte_carlo,
    validate_inputs,
)
from module_config import MODULE_DEFAULTS, MODULE_LABELS, active_module_names, apply_module_scope
from pdf_report import CHART_LABELS, PDF_CHART_KEYS, build_bilingual_report_snapshot
from results_story import (
    RETURN_RATE_GROUPS,
    adjustable_retirement_ages,
    build_deterministic_what_if_frame,
    build_deterministic_what_if_inputs,
    cashflow_change_drivers,
    percentile_explanation_points,
    results_match_run,
    round_aud_to_ten_thousand,
    summarise_deterministic_what_if,
)
from strategy_analysis import (
    STRATEGY_PROFILES,
    apply_strategy_profile,
    build_assumption_change_df,
    build_strategy_comparison_df,
)
from upload_security import WorkbookUploadError, validate_xlsx_upload


# ============================================================
# SECTION: UI LANGUAGE HELPERS
# ============================================================

LANGUAGE_EN = "🇬🇧 English"
LANGUAGE_CN = "🇨🇳 中文"


def is_cn():
    return st.session_state.get("ui_language", LANGUAGE_EN) == LANGUAGE_CN


def t(en, zh):
    return zh if is_cn() else en


def inject_jbwere_styles():
    st.markdown(
        """
        <style>
        :root {
            --jbw-navy: #00205B;
            --jbw-deep-navy: #00163F;
            --jbw-blue: #34657F;
            --jbw-sky: #DDEEF4;
            --jbw-mist: #F4F8FA;
            --jbw-ink: #182A3A;
            --jbw-muted: #53697A;
            --jbw-grid: #C7D6DE;
        }

        html, body,
        [data-testid="stAppViewContainer"],
        [data-testid="stSidebar"] {
            font-family: Arial, "Microsoft YaHei", "PingFang SC", sans-serif;
        }

        /* Keep Streamlit's icon ligatures on their own font. Applying Arial to
           every st-* class turns icon names into visible text and can make
           uploader controls overlap. */
        [data-testid="stIconMaterial"],
        .material-symbols-rounded,
        .material-symbols-outlined,
        .material-icons {
            font-family: "Material Symbols Rounded", "Material Symbols Outlined", "Material Icons" !important;
            font-weight: normal !important;
            font-style: normal !important;
            letter-spacing: normal !important;
            text-transform: none !important;
            white-space: nowrap !important;
            word-wrap: normal !important;
            direction: ltr !important;
            -webkit-font-feature-settings: "liga" !important;
            -webkit-font-smoothing: antialiased !important;
            font-feature-settings: "liga" !important;
        }

        p, li, label, input, textarea, button,
        [data-testid="stCaptionContainer"],
        [data-testid="stMarkdownContainer"] {
            font-size: 12px;
        }

        [data-testid="stAppViewContainer"] {
            background: #FFFFFF;
            color: var(--jbw-ink);
            border-top: 7px solid var(--jbw-navy);
        }

        [data-testid="stSidebar"] {
            background: var(--jbw-mist);
            border-right: 1px solid var(--jbw-grid);
            min-width: 480px;
            max-width: 480px;
        }

        [data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
            gap: 0.55rem;
        }

        [data-testid="stSidebar"] hr {
            margin: 0.35rem 0;
        }

        .compact-app-header {
            margin: 0.1rem 0 0.7rem;
        }

        .compact-app-header h1 {
            border: 0;
            font-size: clamp(1.65rem, 3vw, 2.35rem);
            margin: 0;
            padding: 0;
        }

        .compact-app-header p {
            color: var(--jbw-muted);
            margin: 0.25rem 0 0;
        }

        .st-key-input_stage_cards [data-testid="stColumn"] > [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"] {
            flex: 1;
        }

        .st-key-input_stage_cards [data-testid="stButton"],
        .st-key-input_stage_cards button {
            height: 100%;
        }

        .st-key-input_stage_cards button {
            min-height: 6.9rem !important;
            border-radius: 10px !important;
            padding: 0.9rem 1rem;
            white-space: pre-line;
            align-items: flex-start;
            justify-content: flex-start;
            text-align: left;
            border: 1px solid #CFDCE3;
            box-shadow: 0 4px 14px rgba(0, 32, 91, 0.06);
            transition: transform 120ms ease, box-shadow 120ms ease, border-color 120ms ease;
        }

        .st-key-input_stage_cards button p {
            font-size: 12px;
            line-height: 1.5;
            font-weight: 400;
            letter-spacing: 0;
            text-align: left !important;
            width: 100%;
            margin: 0;
        }

        .st-key-input_stage_cards button > div,
        .st-key-input_stage_cards button span,
        .st-key-input_stage_cards button [data-testid="stMarkdownContainer"] {
            width: 100%;
        }

        .st-key-input_stage_cards button p > strong:first-child {
            display: inline-block;
            margin-bottom: 0.2rem;
            font-size: 16px;
            line-height: 1.2;
            font-weight: 650;
            letter-spacing: -0.015em;
        }

        .st-key-input_stage_cards button p > strong:last-child:not(:first-child) {
            display: inline-block;
            margin-top: 0.1rem;
            font-size: 13px;
            line-height: 1.25;
            font-weight: 650;
            letter-spacing: -0.005em;
        }

        .st-key-input_stage_cards button:hover {
            transform: translateY(-1px);
            border-color: var(--jbw-blue);
            box-shadow: 0 7px 18px rgba(0, 32, 91, 0.10);
        }

        .st-key-input_stage_cards button[kind="secondary"] {
            background: #FFFFFF !important;
            color: var(--jbw-ink) !important;
        }

        .st-key-input_stage_cards button[kind="primary"] {
            background: linear-gradient(145deg, var(--jbw-navy), #123B73) !important;
            border-color: var(--jbw-navy) !important;
        }

        .st-key-sidebar_input_editor [data-testid="stForm"]
        [data-testid="stHorizontalBlock"] [data-testid="stColumn"]
        label[data-testid="stWidgetLabel"] {
            min-height: 2.55rem;
            display: flex;
            align-items: flex-end;
        }

        .st-key-sidebar_input_editor [data-testid="stForm"]
        [data-testid="stHorizontalBlock"] [data-testid="stColumn"]
        label[data-testid="stWidgetLabel"] p {
            line-height: 1.25;
        }

        .st-key-sidebar_input_editor [data-testid="stForm"]
        [data-testid="stVerticalBlock"] {
            gap: 0.7rem;
        }

        .st-key-sidebar_input_editor [data-testid="stForm"]
        [data-testid="stHorizontalBlock"] {
            gap: 0.7rem;
        }

        @media (max-width: 900px) {
            [data-testid="stSidebar"] {
                min-width: min(480px, 92vw);
                max-width: min(480px, 92vw);
            }
        }

        h1, h2, h3, h4, h5, h6 {
            color: var(--jbw-navy) !important;
            font-family: Arial, "Microsoft YaHei", "PingFang SC", sans-serif !important;
            font-weight: 600 !important;
            letter-spacing: -0.01em;
        }

        h1 {
            border-bottom: 1px solid var(--jbw-grid);
            padding-bottom: 0.35rem;
        }

        [data-testid="stMetric"] {
            background: var(--jbw-sky);
            border-top: 3px solid var(--jbw-navy);
            padding: 0.85rem 1rem;
        }

        [data-testid="stMetricLabel"], [data-testid="stMetricValue"] {
            color: var(--jbw-deep-navy);
        }

        .det-comparison-card-group {
            container-type: inline-size;
        }

        .det-comparison-card-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 1rem;
        }

        @container (max-width: 520px) {
            .det-comparison-card-grid {
                grid-template-columns: minmax(0, 1fr);
                gap: 0.65rem;
            }
        }

        .det-comparison-card {
            min-height: 8.6rem;
            height: 100%;
            display: flex;
            align-items: center;
            container-type: inline-size;
            background: var(--jbw-sky);
            border-top: 3px solid var(--jbw-navy);
            border-radius: 0 0 8px 8px;
            padding: 1rem 1.15rem;
        }

        .det-comparison-card__content {
            width: 100%;
            display: grid;
            grid-template-columns: minmax(0, 1fr) minmax(0, max-content);
            align-items: center;
            gap: 0.55rem 1rem;
        }

        @container (max-width: 315px) {
            .det-comparison-card__content {
                grid-template-columns: minmax(0, 1fr);
                align-self: start;
            }
        }

        .det-comparison-card__label {
            color: var(--jbw-deep-navy);
            font-size: 0.95rem;
            line-height: 1.25;
            margin-bottom: 0.45rem;
        }

        .det-comparison-card__value {
            color: var(--jbw-deep-navy);
            font-size: clamp(1rem, 9cqw, 1.55rem);
            font-weight: 650;
            line-height: 1.1;
            overflow-wrap: anywhere;
        }

        .det-comparison-card__delta {
            color: #087A3E;
            font-size: clamp(0.95rem, 8cqw, 1.45rem);
            font-weight: 700;
            line-height: 1;
            overflow-wrap: anywhere;
            text-align: right;
        }

        .det-comparison-card__delta.is-negative {
            color: #B42318;
        }

        .det-comparison-card__reference {
            color: #667784;
            font-size: 0.78rem;
            font-weight: 600;
            line-height: 1.25;
            margin-top: 0.45rem;
        }

        [data-testid="stMarkdownContainer"] .cashflow-detail {
            width: 100%;
            border-collapse: collapse;
            color: var(--jbw-deep-navy);
            font-size: 0.95rem;
        }

        [data-testid="stMarkdownContainer"] .cashflow-detail :is(th, td) {
            padding: 0.42rem 0.75rem;
            border: 0;
            background: transparent;
            text-align: left;
            vertical-align: top;
        }

        [data-testid="stMarkdownContainer"] .cashflow-detail :is(thead th, .cashflow-section th) {
            background: #f0f5f8;
            font-weight: 650;
        }

        [data-testid="stMarkdownContainer"] .cashflow-detail .cashflow-section th {
            border-top: 1px solid var(--jbw-grid);
        }

        [data-testid="stMarkdownContainer"] .cashflow-detail .cashflow-line th {
            padding-inline-start: 1.35rem;
            font-weight: 400;
        }

        [data-testid="stMarkdownContainer"] .cashflow-detail .cashflow-amount {
            text-align: right;
            font-variant-numeric: tabular-nums;
            overflow-wrap: anywhere;
        }

        [data-testid="stMarkdownContainer"] .cashflow-detail .cashflow-subtotal :is(th, td) {
            font-weight: 650;
        }

        [data-testid="stMarkdownContainer"] .cashflow-detail .cashflow-subtotal .cashflow-amount {
            border-top: 1px solid #8196a7;
        }

        [data-testid="stMarkdownContainer"] .cashflow-detail .cashflow-net :is(th, td) {
            background: var(--jbw-sky);
            border-top: 1px solid #30516b;
            font-weight: 700;
        }

        [data-testid="stMarkdownContainer"] .cashflow-detail .cashflow-ending .cashflow-amount {
            border-bottom: 3px double #30516b;
        }

        [data-testid="stMarkdownContainer"] .cashflow-detail .cashflow-shortfall :is(th, td) {
            color: #85232a;
            font-weight: 700;
        }

        .expense-receipt {
            padding: 0.75rem;
            background: #eef6fa;
            border: 1px solid #c7dae5;
            border-radius: 6px;
            color: var(--jbw-deep-navy);
        }

        .expense-receipt dl {
            max-height: 9rem;
            overflow: auto;
            margin: 0.4rem 0 0;
        }

        .expense-receipt dl div {
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            gap: 0.1rem 0.65rem;
            padding-top: 0.32rem;
            border-top: 1px solid #d5e3eb;
        }

        .expense-receipt dl div + div {
            margin-top: 0.32rem;
        }

        .expense-receipt dd {
            margin: 0 0 0 auto;
            font-variant-numeric: tabular-nums;
            overflow-wrap: anywhere;
            font-weight: 600;
        }

        .stButton > button,
        .stDownloadButton > button {
            background: var(--jbw-navy);
            color: #FFFFFF !important;
            border: 1px solid var(--jbw-navy);
            border-radius: 2px;
            min-height: 2.6rem;
        }

        .stButton > button:hover,
        .stDownloadButton > button:hover {
            background: var(--jbw-deep-navy);
            border-color: var(--jbw-deep-navy);
            color: #FFFFFF !important;
        }

        .stButton > button:disabled,
        .stDownloadButton > button:disabled {
            background: #F2F5F8;
            border-color: #CBD5E1;
            color: #526675 !important;
        }

        [data-testid="stExpander"],
        [data-testid="stForm"],
        [data-testid="stVerticalBlockBorderWrapper"] {
            border-color: var(--jbw-grid) !important;
            border-radius: 2px !important;
        }

        [data-testid="stAlert"] {
            border-radius: 2px;
            border-left: 4px solid var(--jbw-blue);
        }

        [data-testid="stAlert"]:has([data-testid="stAlertContentError"]) {
            border-left-color: #a5262c;
        }

        [data-testid="stAlertContentError"] p {
            color: #85232a;
        }

        div[data-baseweb="select"] > div,
        div[data-baseweb="input"] > div,
        textarea {
            border-radius: 2px !important;
        }

        a {
            color: var(--jbw-blue);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )



# ============================================================
# SECTION: FILE EXPORT HELPERS
# ============================================================

def dataframe_to_csv_bytes(df):
    return df.to_csv(index=False).encode("utf-8")


def dataframe_to_excel_bytes(dataframes_dict):
    output = io.BytesIO()

    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        for sheet_name, df in dataframes_dict.items():
            df.to_excel(writer, sheet_name=sheet_name, index=False)
            if sheet_name == "large_expenses" and "note" in df:
                note_column = int(df.columns.get_loc("note")) + 1
                for row in range(2, len(df) + 2):
                    cell = writer.sheets[sheet_name].cell(row, note_column)
                    if cell.data_type == "f":
                        cell.data_type = "s"

    return output.getvalue()


def sanitise_filename_part(value, fallback="untitled"):
    value = str(value or "").strip()
    if not value:
        return fallback

    value = re.sub(r'[\\/:*?"<>|]+', "_", value)
    value = re.sub(r"\s+", "_", value)
    value = re.sub(r"_+", "_", value).strip("_")
    return value or fallback


def build_export_filename(report_title, base_name, scenario_name, extension):
    title_part = sanitise_filename_part(report_title, fallback="Untitled")
    base_part = sanitise_filename_part(base_name, fallback="financial_projection")
    scenario_part = sanitise_filename_part(scenario_name, fallback="Scenario")
    date_part = datetime.now().strftime("%d-%m-%Y")
    return f"{title_part}_{base_part}_{scenario_part}_{date_part}.{extension}"


def render_pdf_export_controls(
    selected_result,
    comparison_results,
    selected_scenario,
    value_mode,
    input_warnings,
    output_warnings,
    widget_scope,
    results_stale=False,
):
    st.subheader(t("PDF Report", "PDF 报告"))
    if results_stale:
        st.info(t("Run the simulation with the current inputs before preparing a new report.",
                  "请先用当前输入重新运行模拟，再生成新报告。"))
        return
    st.caption(t(
        "Tick the charts to include. The report always includes a future outlook, key milestones, headline results, review items and explanatory notes.",
        "请勾选需要导出的图表。报告始终包含未来情况概述、关键节点、核心结果、审阅事项及相关解释。",
    ))

    report_detail = st.selectbox(
        t("Report Detail", "报告详细程度"),
        options=["Client Summary", "Advice Support Report", "Technical Appendix"],
        format_func=lambda option: {
            "Client Summary": t("Client Summary", "客户摘要"),
            "Advice Support Report": t("Advice Support Report", "建议支持报告"),
            "Technical Appendix": t("Technical Appendix", "技术附录"),
        }[option],
        key=f"pdf_detail_{sanitise_filename_part(widget_scope, fallback='pdf')}",
        help=t(
            "Client Summary is concise. Advice Support adds strategy analysis and adviser notes. Technical Appendix also includes assumptions, policy status and calculation methodology.",
            "Client Summary 为简要版；Advice Support 增加策略分析与顾问备注；Technical Appendix 还包含假设、政策状态及计算方法。",
        ),
    )

    default_charts = {
        "wealth_projection",
        "percentile_paths",
        "failure_probability",
        "income_spending",
        "total_tax",
    }
    selected_chart_keys = []
    columns = st.columns(2)
    safe_scope = sanitise_filename_part(widget_scope, fallback="pdf")
    for index, chart_key in enumerate(PDF_CHART_KEYS):
        label = CHART_LABELS[chart_key][1 if is_cn() else 0]
        with columns[index % 2]:
            include_chart = st.checkbox(
                label,
                value=chart_key in default_charts,
                key=f"pdf_chart_{safe_scope}_{chart_key}",
            )
        if include_chart:
            selected_chart_keys.append(chart_key)

    if not selected_chart_keys:
        st.info(t(
            "No chart is selected. The PDF will still contain the written outlook and milestone summary.",
            "目前未选择图表。PDF 仍会包含未来情况和关键节点的文字摘要。",
        ))

    if not st.button(t("Prepare English and Chinese PDFs", "生成中英文 PDF"), key=f"prepare_pdf_{safe_scope}"):
        return
    try:
        snapshot = build_bilingual_report_snapshot(
            selected_result=selected_result,
            comparison_results=comparison_results,
            selected_scenario=selected_scenario,
            selected_chart_keys=selected_chart_keys,
            value_mode=value_mode,
            input_warnings=input_warnings,
            output_warnings=output_warnings,
            report_detail=report_detail,
            adviser_notes=st.session_state.get("adviser_notes", ""),
        )
    except Exception as exc:
        st.error(t(
            f"PDF preparation failed: {exc}",
            f"PDF 准备失败：{exc}",
        ))
        return

    reports = st.session_state.setdefault("prepared_pdf_reports", [])
    reports.append(snapshot)
    st.success(t(f"Report {snapshot['reference']} is ready in Prepared PDF reports in the sidebar.",
                 f"报告 {snapshot['reference']} 已生成，可在侧栏「已生成的 PDF 报告」下载。"))


def render_prepared_pdf_reports():
    reports = st.session_state.get("prepared_pdf_reports", [])
    if not reports:
        return
    with st.sidebar.expander(t("Prepared PDF reports", "已生成的 PDF 报告"), expanded=True):
        st.caption(t("Reports are available for this session. Download both copies to keep them.",
                     "报告保留在本次会话中。需要长期留存时，请下载两份文件。"))
        for report in reversed(reports):
            reference = report["reference"]
            basis = (t("Present value", "现值") if report["value_mode"] == "Present Value" else
                     t("Future value", "终值"))
            st.text(f"{reference} · {report['scenario']} · {basis}")
            for language, code in (("English", "en"), ("中文", "zh")):
                st.download_button(
                    t(f"Download {language} PDF", f"下载{'英文' if code == 'en' else '中文'} PDF"),
                    report["files"][language],
                    file_name=f"financial_projection_{reference}_{code}.pdf",
                    mime="application/pdf",
                    key=f"prepared_pdf_{reference}_{code}",
                    on_click="ignore",
                )


# ============================================================
# SECTION: EXCEL INPUT IMPORT / EXPORT HELPERS
# ============================================================

INPUT_EXCEL_FIELDS = [
    "ui_language",
    "value_mode",
    "household_mode",
    "module_second_person_enabled",
    "module_super_enabled",
    "module_non_super_enabled",
    "module_property_enabled",
    "module_trust_enabled",
    "module_cash_surplus_enabled",
    "module_investment_debt_enabled",
    "assumption_preset",
    "report_title",
    "person1_name",
    "person2_name",
    "start_financial_year",
    "projection_years",
    "retirement_spending_trigger",
    "person1_current_age",
    "person2_current_age",
    "person1_retirement_age",
    "person2_retirement_age",
    "person1_pension_start_age",
    "person2_pension_start_age",
    "person1_accum_super_balance",
    "person1_pension_super_balance",
    "person2_accum_super_balance",
    "person2_pension_super_balance",
    "person1_accum_super_cost_base",
    "person1_pension_super_cost_base",
    "person2_accum_super_cost_base",
    "person2_pension_super_cost_base",
    "person1_transfer_balance_cap",
    "person2_transfer_balance_cap",
    "person1_annual_income",
    "person2_annual_income",
    "non_super_balance",
    "non_super_cost_base",
    "cash_reserve_balance",
    "cash_reserve_floor",
    "cash_reserve_target",
    "main_residence_value",
    "main_residence_capital_growth_rate",
    "main_residence_loan_balance",
    "main_residence_interest_rate",
    "main_residence_annual_loan_repayment",
    "main_residence_offset_balance",
    "non_deductible_debt_balance",
    "non_deductible_interest_rate",
    "non_deductible_annual_repayment",
    "non_deductible_offset_balance",
    "deductible_offset_balance",
    "investment_deductible_debt_balance",
    "investment_deductible_interest_rate",
    "investment_deductible_annual_repayment",
    "investment_deductible_offset_balance",
    "surplus_allocation_profile",
    "non_super_estate_reserve",
    "property_estate_reserve",
    "drawdown_profile",
    "cgt_reform_enabled",
    "cgt_asset_acquired_before_2027",
    "non_super_transition_value_2027",
    "non_super_opening_capital_losses",
    "cgt_indexation_rate",
    "cgt_asset_category",
    "cgt_new_residential_method",
    "cgt_held_at_least_12_months",
    "cgt_minimum_tax_exempt",
    "residential_property_enabled",
    "residential_property_value",
    "residential_property_loan_balance",
    "residential_property_annual_loan_repayment",
    "residential_property_sale_cost_rate",
    "residential_property_gross_rent",
    "residential_property_operating_expenses",
    "residential_property_interest_rate",
    "residential_property_capital_growth_rate",
    "residential_property_rent_growth_rate",
    "residential_property_expense_growth_rate",
    "residential_property_opening_quarantined_loss",
    "residential_property_acquired_before_budget_time",
    "residential_property_is_new_build",
    "residential_property_is_exempt_housing",
    "residential_property_ownership_person1_pct",
    "discretionary_trust_enabled",
    "discretionary_trust_balance",
    "discretionary_trust_cost_base",
    "discretionary_trust_income_return_mean",
    "discretionary_trust_income_return_std",
    "discretionary_trust_capital_return_mean",
    "discretionary_trust_capital_return_std",
    "discretionary_trust_excluded_income_pct",
    "discretionary_trust_subject_to_minimum_tax",
    "discretionary_trust_ownership_person1_pct",
    "annual_living_expenses",
    "retirement_spending",
    "non_super_ownership_person1_pct",
    "cgt_discount_rate",
    "super_income_return_mean",
    "super_income_return_std",
    "super_capital_return_mean",
    "super_capital_return_std",
    "non_super_income_return_mean",
    "non_super_income_return_std",
    "non_super_capital_return_mean",
    "non_super_capital_return_std",
    "inflation_rate",
    "number_of_simulations",
    "random_seed",
]
SIMULATION_DEPTHS = {"Fast": 300, "Standard": 1000, "Deep": 3000}
MAX_RANDOM_SEED = 2**53 - 1


def _coerce_uploaded_input_value(field_name, value):
    if field_name == "ui_language":
        language = "" if pd.isna(value) else str(value).strip()
        if not language:
            return st.session_state.ui_language
        if language not in {LANGUAGE_EN, LANGUAGE_CN}:
            raise ValueError(t("Use 🇬🇧 English or 🇨🇳 中文.", "请选择 🇬🇧 English 或 🇨🇳 中文。"))
        return language
    if field_name == "number_of_simulations" and not pd.isna(value):
        count = float(value)
        if not count.is_integer() or not 1 <= count <= max(SIMULATION_DEPTHS.values()):
            raise ValueError(t("Use a whole number from 1 to 3,000.", "请输入 1 至 3,000 之间的整数。"))
        return int(count)
    if field_name == "random_seed" and not pd.isna(value):
        seed = float(value)
        if not seed.is_integer() or not 0 <= seed <= MAX_RANDOM_SEED:
            raise ValueError(t("Use a non-negative whole number within the supported range.", "请输入支持范围内的非负整数。"))
        return int(seed)

    if pd.isna(value):
        return "" if isinstance(defaults.get(field_name, ""), str) else defaults.get(field_name, value)

    default_value = defaults.get(field_name, "")

    if isinstance(default_value, bool):
        if isinstance(value, str):
            normalised = value.strip().lower()
            if normalised in {"true", "yes", "y", "1", "on"}:
                return True
            if normalised in {"false", "no", "n", "0", "off", ""}:
                return False
            raise ValueError(f"{field_name} must be TRUE or FALSE.")
        return bool(value)
    if isinstance(default_value, int) and not isinstance(default_value, bool):
        number = float(value)
        if not number.is_integer():
            raise ValueError(t("Enter a whole number.", "请输入整数。"))
        return int(number)
    if isinstance(default_value, float):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(t("Enter a finite number.", "请输入有限数值。"))
        if field_name in {
            "person1_annual_income", "person2_annual_income",
            "annual_living_expenses", "retirement_spending",
        } and number < 0:
            raise ValueError(t("Enter an amount of zero or more.", "请输入零或正数。"))
        return number

    text_value = str(value).strip()

    if field_name == "household_mode":
        if text_value not in {"One Person", "Two People"}:
            raise ValueError("household_mode must be 'One Person' or 'Two People'.")
    if field_name == "value_mode":
        if text_value not in {"Future Value", "Present Value"}:
            raise ValueError("value_mode must be 'Future Value' or 'Present Value'.")
    if field_name == "retirement_spending_trigger":
        if text_value not in {"Both Retired", "Either Retired"}:
            raise ValueError("retirement_spending_trigger must be 'Both Retired' or 'Either Retired'.")
    if field_name == "assumption_preset":
        if text_value not in {"Conservative", "Base Case", "Optimistic", "Custom"}:
            raise ValueError("assumption_preset must be Conservative, Base Case, Optimistic, or Custom.")
    if field_name == "cgt_asset_category":
        if text_value not in {"Other", "New residential dwelling", "Affordable housing"}:
            raise ValueError("cgt_asset_category is not recognised.")
    if field_name == "cgt_new_residential_method":
        if text_value not in {"Indexation and 30% minimum tax", "50% discount"}:
            raise ValueError("cgt_new_residential_method is not recognised.")

    return text_value


def build_input_state_df_from_session_state():
    rows = []
    for field_name in INPUT_EXCEL_FIELDS:
        rows.append({
            "input_name": field_name,
            "input_value": st.session_state.get(field_name, defaults.get(field_name, "")),
            "notes": "Edit input_value only. Keep input_name unchanged.",
        })
    return pd.DataFrame(rows)


def build_excel_input_workbook_bytes(include_current_values=True):
    input_df = build_input_state_df_from_session_state() if include_current_values else pd.DataFrame([
        {
            "input_name": field_name,
            "input_value": defaults.get(field_name, ""),
            "notes": "Edit input_value only. Keep input_name unchanged.",
        }
        for field_name in INPUT_EXCEL_FIELDS
    ])

    contribution_df = st.session_state.get(
        "contribution_events_df",
        pd.DataFrame(columns=["financial_year", "person", "contribution_type", "amount"]),
    ).copy() if include_current_values else pd.DataFrame(
        columns=["financial_year", "person", "contribution_type", "amount"]
    )

    preset_df = st.session_state.get(
        "preset_table_df",
        get_default_preset_table_df(),
    ).copy() if include_current_values else get_default_preset_table_df()

    instructions_df = pd.DataFrame([
        {"item": "inputs", "instruction": "Edit the input_value column. Do not rename input_name."},
        {"item": "contribution_schedule", "instruction": "Optional. Use financial_year, person, contribution_type, amount."},
        {"item": "large_expenses", "instruction": "Optional one-off after-tax spending. Use financial_year, amount, note."},
        {"item": "preset_assumptions", "instruction": "Optional. Keep preset names and columns unchanged."},
        {"item": "percentages", "instruction": "Use decimals for rate assumptions, e.g. 0.03 means 3%. non_super_ownership_person1_pct uses percent value, e.g. 100 means 100%."},
        {"item": "household_mode", "instruction": "Use One Person or Two People."},
    ])

    return dataframe_to_excel_bytes({
        "instructions": instructions_df,
        "inputs": input_df,
        "contribution_schedule": contribution_df,
        "large_expenses": pd.DataFrame(
            st.session_state.large_expenses if include_current_values else [],
            columns=["financial_year", "amount", "note"],
        ),
        "preset_assumptions": preset_df,
    })


def parse_uploaded_contribution_schedule(schedule, includes_second_person):
    columns = ["financial_year", "person", "contribution_type", "amount"]
    if not schedule.empty and not set(columns).issubset(schedule.columns):
        raise ValueError(t(
            "contribution_schedule needs financial_year, person, contribution_type and amount columns.",
            "contribution_schedule 工作表须包含 financial_year、person、contribution_type 和 amount 列。",
        ))
    schedule = schedule.reindex(columns=columns).copy()
    for row, (year, person, kind, raw_amount) in enumerate(schedule.itertuples(index=False, name=None), start=2):
        if not includes_second_person and person == "Person 2":
            continue
        if str(raw_amount).strip() == "":
            if all(str(value).strip() == "" for value in (year, person, kind)):
                continue
            amount = math.nan
        else:
            amount = pd.to_numeric(raw_amount, errors="coerce")
        if isinstance(raw_amount, (bool, np.bool_)) or not math.isfinite(amount) or amount < 0:
            raise ValueError(t(
                f"contribution_schedule, row {row}: Enter a finite, non-negative amount.",
                f"contribution_schedule 第 {row} 行：请输入有限且非负的供款金额。",
            ))
        if amount == 0:
            continue
        if not re.fullmatch(r"[0-9]{4}(?:FY|\.0+)?", str(year).upper().replace(" ", "")):
            raise ValueError(t(
                f"contribution_schedule, row {row}: Enter a four-digit financial year, such as 2028 or 2028FY.",
                f"contribution_schedule 第 {row} 行：请输入四位财政年度，例如 2028 或 2028FY。",
            ))
        if person not in {"Person 1", "Person 2"} or kind not in {"personal_deductible", "non_concessional"}:
            raise ValueError(t(
                f"contribution_schedule, row {row}: Use Person 1 or Person 2 and select personal_deductible or non_concessional.",
                f"contribution_schedule 第 {row} 行：请选择 Person 1 或 Person 2，供款类型为 personal_deductible 或 non_concessional。",
            ))
    return normalise_contribution_events(
        schedule, household_mode="Two People" if includes_second_person else "One Person",
    )


def apply_uploaded_input_workbook(uploaded_file, *, preserve_inactive_person=False):
    if uploaded_file is None:
        return False, t("Please upload an Excel file first.", "请先上传一个 Excel 文件。")

    try:
        uploaded_bytes = uploaded_file.getvalue()
        safe_workbook = validate_xlsx_upload(
            uploaded_bytes,
            filename=getattr(uploaded_file, "name", ""),
        )
        with pd.ExcelFile(safe_workbook) as excel:
            workbook = excel.parse(sheet_name=None)
            for schedule in ("contribution_schedule", "large_expenses"):
                if schedule in workbook:
                    workbook[schedule] = excel.parse(schedule, keep_default_na=False)
    except WorkbookUploadError as exc:
        return False, t(f"Upload rejected: {exc}", f"上传已被拒绝：{exc}")
    except Exception as exc:
        return False, t(f"Could not read Excel file: {exc}", f"无法读取 Excel 文件：{exc}")

    if len(workbook) > 12:
        return False, t(
            "The workbook contains too many worksheets (maximum 12).",
            "工作簿包含过多工作表（最多 12 个）。",
        )
    if any(frame.shape[0] > 10_000 or frame.shape[1] > 100 for frame in workbook.values()):
        return False, t(
            "A worksheet exceeds the supported size of 10,000 rows by 100 columns.",
            "工作表超出支持范围：最多 10,000 行、100 列。",
        )

    if "inputs" not in workbook:
        return False, t("The workbook must contain a sheet named 'inputs'.", "Excel 文件必须包含名为 'inputs' 的工作表。")

    input_df = workbook["inputs"].copy()
    if "input_name" not in input_df.columns or "input_value" not in input_df.columns:
        return False, t("The inputs sheet must contain input_name and input_value columns.", "inputs 工作表必须包含 input_name 和 input_value 两列。")

    uploaded_values = {}
    errors = []
    pending_module_values = {}
    seen_fields = set()
    uploaded_field_names = {
        str(value).strip()
        for value in input_df["input_name"].dropna().tolist()
    }
    for _, row in input_df.iterrows():
        field_name = str(row.get("input_name", "")).strip()
        if not field_name or field_name not in INPUT_EXCEL_FIELDS:
            continue
        if field_name in seen_fields:
            errors.append(t(
                f"{field_name} appears more than once. Keep one row per input.",
                f"{field_name} 重复出现。每项输入只保留一行。",
            ))
            continue
        seen_fields.add(field_name)

        try:
            uploaded_values[field_name] = _coerce_uploaded_input_value(
                field_name, row.get("input_value"),
            )
        except Exception as exc:
            errors.append(f"{field_name}: {exc}")

    imported_household_mode = uploaded_values.get("household_mode", st.session_state.household_mode)
    includes_second_person = uploaded_values.get("module_second_person_enabled", imported_household_mode != "One Person")
    for person in (("person1", "person2") if includes_second_person else ("person1",)):
        for age_field in ("current_age", "retirement_age", "pension_start_age"):
            field = f"{person}_{age_field}"
            if field in uploaded_values and not MIN_MODEL_AGE <= uploaded_values[field] <= MAX_MODEL_AGE:
                errors.append(t(
                    f"{field}: Enter an age from {MIN_MODEL_AGE} to {MAX_MODEL_AGE}.",
                    f"{field}：请输入 {MIN_MODEL_AGE} 至 {MAX_MODEL_AGE} 岁之间的年龄。",
                ))
        age_keys = [f"{person}_{field}" for field in ("current_age", "retirement_age", "annual_income")]
        if any(key in uploaded_values for key in age_keys):
            current_age, retirement_age, income = [
                uploaded_values.get(key, st.session_state[key]) for key in age_keys
            ]
            if MIN_MODEL_AGE <= retirement_age < current_age and income > 0:
                errors.append(retirement_income_mismatch(person, current_age, retirement_age))
    for field, lower, upper in (
        ("projection_years", 1, MAX_PROJECTION_YEARS),
        ("start_financial_year", 2000, 9999),
    ):
        if field in uploaded_values and not lower <= uploaded_values[field] <= upper:
            errors.append(t(
                f"{field}: Enter a whole number from {lower} to {upper}.",
                f"{field}：请输入 {lower} 至 {upper} 之间的整数。",
            ))

    contribution_df = None
    if "contribution_schedule" in workbook:
        try:
            contribution_df = parse_uploaded_contribution_schedule(
                workbook["contribution_schedule"], includes_second_person or preserve_inactive_person,
            )
        except ValueError as exc:
            errors.append(str(exc))

    large_expenses = None
    if "large_expenses" in workbook:
        expense_sheet = workbook["large_expenses"]
        if not {"financial_year", "amount"}.issubset(expense_sheet.columns):
            errors.append(t(
                "large_expenses needs financial_year and amount columns.",
                "large_expenses 工作表须包含 financial_year 和 amount 列。",
            ))
        else:
            try:
                large_expenses = normalise_large_expenses(expense_sheet.to_dict("records"))
            except ValueError as exc:
                excel_row = int(str(exc)) + 1
                errors.append(t(
                    f"large_expenses, Excel row {excel_row}: Enter a valid financial year and a positive amount to at most two decimal places.",
                    f"large_expenses 工作表第 {excel_row} 行：请填写有效财年及正数金额，金额最多保留两位小数。",
                ))

    preset_df = None
    if "preset_assumptions" in workbook:
        try:
            preset_df = ensure_valid_preset_table_df(workbook["preset_assumptions"], strict=True)
        except ValueError as exc:
            errors.append(str(exc))

    if errors:
        issues = "\n".join(f"- {error}" for error in errors[:5])
        return False, t(
            f"**Workbook not applied.** Correct the following entries and upload it again.\n\n{issues}",
            f"**工作簿未应用。** 请更正以下项目后重新上传。\n\n{issues}",
        )

    st.session_state.update(uploaded_values)
    if "number_of_simulations" in uploaded_values:
        count = uploaded_values["number_of_simulations"]
        st.session_state.simulation_depth = next(
            (depth for depth, standard_count in SIMULATION_DEPTHS.items() if standard_count == count),
            "Workbook",
        )
        st.session_state.workbook_simulation_count = count if st.session_state.simulation_depth == "Workbook" else None

    # Older workbooks pre-date module switches. Infer their intended scope from
    # the existing input fields so importing them does not unexpectedly hide data.
    if "module_second_person_enabled" not in uploaded_field_names:
        pending_module_values["module_second_person_enabled"] = st.session_state.get("household_mode", "Two People") != "One Person"
    if "module_property_enabled" not in uploaded_field_names:
        pending_module_values["module_property_enabled"] = bool(st.session_state.get("residential_property_enabled", False))
    if "module_trust_enabled" not in uploaded_field_names:
        pending_module_values["module_trust_enabled"] = bool(st.session_state.get("discretionary_trust_enabled", False))
    if "module_non_deductible_debt_enabled" not in uploaded_field_names:
        pending_module_values["module_non_deductible_debt_enabled"] = any(
            float(st.session_state.get(field, 0.0) or 0.0) > 0
            for field in ["non_deductible_debt_balance", "non_deductible_offset_balance"]
        )
    if "module_deductible_debt_enabled" not in uploaded_field_names:
        property_enabled = pending_module_values.get(
            "module_property_enabled",
            bool(st.session_state.get("module_property_enabled", False)),
        )
        pending_module_values["module_deductible_debt_enabled"] = property_enabled and any(
            float(st.session_state.get(field, 0.0) or 0.0) > 0
            for field in ["residential_property_loan_balance", "deductible_offset_balance"]
        )
    if "module_investment_debt_enabled" not in uploaded_field_names:
        pending_module_values["module_investment_debt_enabled"] = any(
            float(st.session_state.get(field, 0.0) or 0.0) > 0
            for field in [
                "non_deductible_debt_balance",
                "non_deductible_offset_balance",
                "investment_deductible_debt_balance",
                "investment_deductible_offset_balance",
            ]
        )
    st.session_state.update(pending_module_values)

    if contribution_df is not None:
        st.session_state.contribution_events_df = contribution_df
    if large_expenses is not None:
        st.session_state.large_expenses = large_expenses

    if preset_df is not None:
        st.session_state.preset_table_df = preset_df

    if st.session_state.get("household_mode") == "One Person" and not preserve_inactive_person:
        st.session_state.person2_name = ""
        st.session_state.person2_current_age = 0
        st.session_state.person2_retirement_age = 0
        st.session_state.person2_pension_start_age = 0
        st.session_state.person2_accum_super_balance = 0.0
        st.session_state.person2_pension_super_balance = 0.0
        st.session_state.person2_accum_super_cost_base = 0.0
        st.session_state.person2_pension_super_cost_base = 0.0
        st.session_state.person2_transfer_balance_cap = 0.0
        st.session_state.person2_annual_income = 0.0
        st.session_state.non_super_ownership_person1_pct = 100.0
        st.session_state.retirement_spending_trigger = "Either Retired"
        st.session_state.contribution_events_df = normalise_contribution_events(
            st.session_state.contribution_events_df,
            household_mode="One Person",
        )

    st.session_state.comparison_results = None
    st.session_state.active_result_set_name = "Current Results"

    return True, t(
        f"Uploaded input applied successfully ({len(uploaded_values)} fields updated). Please review inputs, then run the simulation.",
        f"上传输入已应用成功（更新 {len(uploaded_values)} 个字段）。请检查输入后再运行模拟。",
    )


def apply_uploaded_input():
    # Widget callbacks run before language and other sidebar controls are rendered.
    ok, message = apply_uploaded_input_workbook(st.session_state.get(session_control_key("input_excel_uploader")))
    st.session_state.upload_input_feedback = (ok, message)
    if ok:
        st.session_state.large_expense_draft_error = None
        st.session_state.refresh_result_set_selector = True
        st.session_state.input_import_revision = st.session_state.get("input_import_revision", 0) + 1


def input_editor_key(key):
    revision = st.session_state.get("input_import_revision", 0)
    return f"{key}_import_{revision}" if revision else key


def session_control_key(key):
    revision = st.session_state.get("session_reset_revision", 0)
    return f"{key}_session_{revision}" if revision else key


def clear_current_session():
    language = st.session_state.ui_language
    input_revision = st.session_state.get("input_import_revision", 0) + 1
    reset_revision = st.session_state.get("session_reset_revision", 0) + 1
    st.session_state.clear()
    st.session_state.update({
        **MODULE_DEFAULTS,
        "ui_language": language,
        "input_import_revision": input_revision,
        "session_reset_revision": reset_revision,
        "round_result_amounts": False,
        "refresh_result_set_selector": True,
        "assumption_preset": "Base Case",
    })


def parse_formatted_number(value, is_percentage=False):
    text = str(value or "").strip()

    if not text:
        return 0.0

    if is_percentage:
        text = text.removesuffix("%").rstrip()
    else:
        text = re.sub(r"^([+-]?)\$\s*", r"\1", text, count=1)
    text = text.replace("\u00a0", " ").replace("\u202f", " ")
    integer = r"(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]{1,3}(?: [0-9]{3})+|[0-9]+)"
    pattern = rf"[+-]?(?:{integer}(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
    if re.fullmatch(pattern, text) is None:
        raise ValueError("Expected one numeric value")

    number = float(text.replace(",", "").replace(" ", ""))
    if not math.isfinite(number):
        raise ValueError("Expected a finite number")
    return number / 100.0 if is_percentage else number


input_field_errors = []


def retirement_income_mismatch(person, current_age, retirement_age):
    number = person[-1]
    return t(
        f"Person {number}: Retirement age {retirement_age} has already passed (current age {current_age}), "
        "but annual employment income is above zero. If this person has retired, enter $0 employment income. "
        "If they are still working, enter a retirement age at or above their current age.",
        f"人物 {number}：退休年龄为 {retirement_age} 岁，低于当前年龄 {current_age} 岁，但仍填有工作收入。"
        "如已退休，请将工作收入填为 $0；如仍在工作，请将退休年龄设为当前年龄或之后。",
    )


def model_age_input(person, field):
    label, help_text = {
        "current_age": (
            t("Current Age", "当前年龄"),
            t("Current age at the start of the projection.", "预测开始时的当前年龄。"),
        ),
        "retirement_age": (
            t("Target Retirement Age", "目标退休年龄"),
            t("Enter the planned retirement age, or the actual age if already retired.",
              "请输入计划退休年龄。已经退休的客户请填写实际退休年龄。"),
        ),
        "pension_start_age": (
            t("Pension Start Age", "养老金账户开始年龄"),
            t("Age when accumulation super starts transferring into pension phase in the model.",
              "模型中累积阶段的 Super 开始转入养老金账户的年龄。"),
        ),
    }[field]
    state_key = f"{person}_{field}"
    previous_age = min(max(st.session_state[state_key], MIN_MODEL_AGE), MAX_MODEL_AGE)
    widget_key = f"{state_key}_input" if field == "current_age" else f"{state_key}_plan_input"
    age = st.number_input(
        label, value=float(previous_age), step=1.0, format="%g",
        key=input_editor_key(widget_key), help=help_text,
    )
    if not MIN_MODEL_AGE <= age <= MAX_MODEL_AGE or not age.is_integer():
        input_field_errors.append(label)
        st.error(t(
            f"{label}: Enter a whole number from {MIN_MODEL_AGE} to {MAX_MODEL_AGE}. The previous age is still in use.",
            f"{label}须为 {MIN_MODEL_AGE} 至 {MAX_MODEL_AGE} 岁之间的整数。系统仍保留上次有效的年龄。",
        ))
        return previous_age
    return int(age)


def validate_formatted_input(raw_value, previous_value, label, is_percentage=False):
    try:
        return parse_formatted_number(raw_value, is_percentage=is_percentage)
    except ValueError:
        input_field_errors.append(label)
        st.error(t(
            f"{label}: Enter a valid number. The previous value is still in use.",
            f"{label}：请输入有效数值。系统仍使用上次有效的数值。",
        ))
        return previous_value


def currency_text_input(label, value, key, help_text=None, *, allow_negative=False):
    amount = float(value)
    raw_value = st.text_input(
        label,
        value=f"${int(amount):,}" if amount.is_integer() else f"${amount:,}",
        key=input_editor_key(key),
        help=help_text,
    )
    parsed = validate_formatted_input(raw_value, value, label)
    if not allow_negative and parsed < 0:
        input_field_errors.append(label)
        st.error(t(
            f"{label} must be zero or greater. Enter a non-negative amount.",
            f"{label}须为零或正数。请重新输入金额。",
        ))
        return value
    return parsed


def percentage_text_input(label, value, key, decimals=0, help_text=None):
    displayed_value = f"{float(value):.{decimals}%}"
    raw_value = st.text_input(
        label,
        value=displayed_value,
        key=input_editor_key(key),
        help=help_text,
    )
    if raw_value == displayed_value:
        return float(value)
    return validate_formatted_input(raw_value, value, label, is_percentage=True)


def percentage_number_input(
    label,
    value,
    key,
    help_text=None,
    min_percent=-20.0,
    max_percent=100.0,
    decimals=None,
):
    """Render an editable percentage with native +/- controls in 0.5% steps."""
    percent_value = st.number_input(
        f"{label} (%)",
        min_value=float(min_percent),
        max_value=float(max_percent),
        value=min(max(float(value) * 100.0, float(min_percent)), float(max_percent)),
        step=0.5,
        format="%.1f",
        key=input_editor_key(key),
        help=help_text,
    )
    return float(percent_value) / 100.0


# ============================================================
# SECTION: CONTRIBUTION EVENT HELPERS
# ============================================================

def contribution_events_to_records(events_df, household_mode="Two People"):
    clean_df = normalise_contribution_events(
        events_df,
        household_mode=household_mode,
    )
    if clean_df.empty:
        return []
    return clean_df.to_dict(orient="records")


def get_default_contribution_events_df():
    return pd.DataFrame(
        columns=["financial_year", "person", "contribution_type", "amount"]
    )


def is_one_person_inputs(inputs):
    return str(inputs.get("household_mode", "Two People")) == "One Person"


def drop_person2_columns_if_single(df, inputs):
    if df is None:
        return df
    if not is_one_person_inputs(inputs):
        return df
    keep_cols = [col for col in df.columns if "P2" not in str(col)]
    return df[keep_cols].copy()


# ============================================================
# SECTION: PRESET TABLE HELPERS
# ============================================================

def get_default_preset_table_df():
    presets = get_assumption_presets()
    rows = []

    for preset_name, values in presets.items():
        row = {"preset": preset_name}
        row.update(values)
        rows.append(row)

    return pd.DataFrame(rows)


def ensure_valid_preset_table_df(df, *, strict=False):
    default_df = get_default_preset_table_df()

    if df is None:
        return default_df.copy()

    if not isinstance(df, pd.DataFrame):
        return default_df.copy()

    if df.empty:
        return default_df.copy()

    required_columns = list(default_df.columns)
    if set(required_columns).issubset(df.columns):
        cleaned_df = df[required_columns].copy()
        if cleaned_df["preset"].tolist() == default_df["preset"].tolist():
            numeric_columns = required_columns[1:]
            cleaned_df[numeric_columns] = cleaned_df[numeric_columns].apply(pd.to_numeric, errors="coerce")
            if np.isfinite(cleaned_df[numeric_columns].to_numpy(dtype=float)).all():
                return cleaned_df.reset_index(drop=True)
    if strict:
        raise ValueError(t(
            "preset_assumptions: Keep the preset rows and columns from the template, and enter a finite number in every assumption cell.",
            "preset_assumptions：请保留模板中的预设行和列，并在每个假设单元格中填写有限数值。",
        ))
    return default_df.copy()


def preset_table_to_dict(preset_df):
    clean_df = preset_df.copy()
    preset_map = {}

    for _, row in clean_df.iterrows():
        preset_name = str(row["preset"])
        preset_map[preset_name] = {
            "super_income_return_mean": float(row["super_income_return_mean"]),
            "super_income_return_std": float(row["super_income_return_std"]),
            "super_capital_return_mean": float(row["super_capital_return_mean"]),
            "super_capital_return_std": float(row["super_capital_return_std"]),
            "non_super_income_return_mean": float(row["non_super_income_return_mean"]),
            "non_super_income_return_std": float(row["non_super_income_return_std"]),
            "non_super_capital_return_mean": float(row["non_super_capital_return_mean"]),
            "non_super_capital_return_std": float(row["non_super_capital_return_std"]),
            "inflation_rate": float(row["inflation_rate"]),
        }

    return preset_map


# ============================================================
# SECTION: DISPLAY TABLE HELPERS
# ============================================================

def build_assumption_details_df(inputs_by_scenario):
    rows = []

    for scenario_name, scenario_inputs in inputs_by_scenario.items():
        rows.append(
            {
                "scenario": scenario_name,
                "report_title": scenario_inputs.get("report_title", ""),
                "person1_name": scenario_inputs.get("person1_name", ""),
                "person2_name": scenario_inputs.get("person2_name", ""),
                "preset": scenario_inputs["assumption_preset"],
                "household_mode": scenario_inputs.get("household_mode", "Two People"),
                "start_financial_year": scenario_inputs["start_financial_year"],
                "projection_years": scenario_inputs["projection_years"],
                "retirement_spending_trigger": scenario_inputs["retirement_spending_trigger"],
                "person1_current_age": scenario_inputs["person1_current_age"],
                "person2_current_age": scenario_inputs["person2_current_age"],
                "person1_retirement_age": scenario_inputs["person1_retirement_age"],
                "person2_retirement_age": scenario_inputs["person2_retirement_age"],
                "person1_pension_start_age": scenario_inputs["person1_pension_start_age"],
                "person2_pension_start_age": scenario_inputs["person2_pension_start_age"],
                "person1_accum_super_balance": scenario_inputs["person1_accum_super_balance"],
                "person1_pension_super_balance": scenario_inputs["person1_pension_super_balance"],
                "person2_accum_super_balance": scenario_inputs["person2_accum_super_balance"],
                "person2_pension_super_balance": scenario_inputs["person2_pension_super_balance"],
                "person1_transfer_balance_cap": scenario_inputs["person1_transfer_balance_cap"],
                "person2_transfer_balance_cap": scenario_inputs["person2_transfer_balance_cap"],
                "non_super_balance": scenario_inputs["non_super_balance"],
                "cash_reserve_balance": scenario_inputs.get("cash_reserve_balance", 0.0),
                "cash_reserve_floor": scenario_inputs.get("cash_reserve_floor", 0.0),
                "cash_reserve_target": scenario_inputs.get("cash_reserve_target", 0.0),
                "non_deductible_debt_balance": scenario_inputs.get("non_deductible_debt_balance", 0.0),
                "non_deductible_interest_rate": scenario_inputs.get("non_deductible_interest_rate", 0.0),
                "non_deductible_offset_balance": scenario_inputs.get("non_deductible_offset_balance", 0.0),
                "deductible_offset_balance": scenario_inputs.get("deductible_offset_balance", 0.0),
                "surplus_allocation_order": " > ".join(scenario_inputs.get("surplus_allocation_order", [])),
                "withdrawal_order": " > ".join(scenario_inputs.get("withdrawal_order", [])),
                "non_super_estate_reserve": scenario_inputs.get("non_super_estate_reserve", 0.0),
                "property_estate_reserve": scenario_inputs.get("property_estate_reserve", 0.0),
                "cgt_reform_enabled": scenario_inputs.get("cgt_reform_enabled", True),
                "non_super_transition_value_2027": scenario_inputs.get("non_super_transition_value_2027", scenario_inputs["non_super_balance"]),
                "non_super_opening_capital_losses": scenario_inputs.get("non_super_opening_capital_losses", 0.0),
                "cgt_indexation_rate": scenario_inputs.get("cgt_indexation_rate", scenario_inputs.get("inflation_rate", 0.0)),
                "cgt_asset_category": scenario_inputs.get("cgt_asset_category", "Other"),
                "cgt_new_residential_method": scenario_inputs.get("cgt_new_residential_method", "Indexation and 30% minimum tax"),
                "residential_property_enabled": scenario_inputs.get("residential_property_enabled", False),
                "residential_property_value": scenario_inputs.get("residential_property_value", 0.0),
                "residential_property_loan_balance": scenario_inputs.get("residential_property_loan_balance", 0.0),
                "main_residence_value": scenario_inputs.get("main_residence_value", 0.0),
                "main_residence_loan_balance": scenario_inputs.get("main_residence_loan_balance", 0.0),
                "investment_deductible_debt_balance": scenario_inputs.get("investment_deductible_debt_balance", 0.0),
                "residential_property_gross_rent": scenario_inputs.get("residential_property_gross_rent", 0.0),
                "residential_property_operating_expenses": scenario_inputs.get("residential_property_operating_expenses", 0.0),
                "residential_property_interest_rate": scenario_inputs.get("residential_property_interest_rate", 0.0),
                "residential_property_acquired_before_budget_time": scenario_inputs.get("residential_property_acquired_before_budget_time", False),
                "residential_property_is_new_build": scenario_inputs.get("residential_property_is_new_build", False),
                "discretionary_trust_enabled": scenario_inputs.get("discretionary_trust_enabled", False),
                "discretionary_trust_balance": scenario_inputs.get("discretionary_trust_balance", 0.0),
                "discretionary_trust_cost_base": scenario_inputs.get("discretionary_trust_cost_base", 0.0),
                "discretionary_trust_excluded_income_pct": scenario_inputs.get("discretionary_trust_excluded_income_pct", 0.0),
                "discretionary_trust_subject_to_minimum_tax": scenario_inputs.get("discretionary_trust_subject_to_minimum_tax", True),
                "person1_annual_income": scenario_inputs["person1_annual_income"],
                "person2_annual_income": scenario_inputs["person2_annual_income"],
                "annual_living_expenses": scenario_inputs["annual_living_expenses"],
                "retirement_spending": scenario_inputs["retirement_spending"],
                "non_super_ownership_person1": scenario_inputs["non_super_ownership_person1"],
                "inflation_rate": scenario_inputs["inflation_rate"],
                "super_income_return_mean": scenario_inputs["super_income_return_mean"],
                "super_income_return_std": scenario_inputs["super_income_return_std"],
                "super_capital_return_mean": scenario_inputs["super_capital_return_mean"],
                "super_capital_return_std": scenario_inputs["super_capital_return_std"],
                "non_super_income_return_mean": scenario_inputs["non_super_income_return_mean"],
                "non_super_income_return_std": scenario_inputs["non_super_income_return_std"],
                "non_super_capital_return_mean": scenario_inputs["non_super_capital_return_mean"],
                "non_super_capital_return_std": scenario_inputs["non_super_capital_return_std"],
            }
        )

    return pd.DataFrame(rows)



def build_input_summary_df(inputs_by_scenario):
    rows = []

    for scenario_name, scenario_inputs in inputs_by_scenario.items():
        for input_name, input_value in scenario_inputs.items():
            if input_name == "contribution_events":
                continue

            if isinstance(input_value, (list, dict, pd.DataFrame)):
                continue

            rows.append(
                {
                    "scenario": scenario_name,
                    "input_name": input_name,
                    "input_value": input_value,
                }
            )

    return pd.DataFrame(rows)


def build_contribution_schedule_export_df(inputs_by_scenario):
    export_frames = []

    for scenario_name, scenario_inputs in inputs_by_scenario.items():
        events = scenario_inputs.get("contribution_events", [])
        if not events:
            continue

        event_df = pd.DataFrame(events).copy()
        event_df.insert(0, "scenario", scenario_name)
        export_frames.append(event_df)

    if not export_frames:
        return pd.DataFrame(columns=["scenario", "financial_year", "person", "contribution_type", "amount"])

    return pd.concat(export_frames, ignore_index=True)

def format_comparison_df(comparison_df):
    df = comparison_df.copy()
    df["success_rate_label"] = df["success_rate"].map(lambda x: f"{x:.1%}")
    df["median_final_wealth_label"] = df["median_final_wealth"].map(result_aud)
    df["p10_final_wealth_label"] = df["p10_final_wealth"].map(result_aud)
    df["p90_final_wealth_label"] = df["p90_final_wealth"].map(result_aud)
    return df


def format_assumption_display_df(df):
    display_df = df.copy()

    percentage_cols = [
        "non_super_ownership_person1",
        "inflation_rate",
        "super_income_return_mean",
        "super_income_return_std",
        "super_capital_return_mean",
        "super_capital_return_std",
        "non_super_income_return_mean",
        "non_super_income_return_std",
        "non_super_capital_return_mean",
        "non_super_capital_return_std",
    ]

    for col in percentage_cols:
        if col in display_df.columns:
            display_df[col] = display_df[col] * 100.0

    return display_df


def build_tax_summary_df(det_df):
    summary = {
        "person1_salary_tax_total": det_df["person1_salary_tax_total"].sum() if "person1_salary_tax_total" in det_df.columns else 0.0,
        "person1_non_super_tax_total": det_df["person1_non_super_tax_total"].sum() if "person1_non_super_tax_total" in det_df.columns else 0.0,
        "person1_division_293_tax": det_df["person1_division_293_tax"].sum() if "person1_division_293_tax" in det_df.columns else 0.0,
        "person1_total_personal_tax": det_df["person1_personal_tax_total"].sum() if "person1_personal_tax_total" in det_df.columns else 0.0,
        "person2_salary_tax_total": det_df["person2_salary_tax_total"].sum() if "person2_salary_tax_total" in det_df.columns else 0.0,
        "person2_non_super_tax_total": det_df["person2_non_super_tax_total"].sum() if "person2_non_super_tax_total" in det_df.columns else 0.0,
        "person2_division_293_tax": det_df["person2_division_293_tax"].sum() if "person2_division_293_tax" in det_df.columns else 0.0,
        "person2_total_personal_tax": det_df["person2_personal_tax_total"].sum() if "person2_personal_tax_total" in det_df.columns else 0.0,
        "total_super_contributions_tax": det_df["total_super_contributions_tax"].sum() if "total_super_contributions_tax" in det_df.columns else 0.0,
        "total_division_293_tax": det_df["total_division_293_tax"].sum() if "total_division_293_tax" in det_df.columns else 0.0,
        "total_super_earnings_tax": det_df["total_super_earnings_tax"].sum() if "total_super_earnings_tax" in det_df.columns else 0.0,
        "total_tax_paid": det_df["total_tax_paid"].sum() if "total_tax_paid" in det_df.columns else 0.0,
    }

    return pd.DataFrame(
        {
            "tax_component": list(summary.keys()),
            "amount": list(summary.values()),
        }
    )


def build_adviser_cashflow_df(det_df):
    df = det_df.copy()

    def safe_col(name):
        return df[name] if name in df.columns else 0.0

    df["withdrawal"] = (
        safe_col("non_super_withdrawal")
        + safe_col("total_minimum_pension_drawdown")
        + safe_col("total_extra_super_withdrawal")
    )

    df["cgt"] = (
        safe_col("non_super_realised_capital_gain")
        + safe_col("person1_super_realised_capital_gain")
        + safe_col("person2_super_realised_capital_gain")
    )

    df["tax"] = safe_col("total_tax_paid")

    df["net_cash"] = (
        safe_col("household_net_income")
        + safe_col("total_minimum_pension_drawdown")
        + safe_col("total_extra_super_withdrawal")
        + safe_col("cash_reserve_withdrawal")
        + safe_col("non_super_withdrawal")
        + safe_col("residential_property_sale_proceeds")
        - safe_col("total_cash_contributions")
        - safe_col("non_deductible_scheduled_loan_payment")
        - safe_col("investment_deductible_scheduled_loan_payment")
        - safe_col("main_residence_scheduled_loan_payment")
        - safe_col("residential_property_scheduled_principal")
        - safe_col("non_deductible_principal_repayment")
        - safe_col("deductible_principal_repayment")
        - safe_col("investment_deductible_principal_repayment")
        - safe_col("main_residence_extra_principal_repayment")
        - safe_col("non_deductible_offset_contribution")
        - safe_col("deductible_offset_contribution")
        - safe_col("investment_deductible_offset_contribution")
        - safe_col("main_residence_offset_contribution")
        - safe_col("cash_reserve_top_up")
        - safe_col("surplus_cash_to_non_super")
        - safe_col("non_super_tax_paid")
        - safe_col("total_super_withdrawal_cgt_tax")
    )

    return df[
        [
            "financial_year_end",
            "withdrawal",
            "cgt",
            "tax",
            "net_cash",
        ]
    ].rename(
        columns={
            "financial_year_end": "Year",
            "withdrawal": "Withdrawal",
            "cgt": "CGT",
            "tax": "Tax",
            "net_cash": "Net Cash",
        }
    )


def build_adviser_cashflow_asset_movement_tax_df(det_df, inputs):
    df = det_df.copy()

    def safe_col(name):
        return df[name] if name in df.columns else 0.0

    opening_net_assets = (
        safe_col("opening_non_super_balance")
        + safe_col("opening_cash_reserve_balance")
        + safe_col("opening_person1_accum_super_balance")
        + safe_col("opening_person1_pension_super_balance")
        + safe_col("opening_person2_accum_super_balance")
        + safe_col("opening_person2_pension_super_balance")
        + safe_col("opening_residential_property_value")
        + safe_col("opening_main_residence_value")
        + safe_col("opening_discretionary_trust_balance")
        + safe_col("opening_non_deductible_offset_balance")
        + safe_col("opening_deductible_offset_balance")
        + safe_col("opening_main_residence_offset_balance")
        + safe_col("opening_investment_deductible_offset_balance")
        - safe_col("opening_residential_property_loan_balance")
        - safe_col("opening_main_residence_loan_balance")
        - safe_col("opening_non_deductible_debt_balance")
        - safe_col("opening_investment_deductible_debt_balance")
    )

    closing_net_assets = safe_col("total_wealth")
    investment_earnings = (
        safe_col("non_super_earnings")
        + safe_col("person1_accum_earnings")
        + safe_col("person1_pension_earnings")
        + safe_col("person2_accum_earnings")
        + safe_col("person2_pension_earnings")
    )
    total_withdrawals = (
        safe_col("non_super_withdrawal")
        + safe_col("total_minimum_pension_drawdown")
        + safe_col("total_extra_super_withdrawal")
    )
    total_income_tax = (
        safe_col("person1_personal_tax_total")
        + safe_col("person2_personal_tax_total")
        + safe_col("total_division_293_tax")
        + safe_col("total_discretionary_trust_minimum_tax")
    )

    movement_df = pd.DataFrame({
        "Year": safe_col("financial_year_end"),
        "Opening Net Assets": opening_net_assets,
        "Employment Income": safe_col("household_gross_income"),
        "Investment Earnings": investment_earnings,
        "Residential Property Net Cashflow": safe_col("residential_property_net_cashflow"),
        "Discretionary Trust Net Income": safe_col("discretionary_trust_net_income"),
        "Total Income": safe_col("household_gross_income") + investment_earnings,
        "Household Spending": safe_col("spending"),
        "Cash Contributions": safe_col("total_cash_contributions"),
        "Non-deductible Interest": safe_col("non_deductible_debt_interest"),
        "Other Deductible Investment Interest": safe_col("investment_deductible_debt_interest"),
        "Main Residence Loan Payment": safe_col("main_residence_scheduled_loan_payment"),
        "Other Non-deductible Investment Loan Payment": safe_col("non_deductible_scheduled_loan_payment"),
        "Other Deductible Investment Loan Payment": safe_col("investment_deductible_scheduled_loan_payment"),
        "Investment Property Scheduled Principal": safe_col("residential_property_scheduled_principal"),
        "Non-deductible Principal Repayment": safe_col("non_deductible_principal_repayment"),
        "Deductible Principal Repayment": safe_col("deductible_principal_repayment"),
        "Other Deductible Investment Principal Repayment": safe_col("investment_deductible_principal_repayment"),
        "Main Residence Extra Principal Repayment": safe_col("main_residence_extra_principal_repayment"),
        "Non-deductible Offset Contribution": safe_col("non_deductible_offset_contribution"),
        "Deductible Offset Contribution": safe_col("deductible_offset_contribution"),
        "Minimum Pension Drawdown": safe_col("total_minimum_pension_drawdown"),
        "Non-Super Withdrawal": safe_col("non_super_withdrawal"),
        "Extra Super Withdrawal": safe_col("total_extra_super_withdrawal"),
        "Total Withdrawals": total_withdrawals,
        "P1 Total Income Tax": safe_col("person1_personal_tax_total"),
        "P1 Division 293 Tax": safe_col("person1_division_293_tax"),
        "P2 Total Income Tax": safe_col("person2_personal_tax_total"),
        "P2 Division 293 Tax": safe_col("person2_division_293_tax"),
        "CGT Minimum-Tax Top-Up": safe_col("total_cgt_minimum_tax"),
        "Trustee Minimum Tax (Draft)": safe_col("total_discretionary_trust_minimum_tax"),
        "Closing Residential Property Equity": safe_col("residential_property_net_equity"),
        "Closing Main Residence Equity": safe_col("main_residence_net_equity"),
        "Closing Trust Balance": safe_col("ending_discretionary_trust_balance"),
        "Total Income Tax Per Household": total_income_tax,
        "Super Contributions Tax": safe_col("total_super_contributions_tax"),
        "Super Earnings Tax": safe_col("total_super_earnings_tax"),
        "Super Withdrawal CGT Tax": safe_col("total_super_withdrawal_cgt_tax"),
        "Total Tax Paid": safe_col("total_tax_paid"),
        "Surplus Cash to Non-Super": safe_col("surplus_cash_to_non_super"),
        "Closing Non-deductible Debt": safe_col("non_deductible_debt_balance"),
        "Closing Deductible Debt": safe_col("residential_property_loan_balance"),
        "Closing Main Residence Loan": safe_col("main_residence_loan_balance"),
        "Closing Other Deductible Investment Debt": safe_col("investment_deductible_debt_balance"),
        "Closing Non-deductible Offset": safe_col("non_deductible_offset_balance"),
        "Closing Deductible Offset": safe_col("deductible_offset_balance"),
        "Unmet Shortfall": safe_col("unmet_shortfall"),
        "Closing Net Assets": closing_net_assets,
        "Net Asset Movement": closing_net_assets - opening_net_assets,
    })

    if is_one_person_inputs(inputs):
        movement_df = movement_df.drop(
            columns=["P2 Total Income Tax", "P2 Division 293 Tax"],
            errors="ignore",
        )

    return movement_df


def build_residential_trust_tax_detail_df(det_df):
    df = det_df.copy()

    def safe_col(name):
        return df[name] if name in df.columns else 0.0

    return pd.DataFrame({
        "Year": safe_col("financial_year_end"),
        "Property Restriction Applies": safe_col("residential_property_restriction_applies"),
        "Gross Rent": safe_col("residential_property_gross_rent"),
        "Property Deductions": safe_col("residential_property_total_deductions"),
        "Property Net Cashflow": safe_col("residential_property_net_cashflow"),
        "Taxable Rental Income": safe_col("residential_property_taxable_income"),
        "Current Quarantined Loss": safe_col("residential_property_current_year_quarantined_loss"),
        "Quarantined Loss Used": safe_col("residential_property_quarantined_loss_used"),
        "Closing Quarantined Loss": safe_col("closing_residential_property_quarantined_loss"),
        "Property Net Equity": safe_col("residential_property_net_equity"),
        "Opening Trust Balance": safe_col("opening_discretionary_trust_balance"),
        "Opening Trust Cost Base": safe_col("opening_discretionary_trust_cost_base"),
        "Trust Net Income": safe_col("discretionary_trust_net_income"),
        "Trust Excluded Income": safe_col("discretionary_trust_excluded_income"),
        "Trust Excluded Income %": safe_col("discretionary_trust_excluded_income_pct"),
        "Trust Minimum-Tax Income": safe_col("discretionary_trust_minimum_tax_income"),
        "Trustee Minimum Tax (Draft)": safe_col("discretionary_trust_trustee_minimum_tax"),
        "P1 Trust Credit": safe_col("person1_trust_tax_credit"),
        "P2 Trust Credit": safe_col("person2_trust_tax_credit"),
        "Closing Trust Balance": safe_col("ending_discretionary_trust_balance"),
        "Closing Trust Cost Base": safe_col("ending_discretionary_trust_cost_base"),
    })


def build_cgt_validation_df(det_df, inputs):
    df = det_df.copy()

    def safe_col(name):
        return df[name] if name in df.columns else 0.0

    validation_df = pd.DataFrame(
        {
            "Year": df["financial_year_end"] if "financial_year_end" in df.columns else range(len(df)),
            "P1 Age": safe_col("person1_age"),
            "P1 Started Pension This Year": safe_col("person1_started_pension_this_year"),
            "P1 Has Started Pension": safe_col("person1_has_started_pension"),
            "P1 Opening Accum Balance": safe_col("opening_person1_accum_super_balance"),
            "P1 Opening Pension Balance": safe_col("opening_person1_pension_super_balance"),
            "P1 Ending Accum Balance": safe_col("ending_person1_accum_super_balance"),
            "P1 Ending Pension Balance": safe_col("ending_person1_pension_super_balance"),
            "P1 Transfer to Pension": safe_col("person1_transfer_to_pension"),
            "P1 Total Net Super Contribution": safe_col("person1_total_net_super_contribution"),
            "P1 Super Realised CGT": safe_col("person1_super_realised_capital_gain"),
            "Non-Super Realised Gain": safe_col("non_super_realised_capital_gain"),
            "Deferred Pre-2027 Gain": safe_col("non_super_deferred_pre_2027_gain"),
            "Post-2027 Real Gain": safe_col("non_super_post_2027_real_gain"),
            "Taxable Non-Super Gain": safe_col("non_super_discounted_taxable_capital_gain"),
            "Minimum-Tax Capital Gain": safe_col("non_super_minimum_tax_capital_gain"),
            "CGT Minimum-Tax Top-Up": safe_col("total_cgt_minimum_tax"),
            "Indexation Uplift": safe_col("non_super_indexation_uplift"),
            "Capital Losses Applied": safe_col("non_super_capital_losses_applied"),
            "Closing Capital Losses": safe_col("ending_non_super_capital_losses"),
            "Closing Indexed Cost Base": safe_col("ending_non_super_indexed_cost_base"),
            "CGT Calculation Method": safe_col("non_super_cgt_calculation_method"),
            "Super Withdrawal CGT Tax": safe_col("total_super_withdrawal_cgt_tax"),
            "P1 Pension Earnings Tax": safe_col("person1_pension_earnings_tax"),
            "Super Earnings Tax": safe_col("total_super_earnings_tax"),
        }
    )

    if not is_one_person_inputs(inputs):
        validation_df.insert(2, "P2 Age", safe_col("person2_age"))
        validation_df.insert(4, "P2 Started Pension This Year", safe_col("person2_started_pension_this_year"))
        validation_df.insert(6, "P2 Has Started Pension", safe_col("person2_has_started_pension"))
        validation_df["P2 Opening Accum Balance"] = safe_col("opening_person2_accum_super_balance")
        validation_df["P2 Opening Pension Balance"] = safe_col("opening_person2_pension_super_balance")
        validation_df["P2 Ending Accum Balance"] = safe_col("ending_person2_accum_super_balance")
        validation_df["P2 Ending Pension Balance"] = safe_col("ending_person2_pension_super_balance")
        validation_df["P2 Transfer to Pension"] = safe_col("person2_transfer_to_pension")
        validation_df["P2 Total Net Super Contribution"] = safe_col("person2_total_net_super_contribution")
        validation_df["P2 Super Realised CGT"] = safe_col("person2_super_realised_capital_gain")
        validation_df["P2 Pension Earnings Tax"] = safe_col("person2_pension_earnings_tax")

    return validation_df


def build_pension_tax_free_summary_df(det_df, inputs):
    df = det_df.copy()

    def safe_col(name):
        return df[name] if name in df.columns else 0.0

    def sum_all(name):
        return df[name].sum() if name in df.columns else 0.0

    pension_phase_mask = (
        (safe_col("ending_person1_pension_super_balance") > 0)
        | (safe_col("person1_transfer_to_pension") > 0)
        | (safe_col("person1_has_started_pension") > 0)
    )
    if not is_one_person_inputs(inputs):
        pension_phase_mask = pension_phase_mask | (
            (safe_col("ending_person2_pension_super_balance") > 0)
            | (safe_col("person2_transfer_to_pension") > 0)
            | (safe_col("person2_has_started_pension") > 0)
        )

    pension_phase_df = df.loc[pension_phase_mask].copy()

    def sum_pension_phase(name):
        return pension_phase_df[name].sum() if name in pension_phase_df.columns else 0.0

    rows = [
        {"check": "Total super withdrawal CGT tax (all years)", "value": sum_all("total_super_withdrawal_cgt_tax")},
        {"check": "Total super earnings tax (all years)", "value": sum_all("total_super_earnings_tax")},
        {"check": "Total super earnings tax (pension phase only)", "value": sum_pension_phase("total_super_earnings_tax")},
        {"check": "Total P1 pension earnings tax", "value": sum_all("person1_pension_earnings_tax")},
        {"check": "Total P1 transfer to pension", "value": sum_all("person1_transfer_to_pension")},
    ]
    if not is_one_person_inputs(inputs):
        rows.extend([
            {"check": "Total P2 pension earnings tax", "value": sum_all("person2_pension_earnings_tax")},
            {"check": "Total P2 transfer to pension", "value": sum_all("person2_transfer_to_pension")},
        ])

    return pd.DataFrame(rows)


def render_assumption_details(df):
    display_df = format_assumption_display_df(df)
    all_one_person = ("household_mode" in display_df.columns) and display_df["household_mode"].eq("One Person").all()
    if all_one_person:
        display_df = display_df[[col for col in display_df.columns if "person2_" not in str(col).lower()]].copy()

    st.subheader(t("Assumption Details", "假设明细"))
    st.dataframe(
        display_df,
        width="stretch",
        column_config={
            "scenario": st.column_config.TextColumn("Scenario"),
            "report_title": st.column_config.TextColumn("Title"),
            "household_mode": st.column_config.TextColumn("Household Mode"),
            "person1_name": st.column_config.TextColumn("Person 1 Name"),
            "person2_name": st.column_config.TextColumn("Person 2 Name"),
            "preset": st.column_config.TextColumn("Preset"),
            "start_financial_year": st.column_config.NumberColumn("Start Financial Year", format="%d"),
            "projection_years": st.column_config.NumberColumn("Projection Years", format="%d"),
            "retirement_spending_trigger": st.column_config.TextColumn("Retirement Spending Trigger"),
            "person1_current_age": st.column_config.NumberColumn("P1 Current Age", format="%d"),
            "person2_current_age": st.column_config.NumberColumn("P2 Current Age", format="%d"),
            "person1_retirement_age": st.column_config.NumberColumn("P1 Retirement Age", format="%d"),
            "person2_retirement_age": st.column_config.NumberColumn("P2 Retirement Age", format="%d"),
            "person1_pension_start_age": st.column_config.NumberColumn("P1 Pension Start Age", format="%d"),
            "person2_pension_start_age": st.column_config.NumberColumn("P2 Pension Start Age", format="%d"),
            "person1_accum_super_balance": st.column_config.NumberColumn("P1 Accum Super", format="$%.0f"),
            "person1_pension_super_balance": st.column_config.NumberColumn("P1 Pension Super", format="$%.0f"),
            "person2_accum_super_balance": st.column_config.NumberColumn("P2 Accum Super", format="$%.0f"),
            "person2_pension_super_balance": st.column_config.NumberColumn("P2 Pension Super", format="$%.0f"),
            "person1_transfer_balance_cap": st.column_config.NumberColumn("P1 TBC", format="$%.0f"),
            "person2_transfer_balance_cap": st.column_config.NumberColumn("P2 TBC", format="$%.0f"),
            "non_super_balance": st.column_config.NumberColumn("Non-Super Balance", format="$%.0f"),
            "person1_annual_income": st.column_config.NumberColumn("P1 Annual Income", format="$%.0f"),
            "person2_annual_income": st.column_config.NumberColumn("P2 Annual Income", format="$%.0f"),
            "annual_living_expenses": st.column_config.NumberColumn("Annual Living Expenses", format="$%.0f"),
            "retirement_spending": st.column_config.NumberColumn("Retirement Spending", format="$%.0f"),
            "non_super_ownership_person1": st.column_config.NumberColumn("P1 Ownership", format="%.0f%%"),
            "inflation_rate": st.column_config.NumberColumn("Inflation", format="%.1f%%"),
            "super_income_return_mean": st.column_config.NumberColumn("Super Income Mean", format="%.1f%%"),
            "super_income_return_std": st.column_config.NumberColumn("Super Income Std", format="%.1f%%"),
            "super_capital_return_mean": st.column_config.NumberColumn("Super Capital Mean", format="%.1f%%"),
            "super_capital_return_std": st.column_config.NumberColumn("Super Capital Std", format="%.1f%%"),
            "non_super_income_return_mean": st.column_config.NumberColumn("Non-Super Income Mean", format="%.1f%%"),
            "non_super_income_return_std": st.column_config.NumberColumn("Non-Super Income Std", format="%.1f%%"),
            "non_super_capital_return_mean": st.column_config.NumberColumn("Non-Super Capital Mean", format="%.1f%%"),
            "non_super_capital_return_std": st.column_config.NumberColumn("Non-Super Capital Std", format="%.1f%%"),
        },
    )


def render_warning_sections(input_warnings_by_scenario, output_warnings_by_scenario, view_mode):
    total_warning_count = sum(
        len(warnings_list)
        for warnings_list in list(input_warnings_by_scenario.values()) + list(output_warnings_by_scenario.values())
    )
    if total_warning_count == 0:
        return

    expander_label = t(
        f"Warnings and review notes ({total_warning_count})",
        f"警告与审阅事项（{total_warning_count}）",
    )

    with st.expander(expander_label, expanded=False):
        if view_mode == "Adviser View":
            for scenario_name, warnings_list in input_warnings_by_scenario.items():
                if warnings_list:
                    st.subheader(t(f"Input Warnings - {scenario_name}", f"输入警告 - {scenario_name}"))
                    for warning in warnings_list:
                        st.warning(warning)

            for scenario_name, warnings_list in output_warnings_by_scenario.items():
                if warnings_list:
                    st.subheader(t(f"Result Warnings - {scenario_name}", f"结果警告 - {scenario_name}"))
                    for warning in warnings_list:
                        st.warning(warning)
        else:
            client_messages = []

            for warnings_list in input_warnings_by_scenario.values():
                client_messages.extend(warnings_list)

            for warnings_list in output_warnings_by_scenario.values():
                client_messages.extend(warnings_list)

            st.subheader(t("Important Notes", "重要提示"))
            for message in client_messages:
                st.warning(message)


def chart_key(chart_type, scenario_name, view_mode, section_name="main"):
    safe_scenario = scenario_name.lower().replace(" ", "_")
    safe_view = view_mode.lower().replace(" ", "_")
    safe_section = section_name.lower().replace(" ", "_")
    return f"{chart_type}_{safe_scenario}_{safe_view}_{safe_section}"


def build_current_result_bundle_from_session_state():
    if st.session_state.comparison_results is None:
        return None

    return {
        "comparison_results": copy.deepcopy(st.session_state.comparison_results),
        "assumption_details_df": None if st.session_state.assumption_details_df is None else st.session_state.assumption_details_df.copy(),
        "input_summary_df": None if st.session_state.input_summary_df is None else st.session_state.input_summary_df.copy(),
        "contribution_schedule_export_df": None if st.session_state.contribution_schedule_export_df is None else st.session_state.contribution_schedule_export_df.copy(),
        "input_warnings_by_scenario": copy.deepcopy(st.session_state.input_warnings_by_scenario),
        "output_warnings_by_scenario": copy.deepcopy(st.session_state.output_warnings_by_scenario),
        "last_run_inputs_by_scenario": copy.deepcopy(st.session_state.last_run_inputs_by_scenario),
        "last_run_random_seed": st.session_state.last_run_random_seed,
    }


def get_active_result_bundle():
    active_name = st.session_state.get("active_result_set_name", "Current Results")
    if active_name == "Current Results":
        return build_current_result_bundle_from_session_state()
    if active_name == "Client Base Scenario":
        return st.session_state.client_base_result_bundle
    return st.session_state.get("saved_result_sets", {}).get(active_name)


def archive_contents(data):
    return decode_client_archive(
        data, max_years=MAX_PROJECTION_YEARS,
        max_simulations=max(SIMULATION_DEPTHS.values()), max_seed=MAX_RANDOM_SEED,
    )


def download_client_archive(input_workbook):
    saved_sets = {
        **st.session_state.saved_result_sets,
        "Current Results": {
            "last_run_random_seed": st.session_state.last_run_random_seed,
            "last_run_inputs_by_scenario": st.session_state.last_run_inputs_by_scenario,
        } if st.session_state.comparison_results is not None else None,
        "Client Base Scenario": st.session_state.client_base_result_bundle,
    }
    runs = {
        name: {"seed": bundle["last_run_random_seed"], "scenarios": bundle["last_run_inputs_by_scenario"]}
        for name, bundle in saved_sets.items() if bundle is not None
    }
    preferences = {key: st.session_state[key] for key in (
        "active_result_set_name", "view_mode", "round_result_amounts", "scenario_mode", "random_seed",
    )}
    data = encode_client_archive(input_workbook, runs, preferences)
    archive_contents(data)
    return data


def replay_archive_run(run):
    scenarios = run["scenarios"]
    seed = run["seed"]
    results = {}
    input_warnings, output_warnings = {}, {}
    for name, inputs in scenarios.items():
        start_year = inputs.get("start_financial_year")
        if type(start_year) is not int or not 2000 <= start_year <= 9999 or validate_inputs(inputs):
            raise ValueError("Invalid saved scenario.")
        result = run_scenario_cached(inputs, seed)
        results[name] = result
        input_warnings[name] = generate_input_warnings(inputs)
        output_warnings[name] = generate_output_warnings(
            result["summary_df"], result["failure_prob_df"], result["det_df"],
        )
    return {
        "comparison_results": results,
        "assumption_details_df": build_assumption_details_df(scenarios),
        "input_summary_df": build_input_summary_df(scenarios),
        "contribution_schedule_export_df": build_contribution_schedule_export_df(scenarios),
        "input_warnings_by_scenario": input_warnings,
        "output_warnings_by_scenario": output_warnings,
        "last_run_inputs_by_scenario": scenarios,
        "last_run_random_seed": seed,
    }


def restore_client_archive():
    uploaded = st.session_state.get(session_control_key("client_archive_uploader"))
    if uploaded is None:
        return
    try:
        workbook, runs, preferences = archive_contents(uploaded.getvalue())
        validate_xlsx_upload(workbook, filename="financial_modelling_current_input.xlsx")
        # Rebuild all snapshots before changing any inputs in the active session.
        restored = {name: replay_archive_run(run) for name, run in runs.items()}
    except (WorkbookUploadError, ValueError, TypeError, KeyError, ArithmeticError, AttributeError, IndexError):
        st.session_state.upload_input_feedback = (False, t(
            "The client file could not be restored. Check that it was exported by this version of the model.",
            "无法恢复客户档案。请确认档案由此版本的模型导出。",
        ))
        return

    source = io.BytesIO(workbook)
    source.name = "financial_modelling_current_input.xlsx"
    ok, message = apply_uploaded_input_workbook(source, preserve_inactive_person=True)
    if not ok:
        st.session_state.upload_input_feedback = (False, message)
        return

    current = restored.pop("Current Results", None)
    baseline = restored.pop("Client Base Scenario", None)
    for key in ("comparison_results", "assumption_details_df", "input_summary_df",
                "contribution_schedule_export_df", "input_warnings_by_scenario",
                "output_warnings_by_scenario", "last_run_inputs_by_scenario", "last_run_random_seed"):
        st.session_state[key] = current[key] if current is not None else None
    st.session_state.client_base_result_bundle = baseline
    st.session_state.saved_result_sets = restored
    requested_view = preferences.get("active_result_set_name")
    available_views = ["Current Results", *restored]
    if baseline is not None:
        available_views.append("Client Base Scenario")
    st.session_state.active_result_set_name = requested_view if requested_view in available_views else "Current Results"
    st.session_state.workspace_mode = "View Results" if current or baseline or restored else "Edit Inputs"
    st.session_state.view_mode = "Client View" if preferences.get("view_mode") == "Client View" else "Adviser View"
    st.session_state.round_result_amounts = preferences.get("round_result_amounts") is True
    editable_seed = preferences.get("random_seed")
    if type(editable_seed) is int and 0 <= editable_seed <= MAX_RANDOM_SEED:
        st.session_state.random_seed = editable_seed
    mode = preferences.get("scenario_mode")
    st.session_state.scenario_mode = mode if mode in (
        "Compare Standard Presets", "Compare Asset Drawdown Strategies", "Compare Debt Repayment Strategies",
    ) else "Single Scenario"
    st.session_state.prepared_pdf_reports = []
    st.session_state.large_expense_draft_error = None
    st.session_state.refresh_result_set_selector = True
    st.session_state.input_import_revision = st.session_state.get("input_import_revision", 0) + 1
    st.session_state.upload_input_feedback = (True, t(
        f"Client file restored. Rebuilt {len(runs)} result sets.",
        f"客户档案已恢复，已重建 {len(runs)} 组结果。",
    ))


def save_current_results_snapshot(snapshot_name):
    current_bundle = build_current_result_bundle_from_session_state()
    if current_bundle is None:
        return False, t("There are no current results to save yet.", "当前还没有可保存的结果。")

    snapshot_name = str(snapshot_name or "").strip()
    if not snapshot_name:
        return False, t("Please enter a name for the saved results.", "请先输入保存结果的名称。")
    if snapshot_name in {"Current Results", "Client Base Scenario"}:
        return False, t("Choose a different name for the saved results.", "请为已保存结果选择其他名称。")

    saved_sets = st.session_state.get("saved_result_sets", {}).copy()
    if snapshot_name in saved_sets:
        return False, t(
            "That result name already exists. Enter a new name to keep both snapshots.",
            "该结果名称已存在。请输入新名称以保留两个快照。",
        )
    saved_sets[snapshot_name] = current_bundle
    st.session_state.saved_result_sets = saved_sets
    st.session_state.active_result_set_name = snapshot_name
    return True, t(f"Saved results as: {snapshot_name}", f"已保存结果：{snapshot_name}")


def rename_saved_results_snapshot(old_name, new_name):
    old_name = str(old_name or "").strip()
    new_name = str(new_name or "").strip()
    if old_name in {"", "Current Results", "Client Base Scenario"}:
        return False, t("Select a saved result to rename.", "请选择一个已保存结果进行重命名。")
    if not new_name:
        return False, t("Please enter a new name.", "请输入新名称。")
    if new_name in {"Current Results", "Client Base Scenario"}:
        return False, t("Choose a different name for the saved results.", "请为已保存结果选择其他名称。")

    saved_sets = copy.deepcopy(st.session_state.get("saved_result_sets", {}))
    if old_name not in saved_sets:
        return False, t("The selected saved result no longer exists.", "所选已保存结果不存在。")
    if new_name != old_name and new_name in saved_sets:
        return False, t("That result name already exists.", "该结果名称已存在。")

    saved_sets[new_name] = saved_sets.pop(old_name)
    st.session_state.saved_result_sets = saved_sets
    if st.session_state.get("active_result_set_name") == old_name:
        st.session_state.active_result_set_name = new_name
    return True, t(f"Renamed to: {new_name}", f"已重命名为：{new_name}")


def _discount_factor_for_year(inputs, financial_year_end, basis_year=None):
    start_fy = int(inputs["start_financial_year"])
    year_index = (max(int(financial_year_end) - start_fy, 0) if basis_year is None
                  else int(financial_year_end) - basis_year)
    return (1 + float(inputs.get("inflation_rate", 0.0))) ** year_index


def _is_currency_like_column(col_name):
    lowered = str(col_name).lower()
    if lowered in {
        "year", "financial_year_end", "person1_age", "person2_age", "year_index",
        "simulation_id", "failed_by_year_count", "total_simulations",
    }:
        return False
    if lowered.endswith("_rate") or lowered.endswith("_probability"):
        return False
    if "age" in lowered:
        return False
    if "success_rate" in lowered:
        return False
    if "probability" in lowered:
        return False
    if lowered.startswith("p") and lowered[1:].isdigit():
        return True
    currency_tokens = [
        "wealth", "balance", "income", "spending", "expenses", "expense", "tax", "cgt",
        "withdrawal", "drawdown", "earnings", "contribution", "cost_base", "cost base",
        "cash", "amount", "cap space", "transfer", "surplus", "shortfall", "value",
        "gain", "loss", "accum", "pension", "equity", "scheduled_loan_payment", "scheduled_principal",
        "principal_repayment", "sale_proceeds", "debt_interest",
    ]
    return any(token in lowered for token in currency_tokens)


def convert_det_df_for_value_mode(det_df, inputs, value_mode, *, basis_year=None):
    df = det_df.copy()
    if value_mode == "Future Value" or df.empty:
        return df
    if "financial_year_end" not in df.columns:
        return df

    discount_factors = df["financial_year_end"].apply(lambda fy: _discount_factor_for_year(inputs, fy, basis_year))
    for col in df.columns:
        if col == "financial_year_end":
            continue
        if pd.api.types.is_bool_dtype(df[col]):
            continue
        if not pd.api.types.is_numeric_dtype(df[col]):
            continue
        if _is_currency_like_column(col):
            df[col] = df[col] / discount_factors
    return df


def convert_percentile_df_for_value_mode(percentile_df, inputs, value_mode, *, basis_year=None):
    df = percentile_df.copy()
    if value_mode == "Future Value" or df.empty or "financial_year_end" not in df.columns:
        return df
    discount_factors = df["financial_year_end"].apply(lambda fy: _discount_factor_for_year(inputs, fy, basis_year))
    for col in ["p10", "p50", "p90"]:
        if col in df.columns:
            df[col] = df[col] / discount_factors
    return df


def convert_summary_df_for_value_mode(summary_df, inputs, value_mode, *, basis_year=None):
    df = summary_df.copy()
    if value_mode == "Future Value" or df.empty or "final_wealth" not in df.columns:
        return df
    projection_horizon_end = int(inputs["start_financial_year"]) + int(inputs["projection_years"]) - 1
    discount_factor = _discount_factor_for_year(inputs, projection_horizon_end, basis_year)
    df["final_wealth"] = df["final_wealth"] / discount_factor
    return df


def display_value_label(value_mode):
    return t("Present Value", "现值") if value_mode == "Present Value" else t("Future Value", "终值")


def require_finite_projection(*frames):
    for frame in frames:
        if not np.isfinite(frame.select_dtypes(include="number").to_numpy(dtype=float)).all():
            raise ArithmeticError("Projection contains non-finite numeric values")


@st.cache_data(show_spinner=False, max_entries=20)
def run_scenario_cached(scenario_inputs, random_seed, cache_version="performance_v2"):
    # Streamlit caches this by input content, so switching view/language/PV/FV does not recalculate.
    det_df = run_deterministic_projection(scenario_inputs)
    require_finite_projection(det_df)
    summary_df, all_paths_df = run_monte_carlo(
        scenario_inputs,
        random_seed=int(random_seed),
    )
    require_finite_projection(summary_df, all_paths_df)
    percentile_df = build_percentile_table(all_paths_df)
    failure_prob_df = build_failure_probability_by_age(all_paths_df)

    success_rate = summary_df["success"].mean()
    median_final_wealth = summary_df["final_wealth"].median()
    p10_final_wealth = summary_df["final_wealth"].quantile(0.10)
    p90_final_wealth = summary_df["final_wealth"].quantile(0.90)

    return {
        "inputs": scenario_inputs,
        "det_df": det_df,
        "summary_df": summary_df,
        # Deliberately do not keep all_paths_df in session; it is large and only needed to build summaries.
        "all_paths_df": None,
        "percentile_df": percentile_df,
        "failure_prob_df": failure_prob_df,
        "success_rate": success_rate,
        "median_final_wealth": median_final_wealth,
        "p10_final_wealth": p10_final_wealth,
        "p90_final_wealth": p90_final_wealth,
    }


@st.cache_data(show_spinner=False, max_entries=40)
def run_deterministic_what_if_cached(scenario_inputs, cache_version="results_story_v1"):
    det_df = run_deterministic_projection(scenario_inputs)
    require_finite_projection(det_df)
    return det_df


def aud(value):
    amount = round(float(value), 2)
    return f"{'-' if amount < 0 else ''}${abs(amount):,.2f}"


def result_amount(value, decimals=0):
    if st.session_state.get("round_result_amounts", False):
        return round_aud_to_ten_thousand(value)
    return round(float(value), decimals)


def result_aud(value, decimals=0):
    if pd.isna(value):
        return "—"
    amount = result_amount(value, decimals)
    places = 0 if st.session_state.get("round_result_amounts", False) else decimals
    return f"{'-' if amount < 0 else ''}${abs(amount):,.{places}f}"


def stage_amount(value):
    if not math.isfinite(value):
        return t("Out of range", "超出范围")
    return f"${value:.3g}" if abs(value) >= 1_000_000_000_000 else f"${value:,.0f}"


def round_result_table(frame, amount_columns):
    if not st.session_state.get("round_result_amounts", False):
        return frame
    rounded = frame.copy()
    for column in amount_columns:
        rounded[column] = frame[column].map(round_aud_to_ten_thousand, na_action="ignore")
    return rounded


def plot_result_chart(fig, *, monetary_y=False, client_base=None, comparison_metric=None, years=None,
                      reference_value=None, **kwargs):
    if (client_base is not None and comparison_metric is not None) or reference_value is not None:
        add_client_base_overlay(
            fig, client_base, comparison_metric, t("Client Base Scenario", "客户基础情景"), years,
            reference_value=reference_value,
        )
    if st.session_state.get("round_result_amounts", False):
        round_currency_hover(fig, monetary_y=monetary_y)
    st.plotly_chart(fig, **kwargs)


def result_value_caption(value_mode):
    st.caption(t("Projection amounts are in start-year dollars (present value).", "预测金额以起始财年的购买力表示（现值）。")
               if value_mode == "Present Value" else
               t("Projection amounts are in dollars of the year shown (future value).", "预测金额以对应财年的货币价值表示（终值）。"))
    if st.session_state.get("round_result_amounts", False):
        st.caption(t(
            "Amounts are rounded individually to the nearest $10,000. Displayed components may differ from the rounded total.",
            "各项金额分别就近取整到整万澳元，显示的分项相加可能与取整后的合计不同。",
        ))


def render_deterministic_what_if(selected_result, display_det_df, value_mode, widget_scope, client_base=None):
    inputs = selected_result["inputs"]
    base_current_spending = float(inputs["annual_living_expenses"])
    base_retirement_spending = float(inputs["retirement_spending"])

    st.subheader(t("Deterministic plan comparison", "确定性规划比较"))
    st.caption(t(
        "Compare the current base plan with an adjusted deterministic path. Expand the assumptions only when you want to explore a change.",
        "将当前基准方案与调整后的确定性路径进行比较。仅在需要探索变化时展开假设。",
    ))

    shift_key = f"det_what_if_shift_{widget_scope}"
    current_spending_key = f"det_what_if_current_spending_{widget_scope}"
    spending_key = f"det_what_if_spending_{widget_scope}"
    return_key = f"det_what_if_return_{widget_scope}"

    def reset_controls():
        st.session_state[shift_key] = 0
        st.session_state[current_spending_key] = base_current_spending
        st.session_state[spending_key] = base_retirement_spending
        st.session_state[return_key] = 0.0

    def spending_points(base_value):
        return sorted({base_value} | {
            max(int(round(base_value * factor / 1000.0) * 1000), 0)
            for factor in (0.75, 0.90, 1.10, 1.25)
        })

    current_spending_options = spending_points(base_current_spending)
    retirement_spending_options = spending_points(base_retirement_spending)
    current_spending_default = base_current_spending
    retirement_spending_default = base_retirement_spending
    adjustable_ages = adjustable_retirement_ages(inputs)
    shift_options = [
        shift for shift in (-3, 0, 3)
        if shift == 0 or (adjustable_ages and all(
            current <= retirement + shift <= MAX_MODEL_AGE
            for current, retirement in adjustable_ages.values()
        ))
    ]
    if st.session_state.get(shift_key, 0) not in shift_options:
        st.session_state[shift_key] = 0
    nominal_factor = (1 + inputs["inflation_rate"]) / 100
    return_options = [
        change for change in (-2.0, -1.0, 0.0, 1.0, 2.0)
        if change == 0.0 or all(
            inputs.get(capital, 0.0) + change * nominal_factor > -1
            for _, capital in RETURN_RATE_GROUPS
        )
    ]
    if st.session_state.get(return_key, 0.0) not in return_options:
        st.session_state[return_key] = 0.0

    with st.expander(t("Adjust deterministic assumptions", "调整确定性假设"), expanded=False):
        retirement_shift = st.segmented_control(
            t("Household retirement timing", "家庭退休时间"),
            options=shift_options,
            format_func=lambda value: {
                -3: t("3 years earlier", "提前 3 年"),
                0: t("Base timing", "基准时间"),
                3: t("3 years later", "推迟 3 年"),
            }[value],
            default=0,
            key=shift_key,
            width="stretch",
        )
        if len(shift_options) < 3:
            st.caption(t(
                "Retirement timing can move within the model's age limits. Past retirement dates stay fixed.",
                "退休时间只能在模型允许的年龄范围内调整。已经发生的退休日期保持不变。",
            ))
        current_spending = st.select_slider(
            t("Annual current spending", "当前年度支出"),
            options=current_spending_options,
            value=current_spending_default,
            format_func=aud,
            key=current_spending_key,
            disabled=len(current_spending_options) == 1,
        )
        retirement_spending = st.select_slider(
            t("Annual retirement spending", "退休年度支出"),
            options=retirement_spending_options,
            value=retirement_spending_default,
            format_func=aud,
            key=spending_key,
            disabled=len(retirement_spending_options) == 1,
        )
        net_return_delta_pct = st.select_slider(
            t("Net return after inflation change", "扣除通胀后的净回报变化"),
            options=return_options,
            value=0.0,
            format_func=lambda value: f"{value:+.1f}%",
            key=return_key,
        )
        if len(return_options) < 5:
            st.caption(t(
                "Available changes keep each modelled capital return above −100%.",
                "可选的调整幅度会让各项资产的资本回报率保持在 −100% 以上。",
            ))

        st.button(
            t("Reset to base plan", "恢复基准方案"),
            icon=":material/refresh:",
            on_click=reset_controls,
            key=f"det_what_if_reset_{widget_scope}",
            width="stretch",
        )

    adjusted_inputs = build_deterministic_what_if_inputs(
        inputs,
        retirement_year_shift=retirement_shift or 0,
        current_spending=current_spending,
        retirement_spending=retirement_spending,
        investment_return_delta=net_return_delta_pct / 100.0,
    )
    try:
        adjusted_det_df = run_deterministic_what_if_cached(adjusted_inputs)
    except ArithmeticError:
        st.error(t(
            "The adjusted assumptions exceed the supported calculation range. Reduce the amounts or returns and try again.",
            "调整后的假设超出可计算范围。请降低金额或回报率后重试。",
        ))
        return None
    display_adjusted_det_df = convert_det_df_for_value_mode(adjusted_det_df, adjusted_inputs, value_mode)
    summary = summarise_deterministic_what_if(
        display_det_df,
        display_adjusted_det_df,
        inputs,
        adjusted_inputs,
    )

    with st.container(border=True):
        final_delta = result_amount(summary["final_wealth_delta"])
        if summary["final_wealth_delta"] == 0:
            comparison_headline = t(
                "The base and adjusted plans have the same final wealth.",
                "基准方案与调整方案的期末财富相同。",
            )
        elif final_delta == 0:
            comparison_headline = t(
                "The final wealth difference rounds to $0.",
                "基准方案与调整方案的期末财富差额取整后为 $0。",
            )
        else:
            direction = t("more", "增加") if final_delta > 0 else t("less", "减少")
            comparison_headline = t(
                f"At the end of the projection, the adjusted plan has ${abs(final_delta):,.0f} {direction} wealth than the base plan.",
                f"预测期末，调整方案的财富比基准方案{direction} ${abs(final_delta):,.0f}。",
            )
        st.markdown(f"**{comparison_headline}**")

        def comparison_card_html(label, value, delta=None, note=None):
            displayed_delta = result_amount(delta) if delta is not None else 0
            if displayed_delta == 0:
                comparison_html = ""
            else:
                delta_class = " is-negative" if delta < 0 else ""
                arrow = "↓" if delta < 0 else "↑"
                comparison_html = (
                    f'<div class="det-comparison-card__delta{delta_class}">'
                    f'{arrow}&nbsp;{"+" if displayed_delta > 0 else "−"}{result_aud(abs(displayed_delta))}</div>'
                )
            display_value = result_aud(value) if value is not None else t("Unavailable", "不适用")
            note_html = f'<div class="det-comparison-card__reference">{note}</div>' if note else ""
            return (
                '<div class="det-comparison-card">'
                '<div class="det-comparison-card__content"><div>'
                f'<div class="det-comparison-card__label">{label}</div>'
                f'<div class="det-comparison-card__value">{display_value}</div>'
                f'{note_html}</div>{comparison_html}</div></div>'
            )

        retirement_year = summary["adjusted_retirement_year"]
        retirement_note = f"FY{retirement_year}"
        if summary["adjusted_retirement_wealth"] is None:
            retirement_note = (
                t(f"Already retired at projection start (FY{retirement_year})", f"预测开始前已退休（FY{retirement_year}）")
                if retirement_year < display_adjusted_det_df["financial_year_end"].iloc[0]
                else t(f"Outside the projection (FY{retirement_year})", f"退休年份超出预测期（FY{retirement_year}）")
            )
        st.markdown(
            '<div class="det-comparison-card-group"><div class="det-comparison-card-grid">'
            + comparison_card_html(
                t("Adjusted final wealth", "调整方案期末财富"),
                summary["adjusted_final_wealth"],
                summary["final_wealth_delta"],
            )
            + comparison_card_html(
                t("Base final wealth", "基准方案期末财富"),
                summary["baseline_final_wealth"],
            )
            + comparison_card_html(
                t("Wealth at adjusted retirement", "调整后退休时财富"),
                summary["adjusted_retirement_wealth"],
                summary["retirement_wealth_delta"],
                note=retirement_note,
            )
            + '</div></div>',
            unsafe_allow_html=True,
        )

        comparison_df = build_deterministic_what_if_frame(
            display_det_df,
            display_adjusted_det_df,
            baseline_label=t("Base plan", "基准方案"),
            adjusted_label=t("Adjusted plan", "调整方案"),
        )
        comparison_fig = create_deterministic_what_if_chart(
            comparison_df,
            {**adjusted_inputs, "ui_language": st.session_state.ui_language},
            t("Base plan vs adjusted plan", "基准方案与调整方案"),
            composition_df=display_adjusted_det_df,
        )
        plot_result_chart(
            comparison_fig,
            client_base=client_base, comparison_metric="wealth", years=display_det_df["financial_year_end"],
            width="stretch",
            key=f"deterministic_what_if_chart_{widget_scope}",
        )
        with st.expander(t("Explain the plan comparison", "解读方案比较")):
            result_value_caption(value_mode)
            changes = []
            for person, en, zh in (("person1", "Person 1 retirement age", "人物 1 退休年龄"),
                                   ("person2", "Person 2 retirement age", "人物 2 退休年龄")):
                if person == "person2" and inputs.get("household_mode") == "One Person":
                    continue
                key = f"{person}_retirement_age"
                if inputs[key] != adjusted_inputs[key]:
                    changes.append((en, zh, f"{inputs[key]} -> {adjusted_inputs[key]}"))
            change_count = int(bool(changes))
            for key, en, zh in (("annual_living_expenses", "Current annual spending", "当前年度支出"),
                                ("retirement_spending", "Annual retirement spending", "退休年度支出")):
                if inputs[key] != adjusted_inputs[key]:
                    changes.append((en, zh, f"{aud(inputs[key])} -> {aud(adjusted_inputs[key])}"))
                    change_count += 1
            if net_return_delta_pct:
                changes.append(("Real return setting (percentage points)", "实际回报率设置（百分点）", f"{net_return_delta_pct:+.1f}"))
                change_count += 1
            if changes:
                st.text("\n".join(f"{t(en, zh)} · {value}" for en, zh, value in changes))
            else:
                st.write(t("The adjustment controls are at their base settings.", "调整项均采用基准设置。"))
            year = int(display_det_df.iloc[-1]["financial_year_end"])
            base = result_aud(summary["baseline_final_wealth"], 2)
            adjusted = result_aud(summary["adjusted_final_wealth"], 2)
            delta = result_aud(summary["final_wealth_delta"], 2)
            st.markdown(t(f"At FY{year}, projected wealth is {base} in the base plan and {adjusted} in the adjusted plan. Difference (adjusted minus base): {delta}.",
                          f"FY{year} 期末，基准方案预测财富为 {base}，调整方案为 {adjusted}。差额（调整减基准）为 {delta}。").replace("$", r"\$"))
            if change_count > 1:
                st.caption(t("This is the combined effect. To isolate one assumption, change it on its own.",
                             "这是多项调整的合计影响。若要核对单项影响，可一次只调整一项。"))
    return {"det_df": display_adjusted_det_df, "summary": summary, "changes": changes}


def render_light_input_badges(base_inputs):
    high_risk_messages = []
    if base_inputs["inflation_rate"] > 0.08:
        high_risk_messages.append(t("⚠️ High inflation assumption", "⚠️ 通胀假设偏高"))
    if base_inputs["super_capital_return_std"] >= 0.18 or base_inputs["non_super_capital_return_std"] >= 0.18:
        high_risk_messages.append(t("⚠️ High volatility assumptions", "⚠️ 波动率假设偏高"))
    if base_inputs["person1_retirement_age"] < 55 or (base_inputs["household_mode"] == "Two People" and base_inputs["person2_retirement_age"] < 55):
        high_risk_messages.append(t("⚠️ Early retirement age", "⚠️ 退休年龄偏早"))
    if base_inputs["number_of_simulations"] < 1000:
        high_risk_messages.append(t("⚠️ Low simulation count", "⚠️ 模拟次数偏低"))
    if base_inputs["non_super_cost_base"] > base_inputs["non_super_balance"]:
        high_risk_messages.append(t("⚠️ Non-super cost base exceeds balance", "⚠️ 非养老金成本基础高于余额"))

    if high_risk_messages:
        st.markdown("  ".join([f"`{msg}`" for msg in high_risk_messages]))


def render_live_input_feedback(base_inputs):
    validation_errors = validate_inputs(base_inputs)
    input_warnings = generate_input_warnings(base_inputs)

    if validation_errors:
        st.error(t("Live input validation found issues.", "即时输入检查发现问题。"))
        for err in validation_errors[:8]:
            st.error(err)

    high_risk_messages = []
    if base_inputs["inflation_rate"] > 0.08:
        high_risk_messages.append(t("⚠️ High inflation assumption", "⚠️ 通胀假设偏高"))
    if base_inputs["super_capital_return_std"] >= 0.18 or base_inputs["non_super_capital_return_std"] >= 0.18:
        high_risk_messages.append(t("⚠️ High volatility assumptions", "⚠️ 波动率假设偏高"))
    if base_inputs["person1_retirement_age"] < 55 or (base_inputs["household_mode"] == "Two People" and base_inputs["person2_retirement_age"] < 55):
        high_risk_messages.append(t("⚠️ Early retirement age", "⚠️ 退休年龄偏早"))
    if base_inputs["number_of_simulations"] < 1000:
        high_risk_messages.append(t("⚠️ Low simulation count", "⚠️ 模拟次数偏低"))
    if base_inputs["non_super_cost_base"] > base_inputs["non_super_balance"]:
        high_risk_messages.append(t("⚠️ Non-super cost base exceeds balance", "⚠️ 非养老金成本基础高于余额"))

    if high_risk_messages:
        st.markdown("  ".join([f"`{msg}`" for msg in high_risk_messages]))

    if input_warnings and not validation_errors:
        with st.expander(t("Live Input Warnings", "即时输入提示"), expanded=False):
            for msg in input_warnings[:8]:
                st.warning(msg)


def render_saved_result_comparison_section(saved_result_sets, value_mode, client_base=None):
    if len(saved_result_sets) < 2:
        return

    st.subheader(t("Compare Two Saved Results", "比较两个已保存结果"))
    st.caption(t("Each saved snapshot keeps its own household mode, assumptions, and displayed value basis.", "每个已保存快照都会保留各自的家庭模式、假设以及显示数值口径。"))

    saved_names = list(saved_result_sets.keys())
    compare_col1, compare_col2 = st.columns(2)
    with compare_col1:
        left_name = st.selectbox(
            t("Saved Result A", "已保存结果 A"),
            options=saved_names,
            key="saved_compare_left",
        )
    with compare_col2:
        right_default_index = 1 if len(saved_names) > 1 else 0
        right_name = st.selectbox(
            t("Saved Result B", "已保存结果 B"),
            options=saved_names,
            index=right_default_index,
            key="saved_compare_right",
        )

    if left_name == right_name:
        st.info(t("Choose two different saved results to compare.", "请选择两个不同的已保存结果进行比较。"))
        return

    left_bundle = saved_result_sets[left_name]
    right_bundle = saved_result_sets[right_name]

    left_results = left_bundle.get("comparison_results", {})
    right_results = right_bundle.get("comparison_results", {})
    if not left_results or not right_results:
        st.info(t("One of the saved results does not contain comparison data.", "其中一个已保存结果不包含比较数据。"))
        return

    left_scenario_name = list(left_results.keys())[0]
    right_scenario_name = list(right_results.keys())[0]
    left_result = left_results[left_scenario_name]
    right_result = right_results[right_scenario_name]

    left_summary_df = convert_summary_df_for_value_mode(left_result["summary_df"], left_result["inputs"], value_mode)
    right_summary_df = convert_summary_df_for_value_mode(right_result["summary_df"], right_result["inputs"], value_mode)

    comparison_rows = [
        {
            "Saved Result": left_name,
            "Scenario": left_scenario_name,
            "Success Rate": left_result["success_rate"],
            "Median Final Wealth": left_summary_df["final_wealth"].median(),
            "P10 Final Wealth": left_summary_df["final_wealth"].quantile(0.10),
            "P90 Final Wealth": left_summary_df["final_wealth"].quantile(0.90),
        },
        {
            "Saved Result": right_name,
            "Scenario": right_scenario_name,
            "Success Rate": right_result["success_rate"],
            "Median Final Wealth": right_summary_df["final_wealth"].median(),
            "P10 Final Wealth": right_summary_df["final_wealth"].quantile(0.10),
            "P90 Final Wealth": right_summary_df["final_wealth"].quantile(0.90),
        },
    ]
    comparison_table = round_result_table(
        pd.DataFrame(comparison_rows),
        ["Median Final Wealth", "P10 Final Wealth", "P90 Final Wealth"],
    )
    st.dataframe(
        comparison_table,
        width="stretch",
        column_config={
            "Success Rate": st.column_config.NumberColumn("Success Rate", format="%.1f%%"),
            "Median Final Wealth": st.column_config.NumberColumn("Median Final Wealth", format="$%.0f"),
            "P10 Final Wealth": st.column_config.NumberColumn("P10 Final Wealth", format="$%.0f"),
            "P90 Final Wealth": st.column_config.NumberColumn("P90 Final Wealth", format="$%.0f"),
        },
    )

    left_det = convert_det_df_for_value_mode(left_result["det_df"], left_result["inputs"], value_mode).copy()
    right_det = convert_det_df_for_value_mode(right_result["det_df"], right_result["inputs"], value_mode).copy()
    left_det["comparison_name"] = left_name
    right_det["comparison_name"] = right_name
    combined = pd.concat([left_det, right_det], ignore_index=True)

    fig = px.line(
        combined,
        x="financial_year_end",
        y="total_wealth",
        color="comparison_name",
        title=t("Saved Results Wealth Comparison", "已保存结果财富对比"),
    )
    fig.update_layout(
        xaxis_title=t("Financial Year", "财政年度"),
        yaxis_title=display_value_label(value_mode),
        hovermode="x unified",
    )
    fig.update_yaxes(tickprefix="$", separatethousands=True)
    plot_result_chart(fig, monetary_y=True, client_base=client_base, comparison_metric="wealth",
                      years=sorted(combined["financial_year_end"].unique()), width="stretch", key="saved_results_compare_chart")


def get_missing_validation_columns(det_df, inputs):
    required_cols = [
        "financial_year_end",
        "person1_age",
        "person1_started_pension_this_year",
        "person1_has_started_pension",
        "opening_person1_accum_super_balance",
        "opening_person1_pension_super_balance",
        "ending_person1_accum_super_balance",
        "ending_person1_pension_super_balance",
        "person1_transfer_to_pension",
        "person1_total_net_super_contribution",
        "person1_super_realised_capital_gain",
        "total_super_withdrawal_cgt_tax",
        "person1_pension_earnings_tax",
        "total_super_earnings_tax",
    ]
    if not is_one_person_inputs(inputs):
        required_cols.extend([
            "person2_age",
            "person2_started_pension_this_year",
            "person2_has_started_pension",
            "opening_person2_accum_super_balance",
            "opening_person2_pension_super_balance",
            "ending_person2_accum_super_balance",
            "ending_person2_pension_super_balance",
            "person2_transfer_to_pension",
            "person2_total_net_super_contribution",
            "person2_super_realised_capital_gain",
            "person2_pension_earnings_tax",
        ])
    return [col for col in required_cols if col not in det_df.columns]


def build_adviser_debug_df(det_df, inputs):
    df = det_df.copy()

    def safe_col(name):
        return df[name] if name in df.columns else 0.0

    debug_df = pd.DataFrame(
        {
            "Year": safe_col("financial_year_end"),
            "P1 Started Pension This Year": safe_col("person1_started_pension_this_year"),
            "P1 Has Started Pension": safe_col("person1_has_started_pension"),
            "P1 Requested Transfer": safe_col("person1_requested_transfer_amount"),
            "P1 Available Cap Space": safe_col("person1_available_cap_space"),
            "P1 Transfer to Pension": safe_col("person1_transfer_to_pension"),
            "P1 Excess Retained in Accum": safe_col("person1_excess_retained_in_accumulation"),
            "P1 Opening Accum": safe_col("opening_person1_accum_super_balance"),
            "P1 Opening Pension": safe_col("opening_person1_pension_super_balance"),
            "P1 Net Super Contribution": safe_col("person1_total_net_super_contribution"),
            "P1 Ending Accum": safe_col("ending_person1_accum_super_balance"),
            "P1 Ending Pension": safe_col("ending_person1_pension_super_balance"),
            "P1 Min Pension Drawdown": safe_col("person1_min_pension_drawdown"),
            "P1 Extra Pension Withdrawal": safe_col("person1_extra_pension_withdrawal"),
            "P1 Pension Earnings Tax": safe_col("person1_pension_earnings_tax"),
            "P1 Super Realised CGT": safe_col("person1_super_realised_capital_gain"),
            "Super Withdrawal CGT Tax": safe_col("total_super_withdrawal_cgt_tax"),
            "Total Super Earnings Tax": safe_col("total_super_earnings_tax"),
        }
    )

    if not is_one_person_inputs(inputs):
        insert_after = list(debug_df.columns).index("P1 Has Started Pension") + 1
        debug_df.insert(insert_after, "P2 Started Pension This Year", safe_col("person2_started_pension_this_year"))
        debug_df.insert(insert_after + 1, "P2 Has Started Pension", safe_col("person2_has_started_pension"))
        debug_df["P2 Requested Transfer"] = safe_col("person2_requested_transfer_amount")
        debug_df["P2 Available Cap Space"] = safe_col("person2_available_cap_space")
        debug_df["P2 Transfer to Pension"] = safe_col("person2_transfer_to_pension")
        debug_df["P2 Excess Retained in Accum"] = safe_col("person2_excess_retained_in_accumulation")
        debug_df["P2 Opening Accum"] = safe_col("opening_person2_accum_super_balance")
        debug_df["P2 Opening Pension"] = safe_col("opening_person2_pension_super_balance")
        debug_df["P2 Net Super Contribution"] = safe_col("person2_total_net_super_contribution")
        debug_df["P2 Ending Accum"] = safe_col("ending_person2_accum_super_balance")
        debug_df["P2 Ending Pension"] = safe_col("ending_person2_pension_super_balance")
        debug_df["P2 Min Pension Drawdown"] = safe_col("person2_min_pension_drawdown")
        debug_df["P2 Extra Pension Withdrawal"] = safe_col("person2_extra_pension_withdrawal")
        debug_df["P2 Pension Earnings Tax"] = safe_col("person2_pension_earnings_tax")
        debug_df["P2 Super Realised CGT"] = safe_col("person2_super_realised_capital_gain")

    return debug_df


# ============================================================
# SECTION: PAGE SETUP
# ============================================================

st.set_page_config(page_title="Retirement Modelling Suite (AU)", page_icon="📊", layout="wide")
inject_jbwere_styles()

if "ui_language" not in st.session_state:
    st.session_state.ui_language = LANGUAGE_EN


# ============================================================
# SECTION: SESSION DEFAULTS
# ============================================================

defaults = {
    "comparison_results": None,
    "saved_result_sets": {},
    "client_base_result_bundle": None,
    "active_result_set_name": "Current Results",
    "workspace_mode": "Edit Inputs",
    "view_mode": "Adviser View",
    "scenario_mode": "Single Scenario",
    "show_assumption_panel": False,
    "show_live_input_checks": False,
    "simulation_depth": "Standard",
    "adviser_result_section": "Overview",
    "prepare_excel_export": False,
    "save_result_name": "",
    "rename_result_name": "",
    "assumption_details_df": None,
    "input_summary_df": None,
    "contribution_schedule_export_df": None,
    "input_warnings_by_scenario": None,
    "output_warnings_by_scenario": None,
    "last_run_inputs_by_scenario": None,
    "last_run_random_seed": None,
    "assumption_preset": "Base Case",
    "value_mode": "Future Value",
    "start_financial_year": 2027,
    "projection_years": 40,
    "retirement_spending_trigger": "Both Retired",
    "household_mode": "Two People",
    **MODULE_DEFAULTS,
    "report_title": "",
    "large_expenses": [],
    "large_expense_editor_version": 0,
    "large_expense_draft_error": None,
    "person1_name": "",
    "person2_name": "",
    "person1_current_age": 45,
    "person2_current_age": 43,
    "person1_retirement_age": 60,
    "person2_retirement_age": 58,
    "person1_pension_start_age": 67,
    "person2_pension_start_age": 65,
    "person1_accum_super_balance": 450000.0,
    "person1_pension_super_balance": 0.0,
    "person2_accum_super_balance": 350000.0,
    "person2_pension_super_balance": 0.0,
    "person1_accum_super_cost_base": 450000.0,
    "person1_pension_super_cost_base": 0.0,
    "person2_accum_super_cost_base": 350000.0,
    "person2_pension_super_cost_base": 0.0,
    "person1_transfer_balance_cap": 2100000.0,
    "person2_transfer_balance_cap": 2100000.0,
    "person1_annual_income": 120000.0,
    "person2_annual_income": 60000.0,
    "non_super_balance": 500000.0,
    "non_super_cost_base": 300000.0,
    "cash_reserve_balance": 50000.0,
    "cash_reserve_floor": 10000.0,
    "cash_reserve_target": 50000.0,
    "main_residence_value": 1500000.0,
    "main_residence_capital_growth_rate": 0.03,
    "main_residence_loan_balance": 0.0,
    "main_residence_interest_rate": 0.06,
    "main_residence_annual_loan_repayment": 0.0,
    "main_residence_offset_balance": 0.0,
    "non_deductible_debt_balance": 0.0,
    "non_deductible_interest_rate": 0.06,
    "non_deductible_annual_repayment": 0.0,
    "non_deductible_offset_balance": 0.0,
    "deductible_offset_balance": 0.0,
    "investment_deductible_debt_balance": 0.0,
    "investment_deductible_interest_rate": 0.06,
    "investment_deductible_annual_repayment": 0.0,
    "investment_deductible_offset_balance": 0.0,
    "surplus_allocation_profile": "Non-deductible Offset > Non-deductible Debt > Deductible Offset > Deductible Debt > Invest",
    "surplus_allocation_order": ["non_deductible_offset", "non_deductible_repayment", "deductible_offset", "deductible_repayment", "non_super"],
    "non_super_estate_reserve": 0.0,
    "property_estate_reserve": 0.0,
    "residential_property_sale_cost_rate": 0.025,
    "withdrawal_order": ["cash", "non_super", "pension", "accumulation", "property"],
    "drawdown_profile": "Cash > Non-super > Pension > Accumulation > Property",
    "cgt_reform_enabled": True,
    "cgt_asset_acquired_before_2027": True,
    "non_super_transition_value_2027": 500000.0,
    "non_super_opening_capital_losses": 0.0,
    "cgt_indexation_rate": 0.03,
    "cgt_asset_category": "Other",
    "cgt_new_residential_method": "Indexation and 30% minimum tax",
    "cgt_held_at_least_12_months": True,
    "cgt_minimum_tax_exempt": False,
    "residential_property_enabled": False,
    "residential_property_value": 0.0,
    "residential_property_loan_balance": 0.0,
    "residential_property_annual_loan_repayment": 0.0,
    "residential_property_gross_rent": 0.0,
    "residential_property_operating_expenses": 0.0,
    "residential_property_interest_rate": 0.06,
    "residential_property_capital_growth_rate": 0.03,
    "residential_property_rent_growth_rate": 0.03,
    "residential_property_expense_growth_rate": 0.03,
    "residential_property_opening_quarantined_loss": 0.0,
    "residential_property_acquired_before_budget_time": False,
    "residential_property_is_new_build": False,
    "residential_property_is_exempt_housing": False,
    "residential_property_ownership_person1_pct": 50.0,
    "discretionary_trust_enabled": False,
    "discretionary_trust_net_income": 0.0,
    "discretionary_trust_excluded_income": 0.0,
    "discretionary_trust_income_growth_rate": 0.03,
    "discretionary_trust_balance": 0.0,
    "discretionary_trust_cost_base": 0.0,
    "discretionary_trust_income_return_mean": 0.02,
    "discretionary_trust_income_return_std": 0.02,
    "discretionary_trust_capital_return_mean": 0.03,
    "discretionary_trust_capital_return_std": 0.08,
    "discretionary_trust_excluded_income_pct": 0.0,
    "discretionary_trust_subject_to_minimum_tax": True,
    "discretionary_trust_ownership_person1_pct": 50.0,
    "annual_living_expenses": 90000.0,
    "retirement_spending": 100000.0,
    "non_super_ownership_person1_pct": 50.0,
    "cgt_discount_rate": 0.50,
    "super_income_return_mean": 0.020,
    "super_income_return_std": 0.020,
    "super_capital_return_mean": 0.040,
    "super_capital_return_std": 0.090,
    "non_super_income_return_mean": 0.020,
    "non_super_income_return_std": 0.020,
    "non_super_capital_return_mean": 0.030,
    "non_super_capital_return_std": 0.080,
    "inflation_rate": 0.030,
    "number_of_simulations": 1000,
    "random_seed": 42,
    "adviser_notes": "",
    "ui_language": LANGUAGE_EN,
    "preset_table_df": get_default_preset_table_df(),
    "contribution_events_df": get_default_contribution_events_df(),
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

# Pension phase is always available. An opening balance of zero represents a
# client who has not commenced a pension yet; future transfers still occur at
# the entered pension start age.
st.session_state.module_pension_enabled = True


def apply_preset_values(preset_name, preset_map):
    preset_values = preset_map[preset_name]
    st.session_state.inflation_rate = preset_values["inflation_rate"]
    st.session_state.super_income_return_mean = preset_values["super_income_return_mean"]
    st.session_state.super_income_return_std = preset_values["super_income_return_std"]
    st.session_state.super_capital_return_mean = preset_values["super_capital_return_mean"]
    st.session_state.super_capital_return_std = preset_values["super_capital_return_std"]
    st.session_state.non_super_income_return_mean = preset_values["non_super_income_return_mean"]
    st.session_state.non_super_income_return_std = preset_values["non_super_income_return_std"]
    st.session_state.non_super_capital_return_mean = preset_values["non_super_capital_return_mean"]
    st.session_state.non_super_capital_return_std = preset_values["non_super_capital_return_std"]

    if "cgt_discount_rate" in preset_values:
        st.session_state.cgt_discount_rate = preset_values["cgt_discount_rate"]


def mark_assumption_settings_custom():
    st.session_state.assumption_preset = "Custom"


# ============================================================
# SECTION: SESSION NORMALISATION
# ============================================================

st.session_state.preset_table_df = ensure_valid_preset_table_df(
    st.session_state.get("preset_table_df")
)

if "active_input_section" not in st.session_state:
    st.session_state.active_input_section = "person1"
if "active_input_stage" not in st.session_state:
    st.session_state.active_input_stage = "current_position"


# ============================================================
# SECTION: INPUT LOCAL STATE
# ============================================================

report_title = st.session_state.report_title
large_expenses = st.session_state.large_expenses
person1_name = st.session_state.person1_name
person2_name = st.session_state.person2_name

start_financial_year = int(st.session_state.start_financial_year)
projection_years = int(st.session_state.projection_years)
retirement_spending_trigger = st.session_state.retirement_spending_trigger
household_mode = st.session_state.household_mode
value_mode = st.session_state.value_mode
workspace_mode = st.session_state.workspace_mode
show_assumption_panel = bool(st.session_state.show_assumption_panel)
show_live_input_checks = bool(st.session_state.show_live_input_checks)
is_one_person_mode = household_mode == "One Person"
module_second_person_enabled = bool(st.session_state.module_second_person_enabled)
module_super_enabled = bool(st.session_state.module_super_enabled)
module_pension_enabled = True
module_non_super_enabled = bool(st.session_state.module_non_super_enabled)
module_property_enabled = bool(st.session_state.module_property_enabled)
module_trust_enabled = bool(st.session_state.module_trust_enabled)
module_cash_surplus_enabled = bool(st.session_state.module_cash_surplus_enabled)
module_investment_debt_enabled = bool(st.session_state.module_investment_debt_enabled)
module_non_deductible_debt_enabled = module_investment_debt_enabled
module_deductible_debt_enabled = module_investment_debt_enabled

person1_current_age = int(st.session_state.person1_current_age)
person2_current_age = int(st.session_state.person2_current_age)
person1_retirement_age = int(st.session_state.person1_retirement_age)
person2_retirement_age = int(st.session_state.person2_retirement_age)
person1_pension_start_age = int(st.session_state.person1_pension_start_age)
person2_pension_start_age = int(st.session_state.person2_pension_start_age)

person1_accum_super_balance = st.session_state.person1_accum_super_balance
person1_pension_super_balance = st.session_state.person1_pension_super_balance
person2_accum_super_balance = st.session_state.person2_accum_super_balance
person2_pension_super_balance = st.session_state.person2_pension_super_balance

person1_accum_super_cost_base = st.session_state.person1_accum_super_cost_base
person1_pension_super_cost_base = st.session_state.person1_pension_super_cost_base
person2_accum_super_cost_base = st.session_state.person2_accum_super_cost_base
person2_pension_super_cost_base = st.session_state.person2_pension_super_cost_base

person1_transfer_balance_cap = st.session_state.person1_transfer_balance_cap
person2_transfer_balance_cap = st.session_state.person2_transfer_balance_cap
person1_annual_income = st.session_state.person1_annual_income
person2_annual_income = st.session_state.person2_annual_income

non_super_balance = st.session_state.non_super_balance
non_super_cost_base = st.session_state.non_super_cost_base
cash_reserve_balance = st.session_state.cash_reserve_balance
cash_reserve_floor = st.session_state.cash_reserve_floor
cash_reserve_target = st.session_state.cash_reserve_target
main_residence_value = st.session_state.main_residence_value
main_residence_capital_growth_rate = st.session_state.main_residence_capital_growth_rate
main_residence_loan_balance = st.session_state.main_residence_loan_balance
main_residence_interest_rate = st.session_state.main_residence_interest_rate
main_residence_annual_loan_repayment = st.session_state.main_residence_annual_loan_repayment
main_residence_offset_balance = st.session_state.main_residence_offset_balance
non_deductible_debt_balance = st.session_state.non_deductible_debt_balance
non_deductible_interest_rate = st.session_state.non_deductible_interest_rate
non_deductible_annual_repayment = st.session_state.non_deductible_annual_repayment
non_deductible_offset_balance = st.session_state.non_deductible_offset_balance
deductible_offset_balance = st.session_state.deductible_offset_balance
investment_deductible_debt_balance = st.session_state.investment_deductible_debt_balance
investment_deductible_interest_rate = st.session_state.investment_deductible_interest_rate
investment_deductible_annual_repayment = st.session_state.investment_deductible_annual_repayment
investment_deductible_offset_balance = st.session_state.investment_deductible_offset_balance
surplus_allocation_profile = st.session_state.surplus_allocation_profile
surplus_allocation_order = list(st.session_state.surplus_allocation_order)
non_super_estate_reserve = st.session_state.non_super_estate_reserve
property_estate_reserve = st.session_state.property_estate_reserve
residential_property_sale_cost_rate = st.session_state.residential_property_sale_cost_rate
drawdown_profile = st.session_state.drawdown_profile
withdrawal_order = list(st.session_state.withdrawal_order)
cgt_reform_enabled = st.session_state.cgt_reform_enabled
cgt_asset_acquired_before_2027 = st.session_state.cgt_asset_acquired_before_2027
non_super_transition_value_2027 = st.session_state.non_super_transition_value_2027
non_super_opening_capital_losses = st.session_state.non_super_opening_capital_losses
cgt_indexation_rate = st.session_state.cgt_indexation_rate
cgt_asset_category = st.session_state.cgt_asset_category
cgt_new_residential_method = st.session_state.cgt_new_residential_method
cgt_held_at_least_12_months = st.session_state.cgt_held_at_least_12_months
cgt_minimum_tax_exempt = st.session_state.cgt_minimum_tax_exempt
residential_property_enabled = st.session_state.residential_property_enabled
residential_property_value = st.session_state.residential_property_value
residential_property_loan_balance = st.session_state.residential_property_loan_balance
residential_property_annual_loan_repayment = st.session_state.residential_property_annual_loan_repayment
residential_property_gross_rent = st.session_state.residential_property_gross_rent
residential_property_operating_expenses = st.session_state.residential_property_operating_expenses
residential_property_interest_rate = st.session_state.residential_property_interest_rate
residential_property_capital_growth_rate = st.session_state.residential_property_capital_growth_rate
residential_property_rent_growth_rate = st.session_state.residential_property_rent_growth_rate
residential_property_expense_growth_rate = st.session_state.residential_property_expense_growth_rate
residential_property_opening_quarantined_loss = st.session_state.residential_property_opening_quarantined_loss
residential_property_acquired_before_budget_time = st.session_state.residential_property_acquired_before_budget_time
residential_property_is_new_build = st.session_state.residential_property_is_new_build
residential_property_is_exempt_housing = st.session_state.residential_property_is_exempt_housing
residential_property_ownership_person1 = st.session_state.residential_property_ownership_person1_pct
discretionary_trust_enabled = st.session_state.discretionary_trust_enabled
discretionary_trust_balance = st.session_state.discretionary_trust_balance
discretionary_trust_cost_base = st.session_state.discretionary_trust_cost_base
discretionary_trust_income_return_mean = st.session_state.discretionary_trust_income_return_mean
discretionary_trust_income_return_std = st.session_state.discretionary_trust_income_return_std
discretionary_trust_capital_return_mean = st.session_state.discretionary_trust_capital_return_mean
discretionary_trust_capital_return_std = st.session_state.discretionary_trust_capital_return_std
discretionary_trust_excluded_income_pct = st.session_state.discretionary_trust_excluded_income_pct
discretionary_trust_net_income = st.session_state.discretionary_trust_net_income
discretionary_trust_excluded_income = st.session_state.discretionary_trust_excluded_income
discretionary_trust_income_growth_rate = st.session_state.discretionary_trust_income_growth_rate
discretionary_trust_subject_to_minimum_tax = st.session_state.discretionary_trust_subject_to_minimum_tax
discretionary_trust_ownership_person1 = st.session_state.discretionary_trust_ownership_person1_pct
annual_living_expenses = st.session_state.annual_living_expenses
retirement_spending = st.session_state.retirement_spending
non_super_ownership_person1 = st.session_state.non_super_ownership_person1_pct
cgt_discount_rate = st.session_state.cgt_discount_rate

super_income_return_mean = st.session_state.super_income_return_mean
super_income_return_std = st.session_state.super_income_return_std
super_capital_return_mean = st.session_state.super_capital_return_mean
super_capital_return_std = st.session_state.super_capital_return_std
non_super_income_return_mean = st.session_state.non_super_income_return_mean
non_super_income_return_std = st.session_state.non_super_income_return_std
non_super_capital_return_mean = st.session_state.non_super_capital_return_mean
non_super_capital_return_std = st.session_state.non_super_capital_return_std
inflation_rate = st.session_state.inflation_rate

number_of_simulations = int(st.session_state.number_of_simulations)
random_seed = int(st.session_state.random_seed)
contribution_events_df = normalise_contribution_events(
    st.session_state.contribution_events_df.copy(),
    household_mode="Two People",
)

# ============================================================
# SECTION: SIDEBAR CONTROLS
# ============================================================

with st.sidebar:
    st.markdown(f"### {t('Controls', '控制面板')}")

    st.radio(
        t("Language", "语言"),
        options=[LANGUAGE_EN, LANGUAGE_CN],
        key="ui_language",
        horizontal=True,
    )

    # This container is populated after the four-stage navigation has been
    # resolved, but it stays here visually: directly below language choice.
    input_editor_slot = st.container(key="sidebar_input_editor")

    st.button(
        t("Clear This Session", "清空本次会话"),
        width="stretch",
        on_click=clear_current_session,
        help=t(
            "Remove all current inputs, uploaded data, simulations and saved result snapshots from this browser session.",
            "清除本次浏览器会话中的所有输入、上传数据、模拟结果及已保存结果快照。",
        ),
    )

    with st.expander(t("Privacy for this session", "本次会话隐私说明"), expanded=False):
        st.caption(t(
            "Inputs and uploaded workbooks are processed for this browser session only. The app has no customer database and does not intentionally retain your data after the session is cleared, refreshed or disconnected. Do not enter identifying information that is unnecessary for the calculation.",
            "输入内容及上传工作簿仅用于本次浏览器会话。本应用不设客户数据库；清空、刷新或断开会话后，不会有意保留你的数据。请勿输入计算并不需要的身份识别信息。",
        ))

    view_mode_options = ["Adviser View", "Client View"]
    view_mode_labels = {
        "Adviser View": t("Adviser View", "顾问视图"),
        "Client View": t("Client View", "客户视图"),
    }
    stored_view_mode = st.session_state.get("view_mode", "Adviser View")
    if stored_view_mode not in view_mode_options:
        stored_view_mode = "Adviser View"
    view_mode_label = st.radio(
        t("View Mode", "视图模式"),
        options=[view_mode_labels[option] for option in view_mode_options],
        index=view_mode_options.index(stored_view_mode),
        horizontal=True,
    )
    view_mode = view_mode_options[
        [view_mode_labels[option] for option in view_mode_options].index(view_mode_label)
    ]
    st.session_state.view_mode = view_mode

    with st.expander(t("Client Modules", "客户模块"), expanded=False):
        st.caption(t(
            "Untick modules that do not apply. Their saved inputs are retained but excluded from calculations, validation, navigation and reports.",
            "取消不适用的模块。已保存输入会保留，但不会进入计算、验证、页面导航和报告。",
        ))
        module_second_person_enabled = st.checkbox(
            t("Second household member", "第二位家庭成员"),
            key="module_second_person_enabled",
        )
        module_super_enabled = st.checkbox(
            t("Super accumulation", "Super 累积账户"),
            key="module_super_enabled",
        )
        st.caption(t(
            "Pension accounts are always active. Enter zero opening pension balance if the client has not started a pension yet; accumulation super will still transfer at the selected pension start age.",
            "Pension 账户为常驻模块。如客户目前尚未开始领取 Pension，请将期初 Pension 余额填为零；Accumulation Super 仍会在所选 Pension 开始年龄转入 Pension。",
        ))
        module_non_super_enabled = st.checkbox(
            t("Non-super investments", "非 Super 投资"),
            key="module_non_super_enabled",
        )
        module_property_enabled = st.checkbox(
            t("Residential investment property", "住宅投资物业"),
            key="module_property_enabled",
        )
        module_trust_enabled = st.checkbox(
            t("Discretionary trust", "Discretionary Trust"),
            key="module_trust_enabled",
        )
        module_cash_surplus_enabled = st.checkbox(
            t("Cash surplus strategy", "现金盈余策略"),
            key="module_cash_surplus_enabled",
        )
        module_investment_debt_enabled = st.checkbox(
            t("Investment debt", "投资债务"),
            key="module_investment_debt_enabled",
            help=t(
                "Covers other deductible and non-deductible investment borrowing. Main-residence and residential-investment-property loans are entered on the Property page.",
                "用于其他可抵扣及不可抵扣投资借款。主住宅及住宅投资物业贷款在“物业”页面输入。",
            ),
        )
        module_non_deductible_debt_enabled = module_investment_debt_enabled
        module_deductible_debt_enabled = module_investment_debt_enabled

    household_mode = "Two People" if module_second_person_enabled else "One Person"
    is_one_person_mode = not module_second_person_enabled
    st.caption(t(
        f"Active modules: {len(active_module_names(st.session_state, is_chinese=is_cn()))}",
        f"已启用模块：{len(active_module_names(st.session_state, is_chinese=is_cn()))}",
    ))

    value_mode = st.radio(
        t("Value Display", "数值显示"),
        options=["Future Value", "Present Value"],
        index=0 if st.session_state.value_mode == "Future Value" else 1,
        horizontal=True,
        format_func=lambda option: {
            "Future Value": t("Future Value", "终值"),
            "Present Value": t("Present Value", "现值"),
        }[option],
        help=t(
            "Present Value discounts displayed monetary outputs back to the starting financial year using the inflation assumption.",
            "现值会按 inflation 假设把显示金额折算回起始财政年度。",
        ),
    )

    st.toggle(
        t("Round displayed amounts to $10,000", "显示金额就近取整到万澳元"),
        key="round_result_amounts",
        help=t(
            "Applies to on-screen summaries, chart tooltips and cash-flow details. Inputs, calculations, PDF and Excel exports retain their usual precision.",
            "适用于页面摘要、图表悬停数值和现金流明细。输入、计算以及 PDF 和 Excel 导出沿用原有精度。",
        ),
    )

    workspace_options = ["Edit Inputs", "View Results"]
    workspace_mode_label = st.radio(
        t("Workspace", "工作区"),
        options=workspace_options,
        index=0 if st.session_state.workspace_mode == "Edit Inputs" else 1,
        horizontal=True,
        format_func=lambda option: {
            "Edit Inputs": t("Edit Inputs", "编辑输入"),
            "View Results": t("View Results", "查看结果"),
        }[option],
        help=t(
            "Use Edit Inputs for faster input changes. Switch to View Results when you want to review charts and tables.",
            "编辑输入时不会反复渲染大型图表和表格，速度更快。需要查看结果时切换到查看结果。",
        ),
    )
    workspace_mode = workspace_mode_label

    show_live_input_checks = st.checkbox(
        t("Live input checks", "即时输入检查"),
        value=bool(st.session_state.show_live_input_checks),
        help=t(
            "Turn this on only when you want full live validation while editing. Keeping it off makes input navigation faster.",
            "只在需要边输入边完整检查时打开。关闭可让输入区切换更快。",
        ),
    )

    show_assumption_panel = st.checkbox(
        t("Show assumption settings panel", "显示假设设置面板"),
        value=bool(st.session_state.show_assumption_panel),
        help=t(
            "Hide the editable preset table during normal input work to reduce rerun cost.",
            "日常输入时隐藏可编辑预设表，减少页面重跑开销。",
        ),
    )

    scenario_mode_options = [
        "Single Scenario",
        "Compare Standard Presets",
    ]
    if module_super_enabled or module_non_super_enabled or module_property_enabled:
        scenario_mode_options.append("Compare Asset Drawdown Strategies")
    if module_cash_surplus_enabled and (
        module_investment_debt_enabled
        or module_property_enabled
        or float(st.session_state.get("main_residence_loan_balance", 0.0)) > 0
    ):
        scenario_mode_options.append("Compare Debt Repayment Strategies")
    stored_scenario_mode = st.session_state.get("scenario_mode", "Single Scenario")
    if stored_scenario_mode not in scenario_mode_options:
        stored_scenario_mode = "Single Scenario"
    scenario_mode_labels = {
        "Single Scenario": t("Single Scenario", "单一情景"),
        "Compare Standard Presets": t("Compare Standard Presets", "比较标准预设"),
        "Compare Asset Drawdown Strategies": t("Compare Asset Drawdown Strategies", "比较资产提取策略"),
        "Compare Debt Repayment Strategies": t("Compare Debt Repayment Strategies", "比较债务偿还策略"),
    }
    scenario_mode_label = st.radio(
        t("Scenario Mode", "情景模式"),
        options=[scenario_mode_labels[option] for option in scenario_mode_options],
        index=scenario_mode_options.index(stored_scenario_mode),
        horizontal=True,
    )
    scenario_mode = scenario_mode_options[
        [scenario_mode_labels[option] for option in scenario_mode_options].index(scenario_mode_label)
    ]
    st.session_state.scenario_mode = scenario_mode

    simulation_counts = SIMULATION_DEPTHS.copy()
    if count := st.session_state.get("workbook_simulation_count"):
        simulation_counts["Workbook"] = count
    simulation_depth_options = list(simulation_counts)
    simulation_depth = st.radio(
        t("Simulation Depth", "模拟深度"),
        options=simulation_depth_options,
        index=simulation_depth_options.index(st.session_state.get("simulation_depth", "Standard")),
        horizontal=True,
        format_func=lambda option: {
            "Fast": t("Fast", "快速"),
            "Standard": t("Standard", "标准"),
            "Deep": t("Deep", "深度"),
            "Workbook": t("Workbook", "工作簿"),
        }[option],
        help=t(
            "Fast is best while editing. Standard is suitable for review. Deep is slower and intended for final stress testing.",
            "编辑时建议用 Fast。Standard 适合复核。Deep 更慢，适合最终压力测试。",
        ),
    )
    st.session_state.simulation_depth = simulation_depth
    number_of_simulations = simulation_counts[simulation_depth]
    st.session_state.number_of_simulations = number_of_simulations
    st.caption(t(f"Monte Carlo simulations: {number_of_simulations:,}", f"蒙特卡洛模拟次数：{number_of_simulations:,}"))

    def sync_assumption_preset():
        selected_name = st.session_state.get("assumption_preset", "Base Case")
        if selected_name != "Custom":
            apply_preset_values(
                selected_name,
                preset_table_to_dict(st.session_state.preset_table_df),
            )
            for field_name in [
                "super_income_return_mean",
                "super_income_return_std",
                "super_capital_return_mean",
                "super_capital_return_std",
                "non_super_income_return_mean",
                "non_super_income_return_std",
                "non_super_capital_return_mean",
                "non_super_capital_return_std",
                "inflation_rate",
            ]:
                st.session_state.pop(input_editor_key(f"{field_name}_step_input"), None)

    preset_choice = st.selectbox(
        t("Assumption Preset", "假设预设"),
        options=["Conservative", "Base Case", "Optimistic", "Custom"],
        format_func=lambda option: {
            "Conservative": t("Conservative", "保守情景"),
            "Base Case": t("Base Case", "基础情景"),
            "Optimistic": t("Optimistic", "乐观情景"),
            "Custom": t("Custom", "自定义"),
        }[option],
        key="assumption_preset",
        disabled=(scenario_mode != "Single Scenario"),
        on_change=sync_assumption_preset,
    )

    if is_one_person_mode:
        st.info(
            t(
                "One Person mode removes Person 2 from the model. Household spending remains exactly as entered, so review your spending assumptions manually.",
                "单人模式会把 Person 2 从模型中移除。家庭支出会保持原输入值不变，因此请手动检查支出假设。",
            )
        )

    st.markdown(f"### {t('Input Excel', '输入 Excel')}")
    st.caption(t(
        "XLSX only, maximum 10 MB. Workbooks with macros or external links are rejected.",
        "仅支持 XLSX，最大 10 MB；包含宏或外部链接的工作簿将被拒绝。",
    ))
    st.download_button(
        label=t("Download Excel Template", "下载 Excel 模板"),
        data=build_excel_input_workbook_bytes(include_current_values=False),
        file_name="financial_modelling_input_template.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        width="stretch",
        help=t(
            "Download a clean workbook template for entering model inputs offline.",
            "下载空白输入模板，便于离线填写模型输入。",
        ),
    )

    uploaded_input_file = st.file_uploader(
        t("Upload Input", "上传输入"),
        type=["xlsx"],
        key=session_control_key("input_excel_uploader"),
        help=t(
            "Upload a completed input workbook. Existing results will be cleared after import.",
            "上传填写完成的输入工作簿。导入后当前结果会被清空。",
        ),
    )
    st.button(
        t("Apply Uploaded Input", "应用上传输入"),
        width="stretch",
        disabled=(uploaded_input_file is None),
        on_click=apply_uploaded_input,
    )

    current_workbook = build_excel_input_workbook_bytes(include_current_values=True)
    st.download_button(
        label=t("Download Current Input", "下载当前输入"),
        data=current_workbook,
        file_name="financial_modelling_current_input.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        width="stretch",
        help=t(
            "Download the current on-screen inputs, contribution schedule, and preset assumptions.",
            "下载当前页面输入、缴款计划和预设假设。",
        ),
    )

    st.markdown(f"### {t('Saved Results', '已保存结果')}")
    saved_result_sets = st.session_state.get("saved_result_sets", {})
    available_result_views = ["Current Results"] + list(saved_result_sets.keys())
    if st.session_state.client_base_result_bundle is not None:
        available_result_views.insert(1, "Client Base Scenario")

    current_active_result_name = st.session_state.get("active_result_set_name", "Current Results")
    if current_active_result_name not in available_result_views:
        current_active_result_name = "Current Results"
    result_selector_key = "active_result_set_name_selector"
    if st.session_state.get("refresh_result_set_selector"):
        st.session_state.pop("refresh_result_set_selector")
        st.session_state[result_selector_key] = current_active_result_name

    active_result_set_name = st.selectbox(
        t("Displayed Result Set", "当前显示结果集"),
        options=available_result_views,
        format_func=lambda option: {
            "Current Results": t("Current Results", "最新结果"),
            "Client Base Scenario": t("Client Base Scenario", "客户基础情景"),
        }.get(option, option),
        key=result_selector_key,
        help=t(
            "Switch between the latest run and any saved snapshots in this session.",
            "可在本次会话中切换查看最新结果与已保存快照。",
        ),
    )
    st.session_state.active_result_set_name = active_result_set_name

    save_result_name = st.text_input(
        t("Save Current Results As", "将当前结果另存为"),
        value=st.session_state.get("save_result_name", ""),
        key=session_control_key("save_result_name_input"),
        placeholder=t("e.g. One person test", "例如：单人模式测试"),
    )
    st.session_state.save_result_name = save_result_name

    save_results_button = st.button(
        t("Save Current Results", "保存当前结果"),
        width="stretch",
        disabled=(st.session_state.comparison_results is None),
    )

    if active_result_set_name in saved_result_sets:
        rename_result_name = st.text_input(
            t("Rename Selected Saved Result", "重命名当前已保存结果"),
            value=st.session_state.get("rename_result_name", active_result_set_name),
            key=session_control_key("rename_result_name_input"),
        )
        st.session_state.rename_result_name = rename_result_name

        rename_button = st.button(
            t("Rename Saved Result", "重命名已保存结果"),
            width="stretch",
        )

        delete_button = st.button(
            t("Delete Selected Saved Result", "删除当前已保存结果"),
            width="stretch",
        )
    else:
        rename_button = False
        delete_button = False

    with st.expander(t("Client File", "客户档案")):
        st.caption(t(
            "Download a local file with your inputs, client baseline and saved result sets. Restoring replaces this session and rebuilds the results with the saved inputs and random seeds.",
            "下载本地档案可保存输入、客户基础情景和已保存结果。恢复会替换当前会话，并以档案里的输入和随机种子重建结果。",
        ))
        try:
            client_file = download_client_archive(current_workbook)
        except (TypeError, ValueError, KeyError):
            st.warning(t("The current session could not be packaged as a client file.", "当前会话无法打包为客户档案。"))
        else:
            st.download_button(
                t("Download Client File", "下载客户档案"), data=client_file,
                file_name="retirement_client.json", mime="application/json", width="stretch",
            )
        uploaded_client_archive = st.file_uploader(
            t("Upload Client File", "上传客户档案"), type=["json"],
            max_upload_size=MAX_ARCHIVE_BYTES // (1024 * 1024),
            key=session_control_key("client_archive_uploader"),
        )
        st.button(
            t("Restore Client File", "恢复客户档案"), width="stretch",
            disabled=uploaded_client_archive is None, on_click=restore_client_archive,
        )

    run_button = st.button(t("Run Simulation", "运行模拟"), type="primary", width="stretch")


if upload_feedback := st.session_state.pop("upload_input_feedback", None):
    ok, message = upload_feedback
    (st.success if ok else st.error)(message)

if result_action_message := st.session_state.pop("result_action_message", None):
    st.success(result_action_message)

if save_results_button:
    ok, message = save_current_results_snapshot(save_result_name)
    if ok:
        st.session_state.refresh_result_set_selector = True
        st.session_state.result_action_message = message
        st.rerun()
    st.error(message)

if rename_button:
    ok, message = rename_saved_results_snapshot(
        st.session_state.get("active_result_set_name", ""),
        st.session_state.get("rename_result_name", ""),
    )
    if ok:
        st.session_state.refresh_result_set_selector = True
        st.session_state.result_action_message = message
        st.rerun()
    st.error(message)

if delete_button:
    selected_name = st.session_state.get("active_result_set_name", "")
    saved_sets = copy.deepcopy(st.session_state.get("saved_result_sets", {}))
    if selected_name in saved_sets:
        del saved_sets[selected_name]
        st.session_state.saved_result_sets = saved_sets
        st.session_state.active_result_set_name = "Current Results"
        st.session_state.refresh_result_set_selector = True
        st.session_state.result_action_message = t(
            f"Deleted saved result: {selected_name}", f"已删除已保存结果：{selected_name}",
        )
        st.rerun()


st.markdown(
    t(
        """<div class="compact-app-header"><h1>Retirement Model</h1><p>Australian retirement projections · Modelling only, not personal advice</p></div>""",
        """<div class="compact-app-header"><h1>退休规划模型</h1><p>澳大利亚退休预测 · 仅用于建模，不构成个人财务建议</p></div>""",
    ),
    unsafe_allow_html=True,
)

stage_defaults = {
    "current_position": "person1",
    "your_plan": "projection",
    "scenario": "report",
    "model_settings": "returns",
}
active_input_stage = st.session_state.get("active_input_stage", "current_position")
if active_input_stage not in stage_defaults:
    active_input_stage = "current_position"
    st.session_state.active_input_stage = active_input_stage


def select_input_stage(stage_key):
    st.session_state.active_input_stage = stage_key
    st.session_state.active_input_section = stage_defaults[stage_key]


household_count_label = t("One person", "单人") if is_one_person_mode else t("Two people", "双人")
household_income = person1_annual_income + (0 if is_one_person_mode else person2_annual_income)
income_summary = stage_amount(household_income)
spending_summary = stage_amount(retirement_spending)
retirement_age_summary = (
    f"{person1_retirement_age}"
    if is_one_person_mode
    else f"{person1_retirement_age} / {person2_retirement_age}"
)
stage_cards = [
    (
        "current_position",
        t("Step 1 · Current Position", "第 1 步 · 当前状况"),
        household_count_label,
        t(f"{income_summary} income", f"收入 {income_summary}"),
    ),
    (
        "your_plan",
        t("Step 2 · Your Plan", "第 2 步 · 你的规划"),
        t(f"Retire at {retirement_age_summary}", f"{retirement_age_summary} 岁退休"),
        t(f"{spending_summary} p.a.", f"每年 {spending_summary}"),
    ),
    (
        "scenario",
        t("Step 3 · Scenario", "第 3 步 · 情景"),
        re.sub(r"([\\`*_\[\]<>])", r"\\\1", report_title[:42]) + ("…" if len(report_title) > 42 else "")
        if report_title else t("Client Base Scenario", "客户基础情景"),
        t(f"{simulation_depth} simulation", f"{simulation_depth} 模拟"),
    ),
    (
        "model_settings",
        t("Step 4 · Model Settings", "第 4 步 · 模型设置"),
        t(f"Inflation {inflation_rate:.1%}", f"通胀 {inflation_rate:.1%}"),
        t("Returns & controls", "回报与控制"),
    ),
]
with st.container(key="input_stage_cards"):
    stage_columns = st.columns(4)
    for column, (stage_key, stage_title, stage_primary, stage_secondary) in zip(stage_columns, stage_cards):
        with column:
            st.button(
                f"**{stage_title}**  \n{stage_primary}  \n**{stage_secondary}**",
                key=f"input_stage_{stage_key}",
                type="primary" if active_input_stage == stage_key else "secondary",
                on_click=select_input_stage,
                args=(stage_key,),
                width="stretch",
            )

run_feedback = st.container()

# ============================================================
# SECTION: ASSUMPTION SETTINGS PANEL
# ============================================================

runtime_presets = preset_table_to_dict(st.session_state.preset_table_df)
preset_table_df = st.session_state.preset_table_df.copy()

if show_assumption_panel:
    if st.button(
        t("Reset Preset Assumptions to Default", "将预设假设重置为默认值"),
        key="reset_preset_table_button_panel",
    ):
        st.session_state.preset_table_df = get_default_preset_table_df()
        st.rerun()

    with st.container(border=True):
        top_left, top_right = st.columns([2, 1])

        with top_left:
            st.subheader(t("Assumption Settings Panel", "假设设置面板"))
            st.caption(t("Manage reusable preset assumptions here. The modelling engine stores these as decimals such as 0.03 = 3.0%.", "在此管理可重复使用的预设假设。建模引擎使用小数表示，例如 0.03 = 3.0%。"))

        with top_right:
            st.metric(t("Active Preset", "当前预设"), preset_choice)
            st.caption(t("Preset selection stays in the sidebar for quick scenario control.", "预设选择保留在侧边栏，便于快速切换情景。"))

        preset_table_df = st.data_editor(
            st.session_state.preset_table_df,
            key=input_editor_key("preset_table_editor_panel"),
            num_rows="fixed",
            width="stretch",
            hide_index=True,
            column_config={
                "preset": st.column_config.TextColumn("Preset", disabled=True),
                "super_income_return_mean": st.column_config.NumberColumn("Super Income Mean", format="%.3f"),
                "super_income_return_std": st.column_config.NumberColumn("Super Income Std", format="%.3f"),
                "super_capital_return_mean": st.column_config.NumberColumn("Super Capital Mean", format="%.3f"),
                "super_capital_return_std": st.column_config.NumberColumn("Super Capital Std", format="%.3f"),
                "non_super_income_return_mean": st.column_config.NumberColumn("Non-Super Income Mean", format="%.3f"),
                "non_super_income_return_std": st.column_config.NumberColumn("Non-Super Income Std", format="%.3f"),
                "non_super_capital_return_mean": st.column_config.NumberColumn("Non-Super Capital Mean", format="%.3f"),
                "non_super_capital_return_std": st.column_config.NumberColumn("Non-Super Capital Std", format="%.3f"),
                "inflation_rate": st.column_config.NumberColumn("Inflation", format="%.3f"),
            },
        )

        st.session_state.preset_table_df = ensure_valid_preset_table_df(preset_table_df)
        preset_table_df = st.session_state.preset_table_df.copy()
        runtime_presets = preset_table_to_dict(st.session_state.preset_table_df)
else:
    pass

# ============================================================
# SECTION: MAIN INPUT NAVIGATION
# ============================================================

section_keys = [
    "report",
    "projection",
    "large_expenses",
    "person1",
    "household",
    "property_trust",
    "returns",
    "simulation",
]
if not is_one_person_mode:
    section_keys.insert(3, "person2")
if module_trust_enabled:
    section_keys.insert(-2, "trust")
if module_cash_surplus_enabled:
    section_keys.insert(-2, "cash_surplus")
if module_investment_debt_enabled:
    section_keys.insert(-2, "investment_debt")
if module_super_enabled:
    section_keys.insert(-2, "contributions")
if module_non_super_enabled:
    section_keys.append("cgt_reform")

section_labels = {
    "report": t("Name This Scenario", "命名本情景"),
    "large_expenses": t("Large One-off Expenses", "一次性大额支出"),
    "cgt_reform": t("2026 Budget CGT Reform", "2026 Budget CGT 改革"),
    "projection": t("Projection", "预测设置"),
    "person1": t("Person 1", "人物 1"),
    "person2": t("Person 2", "人物 2"),
    "household": t("Household", "家庭"),
    "property_trust": t("Property", "物业"),
    "trust": t("Trust", "信托"),
    "cash_surplus": t("Cash Surplus", "现金盈余"),
    "investment_debt": t("Investment Debt", "投资债务"),
    "contributions": t("Contribution Schedule", "缴款计划"),
    "returns": t("Returns", "回报假设"),
    "simulation": t("Simulation", "模拟设置"),
}

legacy_section_map = {
    "Report": "report",
    "Projection": "projection",
    "Person 1": "person1",
    "Person 2": "person2",
    "Household": "household",
    "Property & Trust": "property_trust",
    "Property": "property_trust",
    "Trust": "trust",
    "Cash Surplus": "cash_surplus",
    "Investment Debt": "investment_debt",
    "Contributions": "contributions",
    "Returns": "returns",
    "Simulation": "simulation",
    "报告": "report",
    "预测设置": "projection",
    "人物 1": "person1",
    "人物 2": "person2",
    "家庭": "household",
    "住宅与信托": "property_trust",
    "物业": "property_trust",
    "信托": "trust",
    "现金盈余": "cash_surplus",
    "投资债务": "investment_debt",
    "缴款设置": "contributions",
    "回报假设": "returns",
    "模拟设置": "simulation",
}

current_section_key = st.session_state.get("active_input_section", "projection")
current_section_key = legacy_section_map.get(current_section_key, current_section_key)

stage_section_keys = {
    "current_position": ["person1", "person2", "household", "property_trust", "trust", "investment_debt"],
    "your_plan": ["projection", "large_expenses", "cash_surplus"],
    "scenario": ["report", "contributions", "cgt_reform", "simulation"],
    "model_settings": ["returns"],
}
available_stage_sections = [
    key for key in stage_section_keys[active_input_stage]
    if key in section_keys
]
if current_section_key not in available_stage_sections:
    current_section_key = available_stage_sections[0]

with input_editor_slot:
    st.divider()
    st.markdown(f"### {dict((key, title) for key, title, _, _ in stage_cards)[active_input_stage]}")
    st.caption(t("Choose a detail area, edit it below, then apply the inputs.", "选择一个详细区域，在下方编辑后应用输入。"))
    active_input_section = st.selectbox(
        t("Detail area", "详细区域"),
        options=available_stage_sections,
        index=available_stage_sections.index(current_section_key),
        format_func=lambda key: section_labels[key],
        key=session_control_key(f"active_input_section_picker_{active_input_stage}"),
    )
st.session_state.active_input_section = active_input_section

if active_input_section == "report":
    with input_editor_slot:
        st.subheader(t("Name This Scenario", "命名本情景"))
        scenario_identity = st.radio(
            t("Scenario Type", "情景类型"), ["base", "named"],
            index=1 if report_title else 0,
            format_func=lambda option: t("Client Base Scenario", "客户基础情景") if option == "base" else t("Custom Name", "自定义名称"),
            key=input_editor_key("scenario_identity"),
            horizontal=True,
        )

with input_editor_slot, st.form(input_editor_key("input_editor_form"), clear_on_submit=False):
    if active_input_section == "report":
        scenario_name_input = ""
        if scenario_identity == "named":
            scenario_name_input = st.text_input(
                t("Custom Scenario Name", "自定义情景名称"),
                value=st.session_state.report_title,
                key=input_editor_key("report_title_input"),
                max_chars=100,
            )
        st.caption(t(
            "A successful Client Base Scenario run replaces the baseline for this session. Named runs compare against it.",
            "客户基础情景运行成功后会更新本次会话的基线。自定义情景会与该基线比较。",
        ))

    elif active_input_section == "large_expenses":
        st.subheader(t("Large One-off Expenses", "一次性大额支出"))
        st.caption(t(
            "Amounts are in dollars of the listed year. Use + to add a row. Press Tab to finish editing a cell, then apply the table and check the saved totals.",
            "请输入支出发生财年的实际金额。点「＋」新增行，按 Tab 确认单元格后应用表格，再核对保存回执。",
        ))
        expense_source_df = pd.DataFrame(
            large_expenses, columns=["financial_year", "amount", "note"],
        ).astype({"financial_year": "float64", "amount": "float64", "note": "string"})
        expense_editor_key = input_editor_key(f"large_expenses_editor_{st.session_state.large_expense_editor_version}")
        expense_draft_df = st.data_editor(
            expense_source_df, key=expense_editor_key,
            num_rows="dynamic", hide_index=True, width="stretch",
            column_config={
                "financial_year": st.column_config.NumberColumn(
                    t("FY Ending", "财政年度"), step=1, width=105,
                    help=t("Enter the financial year ending, e.g. 2028.", "请输入财年结束年份，例如 2028。"),
                ),
                "amount": st.column_config.NumberColumn(
                    t("Amount (AUD)", "金额（澳元）"), step=0.01, format="dollar", width=125,
                ),
                "note": st.column_config.TextColumn(
                    t("Note (Optional)", "备注（可选）"), max_chars=200,
                ),
            },
        )

    elif active_input_section == "projection":
        st.subheader(t("Projection Timing", "预测时间设置"))
        col1, col2, col3 = st.columns(3)
        with col1:
            start_financial_year = st.number_input(
                t("Start Financial Year", "起始财政年度"),
                value=int(st.session_state.start_financial_year),
                step=1,
                min_value=2000,
                max_value=9999,
                help=t("Financial year end used as year 1 of the projection, e.g. 2027 means 2026/27.", "预测起始财政年度的终点年，例如 2027 表示 2026/27 财年。"),
            )
        with col2:
            projection_years = st.number_input(
                t("Projection Years", "预测年数"),
                value=int(st.session_state.projection_years),
                step=1,
                min_value=1,
                max_value=MAX_PROJECTION_YEARS,
                help=t("How many financial years to project forward.", "向前预测多少个财政年度。"),
            )
        with col3:
            if is_one_person_mode:
                st.text_input(
                    t("Retirement Spending Trigger", "退休支出触发条件"),
                    value=t("Person 1 Retired", "人物 1 退休后触发"),
                    disabled=True,
                    help=t(
                        "In one-person mode the retirement spending trigger is always based on Person 1 only.",
                        "单人模式下，退休支出触发条件始终只基于 Person 1。",
                    ),
                )
            else:
                retirement_spending_trigger = st.selectbox(
                    t("Retirement Spending Trigger", "退休支出触发条件"),
                    options=[
                        t("Both Retired", "双方都退休"),
                        t("Either Retired", "任一方退休"),
                    ],
                    index=0 if st.session_state.retirement_spending_trigger in ["Both Retired", "双方都退休"] else 1,
                )

                if retirement_spending_trigger == t("Both Retired", "双方都退休"):
                    retirement_spending_trigger = "Both Retired"
                else:
                    retirement_spending_trigger = "Either Retired"

        st.divider()
        st.subheader(t("Retirement Targets", "退休目标"))
        st.caption(t(
            f"Enter ages from {MIN_MODEL_AGE} to {MAX_MODEL_AGE}. If someone has already retired, enter the age they actually retired.",
            f"请输入 {MIN_MODEL_AGE} 至 {MAX_MODEL_AGE} 岁之间的年龄。如果已经退休，请填写实际退休年龄。",
        ))
        retirement_columns = st.columns(1 if is_one_person_mode else 2)
        with retirement_columns[0]:
            st.markdown(f"#### {t('Person 1', '人物 1')}")
            person1_retirement_age = model_age_input("person1", "retirement_age")
        if not is_one_person_mode:
            with retirement_columns[1]:
                st.markdown(f"#### {t('Person 2', '人物 2')}")
                person2_retirement_age = model_age_input("person2", "retirement_age")
        pension_columns = st.columns(1 if is_one_person_mode else 2)
        with pension_columns[0]:
            person1_pension_start_age = model_age_input("person1", "pension_start_age")
        if not is_one_person_mode:
            with pension_columns[1]:
                person2_pension_start_age = model_age_input("person2", "pension_start_age")

    elif active_input_section == "person1":
        st.subheader(t("Person 1", "人物 1"))
        p1_name_col, p1_age_col = st.columns(2)
        with p1_name_col:
            person1_name = st.text_input(
                t("Name (Optional)", "姓名（可选）"),
                value=st.session_state.person1_name,
                key=input_editor_key("person1_name_input"),
                help=t("Optional display name used in charts and tables.", "用于图表和表格中的可选显示名称。"),
            )
        with p1_age_col:
            person1_current_age = model_age_input("person1", "current_age")

        if module_super_enabled:
            p1_accum_balance_col, p1_accum_cost_col = st.columns(2)
            with p1_accum_balance_col:
                person1_accum_super_balance = currency_text_input(
                    t("Accumulation Balance", "Accumulation 余额"),
                    st.session_state.person1_accum_super_balance,
                    "person1_accum_super_balance_input",
                    help_text=t("Opening accumulation super balance.", "期初 accumulation super 余额。"),
                )
            with p1_accum_cost_col:
                person1_accum_super_cost_base = currency_text_input(
                    t("Accumulation Cost Base", "Accumulation 成本基础"),
                    st.session_state.person1_accum_super_cost_base,
                    "person1_accum_super_cost_base_input",
                    help_text=t("Cost base used for super withdrawal CGT approximation in accumulation phase.", "用于 accumulation 阶段提取 CGT 近似计算的成本基础。"),
                )

        if module_pension_enabled:
            p1_pension_balance_col, p1_pension_cost_col = st.columns(2)
            with p1_pension_balance_col:
                person1_pension_super_balance = currency_text_input(
                    t("Pension Balance", "Pension 余额"),
                    st.session_state.person1_pension_super_balance,
                    "person1_pension_super_balance_input",
                    help_text=t("Opening pension super balance.", "期初 pension super 余额。"),
                )
            with p1_pension_cost_col:
                person1_pension_super_cost_base = currency_text_input(
                    t("Pension Cost Base", "Pension 成本基础"),
                    st.session_state.person1_pension_super_cost_base,
                    "person1_pension_super_cost_base_input",
                    help_text=t("Cost base carried inside the pension pool for internal tracking.", "用于 pension 池内部追踪的成本基础。"),
                )

        p1_income_col, p1_cap_col = st.columns(2)
        with p1_income_col:
            person1_annual_income = currency_text_input(
                t("Annual Income", "年收入"),
                st.session_state.person1_annual_income,
                "person1_annual_income_input",
                help_text=t("Gross annual employment income while still working.", "仍在工作时的税前年收入。"),
            )
        with p1_cap_col:
            if module_pension_enabled:
                person1_transfer_balance_cap = currency_text_input(
                    t("Transfer Balance Cap", "转移余额上限"),
                    st.session_state.person1_transfer_balance_cap,
                    "person1_transfer_balance_cap_input",
                    help_text=t("Transfer Balance Cap used when moving accumulation super to pension.", "accumulation 转 pension 时使用的 Transfer Balance Cap。"),
                )

    elif active_input_section == "person2":
        st.subheader(t("Person 2", "人物 2"))
        p2_name_col, p2_age_col = st.columns(2)
        with p2_name_col:
            person2_name = st.text_input(
                t("Name (Optional)", "姓名（可选）"),
                value=st.session_state.person2_name,
                key=input_editor_key("person2_name_input"),
                help=t("Optional display name used in charts and tables.", "用于图表和表格中的可选显示名称。"),
            )
        with p2_age_col:
            person2_current_age = model_age_input("person2", "current_age")

        if module_super_enabled:
            p2_accum_balance_col, p2_accum_cost_col = st.columns(2)
            with p2_accum_balance_col:
                person2_accum_super_balance = currency_text_input(
                    t("Accumulation Balance", "Accumulation 余额"),
                    st.session_state.person2_accum_super_balance,
                    "person2_accum_super_balance_input",
                    help_text=t("Opening accumulation super balance.", "期初 accumulation super 余额。"),
                )
            with p2_accum_cost_col:
                person2_accum_super_cost_base = currency_text_input(
                    t("Accumulation Cost Base", "Accumulation 成本基础"),
                    st.session_state.person2_accum_super_cost_base,
                    "person2_accum_super_cost_base_input",
                    help_text=t("Cost base used for super withdrawal CGT approximation in accumulation phase.", "用于 accumulation 阶段提取 CGT 近似计算的成本基础。"),
                )

        if module_pension_enabled:
            p2_pension_balance_col, p2_pension_cost_col = st.columns(2)
            with p2_pension_balance_col:
                person2_pension_super_balance = currency_text_input(
                    t("Pension Balance", "Pension 余额"),
                    st.session_state.person2_pension_super_balance,
                    "person2_pension_super_balance_input",
                    help_text=t("Opening pension super balance.", "期初 pension super 余额。"),
                )
            with p2_pension_cost_col:
                person2_pension_super_cost_base = currency_text_input(
                    t("Pension Cost Base", "Pension 成本基础"),
                    st.session_state.person2_pension_super_cost_base,
                    "person2_pension_super_cost_base_input",
                    help_text=t("Cost base carried inside the pension pool for internal tracking.", "用于 pension 池内部追踪的成本基础。"),
                )

        p2_income_col, p2_cap_col = st.columns(2)
        with p2_income_col:
            person2_annual_income = currency_text_input(
                t("Annual Income", "年收入"),
                st.session_state.person2_annual_income,
                "person2_annual_income_input",
                help_text=t("Gross annual employment income while still working.", "仍在工作时的税前年收入。"),
            )
        with p2_cap_col:
            if module_pension_enabled:
                person2_transfer_balance_cap = currency_text_input(
                    t("Transfer Balance Cap", "转移余额上限"),
                    st.session_state.person2_transfer_balance_cap,
                    "person2_transfer_balance_cap_input",
                    help_text=t("Transfer Balance Cap used when moving accumulation super to pension.", "accumulation 转 pension 时使用的 Transfer Balance Cap。"),
                )

    elif active_input_section == "household":
        st.subheader(t("Household", "家庭"))
        if is_one_person_mode:
            st.info(
                t(
                    "One Person mode removes Person 2 from the model, but the household spending fields below stay exactly as entered. Reduce them manually if you want a true one-person budget.",
                    "单人模式会把 Person 2 从模型中移除，但下面的家庭支出栏位不会自动变化。如果你希望按单人预算建模，请手动调低这些数值。",
                )
            )
        hh1, hh2 = st.columns(2)
        with hh1:
            if module_non_super_enabled:
                non_super_balance = currency_text_input(
                    t(
                        "Household Non-Super Balance (excludes trust assets)" if module_trust_enabled else "Household Non-Super Balance",
                        "家庭非 Super 资产余额（不含信托资产）" if module_trust_enabled else "家庭非 Super 资产余额",
                    ),
                    st.session_state.non_super_balance,
                    "non_super_balance_input",
                    help_text=t(
                        "Opening personally held non-super investment pool. Trust assets and trust income are modelled separately.",
                        "个人直接持有的期初非 Super 投资池；信托资产及信托收入会单独建模。",
                    ),
                )
            annual_living_expenses = currency_text_input(
                t("Annual Living Expenses", "年度生活支出"),
                st.session_state.annual_living_expenses,
                "annual_living_expenses_input",
                help_text=t("Current annual household spending before retirement trigger applies.", "退休支出触发前的当前年度家庭支出。"),
            )
            if module_non_super_enabled:
                cgt_discount_rate = percentage_text_input(
                    t("CGT Discount Rate", "资本利得税折扣率"),
                    float(st.session_state.cgt_discount_rate),
                    "cgt_discount_rate_input",
                    decimals=1,
                    help_text=t("Discount applied to non-super realised capital gains under the average-cost model.", "在 average-cost 模型下适用于非养老金已实现资本利得的折扣率。"),
                )
        with hh2:
            if module_non_super_enabled:
                non_super_cost_base = currency_text_input(
                    t("Non-Super Cost Base", "非养老金资产成本基础"),
                    st.session_state.non_super_cost_base,
                    "non_super_cost_base_input",
                    help_text=t("Cost base of the non-super investment pool. It must not exceed market value.", "非养老金投资池的成本基础，不能高于当前市值。"),
                )
            retirement_spending = currency_text_input(
                t("Retirement Spending", "退休后支出"),
                st.session_state.retirement_spending,
                "retirement_spending_input",
                help_text=t("Target household spending after the retirement trigger is reached. This amount is internally indexed by inflation before activation.", "达到退休触发条件后的目标家庭支出。该数值在生效前也会按 inflation 内部递增。"),
            )
            if module_non_super_enabled and is_one_person_mode:
                st.text_input(
                    t("Person 1 Ownership %", "人物 1 持有比例 %"),
                    value="100.0%",
                    disabled=True,
                    key=input_editor_key("non_super_ownership_person1_display"),
                    help=t("Single-person mode fixes non-super ownership to 100% Person 1.", "单人模式下非养老金持有比例固定为 Person 1 的 100%。"),
                )
            elif module_non_super_enabled:
                non_super_ownership_person1 = percentage_text_input(
                    t("Person 1 Ownership %", "人物 1 持有比例 %"),
                    st.session_state.non_super_ownership_person1_pct / 100.0,
                    "non_super_ownership_person1_input",
                    decimals=1,
                    help_text=t("Share of non-super taxable income and tax allocated to Person 1.", "分配给 Person 1 的非养老金应税收入与税负比例。"),
                ) * 100.0

        st.divider()
        st.subheader(t("Asset Drawdown & Estate Reserves", "资产提取与遗产保留"))
        st.caption(t(
            "The selected order determines which assets fund an annual cash shortfall first. Minimum reserve amounts are preserved where possible.",
            "所选顺序决定年度现金缺口优先由哪些资产提供。模型会尽量保留所设定的最低储备金额。",
        ))
        available_drawdown_sources = {"cash"}
        if module_non_super_enabled:
            available_drawdown_sources.add("non_super")
        if module_pension_enabled:
            available_drawdown_sources.add("pension")
        if module_super_enabled:
            available_drawdown_sources.add("accumulation")
        if module_property_enabled:
            available_drawdown_sources.add("property")
        candidate_drawdown_profiles = {
            "Cash > Non-super > Pension > Accumulation > Property": ["cash", "non_super", "pension", "accumulation", "property"],
            "Cash > Pension > Accumulation > Non-super > Property": ["cash", "pension", "accumulation", "non_super", "property"],
            "Cash > Property > Non-super > Pension > Accumulation": ["cash", "property", "non_super", "pension", "accumulation"],
            "Cash > Pension > Accumulation > Property > Non-super": ["cash", "pension", "accumulation", "property", "non_super"],
        }
        source_labels = {
            "cash": t("Cash", "现金"),
            "non_super": t("Non-super", "非 Super"),
            "pension": "Pension",
            "accumulation": "Accumulation",
            "property": t("Property", "物业"),
        }
        drawdown_profiles = {}
        for candidate_order in candidate_drawdown_profiles.values():
            filtered_order = [item for item in candidate_order if item in available_drawdown_sources]
            filtered_label = " > ".join(source_labels[item] for item in filtered_order)
            drawdown_profiles.setdefault(filtered_label, filtered_order)
        current_drawdown_profile = st.session_state.get("drawdown_profile", "")
        drawdown_index = list(drawdown_profiles).index(current_drawdown_profile) if current_drawdown_profile in drawdown_profiles else 0
        drawdown_profile = st.selectbox(
            t("Drawdown Order", "资产提取顺序"),
            options=list(drawdown_profiles),
            index=drawdown_index,
            help=t("Minimum pension payments still occur before discretionary withdrawals.", "最低 Pension 提取仍会在可选择的额外提取之前发生。"),
        )
        withdrawal_order = drawdown_profiles[drawdown_profile]
        dr1, dr2, dr3, dr4 = st.columns(4)
        with dr1:
            cash_reserve_balance = currency_text_input(
                t("Opening Cash Reserve", "期初现金储备"),
                st.session_state.cash_reserve_balance,
                "cash_reserve_balance_input",
            )
        with dr2:
            cash_reserve_floor = currency_text_input(
                t("Minimum Cash Reserve", "最低现金储备"),
                st.session_state.cash_reserve_floor,
                "cash_reserve_floor_input",
            )
        with dr3:
            if module_non_super_enabled:
                non_super_estate_reserve = currency_text_input(
                    t("Non-super Estate Reserve", "非养老金遗产保留"),
                    st.session_state.non_super_estate_reserve,
                    "non_super_estate_reserve_input",
                )
        with dr4:
            if module_property_enabled:
                property_estate_reserve = currency_text_input(
                    t("Property Equity Reserve", "物业净值保留"),
                    st.session_state.property_estate_reserve,
                    "property_estate_reserve_input",
                )

    elif active_input_section == "property_trust":
        st.subheader(t("Main Residence", "主住宅"))
        st.caption(t(
            "The main residence and its principal-and-interest home loan are always modelled here. This home loan is not part of the Investment Debt module.",
            "主住宅及其本息同还贷款始终在此建模；该自住房贷款不属于“投资债务”模块。",
        ))
        mr1, mr2, mr3 = st.columns(3)
        with mr1:
            main_residence_value = currency_text_input(
                t("Main Residence Value", "主住宅价值"),
                st.session_state.main_residence_value,
                "main_residence_value_input",
            )
            main_residence_capital_growth_rate = percentage_text_input(
                t("Main Residence Capital Growth", "主住宅资本增长率"),
                st.session_state.main_residence_capital_growth_rate,
                "main_residence_capital_growth_rate_input",
                decimals=1,
            )
        with mr2:
            main_residence_loan_balance = currency_text_input(
                t("Home Loan Balance (Principal & Interest)", "自住房贷款余额（本息同还）"),
                st.session_state.main_residence_loan_balance,
                "main_residence_loan_balance_input",
            )
            main_residence_interest_rate = percentage_text_input(
                t("Home Loan Interest Rate", "自住房贷款利率"),
                st.session_state.main_residence_interest_rate,
                "main_residence_interest_rate_input",
                decimals=2,
            )
        with mr3:
            main_residence_annual_loan_repayment = currency_text_input(
                t("Annual Home Loan Repayment", "自住房贷款年度还款额"),
                st.session_state.main_residence_annual_loan_repayment,
                "main_residence_annual_loan_repayment_input",
                help_text=t("Total annual principal-and-interest repayment, excluding optional extra repayments.", "年度本息还款总额，不包括可选的额外还款。"),
            )
            main_residence_offset_balance = currency_text_input(
                t("Home Loan Offset Balance", "自住房贷款 Offset 余额"),
                st.session_state.main_residence_offset_balance,
                "main_residence_offset_balance_input",
            )

        if module_property_enabled:
            st.divider()
            st.subheader(t("Residential Investment Property", "住宅投资物业"))
            st.caption(t(
                "Models one aggregate residential investment. Loss quarantine starts in 2027-28 for affected established properties.",
                "以一个汇总住宅投资建模。受影响的存量住宅从 2027–28 财年起适用亏损隔离。",
            ))
            residential_property_enabled = True
            st.caption(t("Enabled in Client Modules.", "已在客户模块中启用。"))
            rp1, rp2, rp3 = st.columns(3)
            with rp1:
                residential_property_value = currency_text_input(
                    t("Opening Property Value", "期初物业价值"),
                    st.session_state.residential_property_value,
                    "residential_property_value_input",
                )
                residential_property_gross_rent = currency_text_input(
                    t("Annual Gross Rent", "年度租金总收入"),
                    st.session_state.residential_property_gross_rent,
                    "residential_property_gross_rent_input",
                )
                residential_property_capital_growth_rate = percentage_text_input(
                    t("Property Capital Growth", "物业资本增长率"),
                    st.session_state.residential_property_capital_growth_rate,
                    "residential_property_capital_growth_rate_input",
                    decimals=1,
                )
            with rp2:
                residential_property_loan_balance = currency_text_input(
                    t("Investment Property Loan Balance (Principal & Interest)", "投资物业贷款余额（本息同还）"),
                    st.session_state.residential_property_loan_balance,
                    "residential_property_loan_balance_input",
                )
                residential_property_operating_expenses = currency_text_input(
                    t("Annual Deductible Expenses", "年度可扣除费用"),
                    st.session_state.residential_property_operating_expenses,
                    "residential_property_operating_expenses_input",
                    help_text=t("Excludes loan interest, which is calculated separately.", "不含贷款利息；利息会单独计算。"),
                )
                residential_property_interest_rate = percentage_text_input(
                    t("Loan Interest Rate", "贷款利率"),
                    st.session_state.residential_property_interest_rate,
                    "residential_property_interest_rate_input",
                    decimals=2,
                )
                residential_property_annual_loan_repayment = currency_text_input(
                    t("Annual Property Loan Repayment", "投资物业贷款年度还款额"),
                    st.session_state.residential_property_annual_loan_repayment,
                    "residential_property_annual_loan_repayment_input",
                    help_text=t("Total annual principal-and-interest repayment, excluding optional extra repayments.", "年度本息还款总额，不包括可选的额外还款。"),
                )
                deductible_offset_balance = currency_text_input(
                    t("Investment Property Loan Offset", "投资物业贷款 Offset"),
                    st.session_state.deductible_offset_balance,
                    "residential_property_offset_balance_input",
                )
            with rp3:
                residential_property_opening_quarantined_loss = currency_text_input(
                    t("Opening Quarantined Loss", "期初隔离亏损"),
                    st.session_state.residential_property_opening_quarantined_loss,
                    "residential_property_opening_quarantined_loss_input",
                )
                residential_property_rent_growth_rate = percentage_text_input(
                    t("Rent Growth", "租金增长率"),
                    st.session_state.residential_property_rent_growth_rate,
                    "residential_property_rent_growth_rate_input",
                    decimals=1,
                )
                residential_property_expense_growth_rate = percentage_text_input(
                    t("Expense Growth", "费用增长率"),
                    st.session_state.residential_property_expense_growth_rate,
                    "residential_property_expense_growth_rate_input",
                    decimals=1,
                )
                residential_property_sale_cost_rate = percentage_text_input(
                    t("Estimated Sale Costs", "预计出售成本"),
                    st.session_state.residential_property_sale_cost_rate,
                    "residential_property_sale_cost_rate_input",
                    decimals=2,
                    help_text=t("Applied proportionally when the drawdown strategy uses part or all of the property equity. Property CGT is not yet modelled.", "当资产提取策略使用部分或全部物业净值时按比例计入。物业 CGT 尚未建模。"),
                )

            rq1, rq2, rq3 = st.columns(3)
            with rq1:
                residential_property_acquired_before_budget_time = st.checkbox(
                    t("Acquired before 7:30pm AEST 12 May 2026", "在 2026年5月12日 AEST 19:30 前取得"),
                    value=bool(st.session_state.residential_property_acquired_before_budget_time),
                )
            with rq2:
                residential_property_is_new_build = st.checkbox(
                    t("Qualifying new build", "符合条件的新建住宅"),
                    value=bool(st.session_state.residential_property_is_new_build),
                )
            with rq3:
                residential_property_is_exempt_housing = st.checkbox(
                    t("Qualifying exempt housing", "符合条件的豁免住房"),
                    value=bool(st.session_state.residential_property_is_exempt_housing),
                    help=t("Use only after confirming the statutory housing exception.", "仅在确认符合法定住房例外后使用。"),
                )

            if not is_one_person_mode:
                residential_property_ownership_person1 = percentage_text_input(
                    t("Person 1 Property Ownership", "人物 1 物业持有比例"),
                    st.session_state.residential_property_ownership_person1_pct / 100.0,
                    "residential_property_ownership_person1_input",
                    decimals=1,
                ) * 100.0

        if False and module_trust_enabled:
            st.divider()
            st.subheader(t("Discretionary Trust Minimum Tax", "Discretionary Trust 最低税"))
            st.warning(t(
                "Policy scenario only: the 30% minimum tax is based on the September 2026 exposure draft and is not enacted law.",
                "仅作政策情景：30% 最低税依据 2026 年 9 月 exposure draft，目前尚未立法。",
            ))
            discretionary_trust_enabled = True
            st.caption(t("Enabled in Client Modules.", "已在客户模块中启用。"))
            dt1, dt2, dt3 = st.columns(3)
            with dt1:
                discretionary_trust_net_income = currency_text_input(
                    t("Annual Trust Net Income", "年度信托净收入"),
                    st.session_state.discretionary_trust_net_income,
                    "discretionary_trust_net_income_input",
                    allow_negative=True,
                )
            with dt2:
                discretionary_trust_excluded_income = currency_text_input(
                    t("Excluded Income", "豁免收入"),
                    st.session_state.discretionary_trust_excluded_income,
                    "discretionary_trust_excluded_income_input",
                    help_text=t("For example, confirmed primary production or other draft-law exclusions.", "例如已确认的 primary production 或草案列明的其他豁免收入。"),
                )
            with dt3:
                discretionary_trust_income_growth_rate = percentage_text_input(
                    t("Trust Income Growth", "信托收入增长率"),
                    st.session_state.discretionary_trust_income_growth_rate,
                    "discretionary_trust_income_growth_rate_input",
                    decimals=1,
                )
            discretionary_trust_subject_to_minimum_tax = st.checkbox(
                t("Trust is subject to the draft minimum tax", "该信托适用最低税草案"),
                value=bool(st.session_state.discretionary_trust_subject_to_minimum_tax),
                help=t("Turn off for a confirmed excluded trust or a valid fixed-distribution election scenario.", "若已确认属于豁免信托或有效选择固定分配情景，可关闭。"),
            )
            if is_one_person_mode:
                discretionary_trust_ownership_person1 = 100.0
            else:
                discretionary_trust_ownership_person1 = percentage_text_input(
                    t("Person 1 Trust Distribution", "人物 1 信托分配比例"),
                    st.session_state.discretionary_trust_ownership_person1_pct / 100.0,
                    "discretionary_trust_ownership_person1_input",
                    decimals=1,
                ) * 100.0

    elif active_input_section == "trust":
        st.subheader(t("Discretionary Trust Investment Pool", "Discretionary Trust 投资池"))
        st.warning(t(
            "Policy scenario only: the 30% minimum tax is based on the September 2026 exposure draft and is not enacted law.",
            "仅作政策情景：30% 最低税依据 2026 年 9 月 exposure draft，目前尚未立法。",
        ))
        st.caption(t(
            "Trust income is derived from the opening balance and return assumptions below; it is not entered as a separate gross or net income amount.",
            "信托收入由期初余额及以下回报率自动计算，不再单独输入 gross income 或 net income。",
        ))
        discretionary_trust_enabled = True
        dt1, dt2, dt3 = st.columns(3)
        with dt1:
            discretionary_trust_balance = currency_text_input(
                t("Opening Trust Balance", "期初信托资产余额"),
                st.session_state.discretionary_trust_balance,
                "discretionary_trust_balance_input",
            )
            discretionary_trust_cost_base = currency_text_input(
                t("Opening Trust Cost Base", "期初信托成本基础"),
                st.session_state.discretionary_trust_cost_base,
                "discretionary_trust_cost_base_input",
            )
        with dt2:
            discretionary_trust_income_return_mean = percentage_text_input(
                t("Trust Income Return Mean", "信托收益型回报均值"),
                st.session_state.discretionary_trust_income_return_mean,
                "discretionary_trust_income_return_mean_input",
                decimals=1,
            )
            discretionary_trust_income_return_std = percentage_text_input(
                t("Trust Income Return Std", "信托收益型回报波动"),
                st.session_state.discretionary_trust_income_return_std,
                "discretionary_trust_income_return_std_input",
                decimals=1,
            )
        with dt3:
            discretionary_trust_capital_return_mean = percentage_text_input(
                t("Trust Capital Return Mean", "信托资本增值回报均值"),
                st.session_state.discretionary_trust_capital_return_mean,
                "discretionary_trust_capital_return_mean_input",
                decimals=1,
            )
            discretionary_trust_capital_return_std = percentage_text_input(
                t("Trust Capital Return Std", "信托资本增值回报波动"),
                st.session_state.discretionary_trust_capital_return_std,
                "discretionary_trust_capital_return_std_input",
                decimals=1,
            )
        discretionary_trust_excluded_income_pct = percentage_text_input(
            t("Excluded Income % of Total Trust Income", "豁免收入占信托总收入比例"),
            st.session_state.discretionary_trust_excluded_income_pct,
            "discretionary_trust_excluded_income_pct_input",
            decimals=1,
            help_text=t("Enter the confirmed excluded share as a percentage of modelled trust income.", "按模型计算的信托总收入输入已确认的豁免比例。"),
        )
        discretionary_trust_subject_to_minimum_tax = st.checkbox(
            t("Trust is subject to the draft minimum tax", "该信托适用最低税草案"),
            value=bool(st.session_state.discretionary_trust_subject_to_minimum_tax),
        )
        if not is_one_person_mode:
            discretionary_trust_ownership_person1 = percentage_text_input(
                t("Person 1 Trust Distribution", "人物 1 信托分配比例"),
                st.session_state.discretionary_trust_ownership_person1_pct / 100.0,
                "discretionary_trust_ownership_person1_input",
                decimals=1,
            ) * 100.0

    elif active_input_section == "cash_surplus":
        st.subheader(t("Cash Surplus Strategy", "现金盈余策略"))
        st.caption(t(
            "Choose where annual surplus cash is directed after spending, tax, contributions and scheduled principal-and-interest loan payments.",
            "选择在支出、税款、缴款及计划内本息还款之后，年度现金盈余的优先去向。",
        ))
        candidate_surplus_profiles = {
            "Home Offset > Home Loan > Cash Reserve > Invest": ["main_residence_offset", "main_residence_repayment", "cash_reserve", "non_super"],
            "Cash Reserve > Home Offset > Invest": ["cash_reserve", "main_residence_offset", "non_super"],
            "Investment Debt > Property Loan > Invest": ["non_deductible_repayment", "investment_deductible_repayment", "property_loan_repayment", "non_super"],
            "Offsets First > Invest": ["main_residence_offset", "property_loan_offset", "non_deductible_offset", "investment_deductible_offset", "non_super"],
            "Invest All Surplus": ["non_super"],
        }
        allowed_surplus_destinations = {"cash_reserve", "main_residence_offset", "main_residence_repayment"}
        if module_non_super_enabled:
            allowed_surplus_destinations.add("non_super")
        if module_property_enabled:
            allowed_surplus_destinations.update({"property_loan_offset", "property_loan_repayment"})
        if module_investment_debt_enabled:
            allowed_surplus_destinations.update({"non_deductible_offset", "non_deductible_repayment", "investment_deductible_offset", "investment_deductible_repayment"})
        surplus_destination_labels = {
            "cash_reserve": t("Cash Reserve", "现金储备"),
            "non_super": t("Non-super Investment", "非 Super 投资"),
            "main_residence_offset": t("Home Loan Offset", "自住房贷款 Offset"),
            "main_residence_repayment": t("Home Loan Repayment", "自住房贷款还款"),
            "property_loan_offset": t("Property Loan Offset", "投资物业贷款 Offset"),
            "property_loan_repayment": t("Property Loan Repayment", "投资物业贷款还款"),
            "non_deductible_offset": t("Non-deductible Investment Offset", "不可抵扣投资债务 Offset"),
            "non_deductible_repayment": t("Non-deductible Investment Debt", "不可抵扣投资债务"),
            "investment_deductible_offset": t("Deductible Investment Offset", "可抵扣投资债务 Offset"),
            "investment_deductible_repayment": t("Deductible Investment Debt", "可抵扣投资债务"),
        }
        surplus_profiles = {}
        for candidate_order in candidate_surplus_profiles.values():
            filtered_order = [item for item in candidate_order if item in allowed_surplus_destinations]
            if not filtered_order:
                filtered_order = ["cash_reserve"]
            filtered_label = " > ".join(surplus_destination_labels[item] for item in filtered_order)
            surplus_profiles.setdefault(filtered_label, filtered_order)
        current_surplus_profile = st.session_state.get("surplus_allocation_profile", "")
        surplus_profile_index = list(surplus_profiles).index(current_surplus_profile) if current_surplus_profile in surplus_profiles else 0
        surplus_allocation_profile = st.selectbox(
            t("Annual Surplus Allocation", "年度盈余分配"),
            options=list(surplus_profiles),
            index=surplus_profile_index,
        )
        surplus_allocation_order = surplus_profiles[surplus_allocation_profile]
        cash_reserve_target = currency_text_input(
            t("Cash Reserve Target", "现金储备目标"),
            st.session_state.cash_reserve_target,
            "cash_reserve_target_input",
        )

    elif active_input_section == "investment_debt":
        st.subheader(t("Investment Debt", "投资债务"))
        st.info(t(
            "This module excludes the main-residence home loan. It also excludes the deductible residential-investment-property loan when that module is active; both are entered on the Property page.",
            "本模块不包括主住宅贷款；启用住宅投资物业时，也不包括该物业的可抵扣贷款。这两类贷款均在“物业”页面输入。",
        ))
        id1, id2 = st.columns(2)
        with id1:
            st.markdown(f"#### {t('Other Non-deductible Investment Debt', '其他不可抵扣投资债务')}")
            non_deductible_debt_balance = currency_text_input(
                t("Opening Balance", "期初余额"),
                st.session_state.non_deductible_debt_balance,
                "non_deductible_debt_balance_input",
            )
            non_deductible_interest_rate = percentage_text_input(
                t("Interest Rate", "利率"),
                st.session_state.non_deductible_interest_rate,
                "non_deductible_interest_rate_input",
                decimals=2,
            )
            non_deductible_annual_repayment = currency_text_input(
                t("Annual Repayment", "年度还款额"),
                st.session_state.non_deductible_annual_repayment,
                "non_deductible_annual_repayment_input",
                help_text=t("Total annual principal-and-interest repayment, excluding optional extra repayments.", "年度本息还款总额，不包括可选的额外还款。"),
            )
            non_deductible_offset_balance = currency_text_input(
                t("Offset Balance", "Offset 余额"),
                st.session_state.non_deductible_offset_balance,
                "non_deductible_offset_balance_input",
            )
        with id2:
            st.markdown(f"#### {t('Other Deductible Investment Debt', '其他可抵扣投资债务')}")
            investment_deductible_debt_balance = currency_text_input(
                t("Opening Balance", "期初余额"),
                st.session_state.investment_deductible_debt_balance,
                "investment_deductible_debt_balance_input",
            )
            investment_deductible_interest_rate = percentage_text_input(
                t("Interest Rate", "利率"),
                st.session_state.investment_deductible_interest_rate,
                "investment_deductible_interest_rate_input",
                decimals=2,
            )
            investment_deductible_annual_repayment = currency_text_input(
                t("Annual Repayment", "年度还款额"),
                st.session_state.investment_deductible_annual_repayment,
                "investment_deductible_annual_repayment_input",
                help_text=t("Total annual principal-and-interest repayment, excluding optional extra repayments.", "年度本息还款总额，不包括可选的额外还款。"),
            )
            investment_deductible_offset_balance = currency_text_input(
                t("Offset Balance", "Offset 余额"),
                st.session_state.investment_deductible_offset_balance,
                "investment_deductible_offset_balance_input",
            )

    elif active_input_section == "contributions":
        st.subheader(t("Contribution Schedule", "缴款计划"))
        contribution_person_options = ["Person 1"] if is_one_person_mode else ["Person 1", "Person 2"]

        contribution_source_df = st.session_state.contribution_events_df.copy()
        if is_one_person_mode and not contribution_source_df.empty:
            contribution_source_df = contribution_source_df[contribution_source_df["person"] != "Person 2"].reset_index(drop=True)
            st.caption(t("Single-person mode automatically ignores any existing Person 2 contribution rows.", "单人模式会自动忽略现有的 Person 2 缴款行。"))

        contribution_events_df = st.data_editor(
            contribution_source_df,
            key=input_editor_key(f"contribution_events_editor_{household_mode}"),
            num_rows="dynamic",
            width="stretch",
            column_config={
                "financial_year": st.column_config.NumberColumn(
                    t("Financial Year", "财政年度"),
                    min_value=2000,
                    step=1,
                ),
                "person": st.column_config.SelectboxColumn(
                    t("Person", "人物"),
                    options=contribution_person_options,
                ),
                "contribution_type": st.column_config.SelectboxColumn(
                    t("Contribution Type", "缴款类型"),
                    options=["personal_deductible", "non_concessional"],
                ),
                "amount": st.column_config.NumberColumn(
                    t("Amount", "金额"),
                    min_value=0.0,
                    step=1000.0,
                    format="$%.0f",
                ),
            },
        )
        if is_one_person_mode:
            stored_events = st.session_state.contribution_events_df
            contribution_events_df = pd.concat(
                [contribution_events_df, stored_events.loc[stored_events["person"] == "Person 2"]],
                ignore_index=True,
            )

    elif active_input_section == "returns":
        # Model Settings are deliberately editable even when they started from
        # a named preset. Applying a change switches the scenario to Custom.
        if True:
            st.subheader(t("Return Assumptions", "回报假设"))
            inflation_rate = percentage_number_input(
                t("Inflation Rate", "通胀率"),
                st.session_state.inflation_rate,
                "inflation_rate_step_input",
                decimals=1,
                help_text=t("Inflation used to index salary and spending assumptions.", "用于收入与支出递增的 inflation 假设。"),
            )

            if module_super_enabled:
                st.markdown(f"#### {t('Super Returns', 'Super 回报')}")
                super_mean_col, super_risk_col = st.columns(2)
                with super_mean_col:
                    super_income_return_mean = percentage_number_input(
                        t("Income Return Mean", "收益型回报均值"),
                        st.session_state.super_income_return_mean,
                        "super_income_return_mean_step_input",
                        decimals=1,
                        help_text=t("Expected annual income-style return on super assets.", "养老金资产的年度收益型回报假设。"),
                    )
                    super_capital_return_mean = percentage_number_input(
                        t("Capital Return Mean", "资本增值回报均值"),
                        st.session_state.super_capital_return_mean,
                        "super_capital_return_mean_step_input",
                        decimals=1,
                        help_text=t("Expected annual capital growth on super assets.", "养老金资产的年度资本增值回报假设。"),
                    )
                with super_risk_col:
                    super_income_return_std = percentage_number_input(
                        t("Income Return Volatility", "收益型回报波动"),
                        st.session_state.super_income_return_std,
                        "super_income_return_std_step_input",
                        decimals=1,
                        min_percent=0.0,
                    )
                    super_capital_return_std = percentage_number_input(
                        t("Capital Return Volatility", "资本增值回报波动"),
                        st.session_state.super_capital_return_std,
                        "super_capital_return_std_step_input",
                        decimals=1,
                        min_percent=0.0,
                    )

            if module_non_super_enabled:
                st.markdown(f"#### {t('Non-Super Returns', '非 Super 回报')}")
                non_super_mean_col, non_super_risk_col = st.columns(2)
                with non_super_mean_col:
                    non_super_income_return_mean = percentage_number_input(
                        t("Income Return Mean", "收益型回报均值"),
                        st.session_state.non_super_income_return_mean,
                        "non_super_income_return_mean_step_input",
                        decimals=1,
                    )
                    non_super_capital_return_mean = percentage_number_input(
                        t("Capital Return Mean", "资本增值回报均值"),
                        st.session_state.non_super_capital_return_mean,
                        "non_super_capital_return_mean_step_input",
                        decimals=1,
                    )
                with non_super_risk_col:
                    non_super_income_return_std = percentage_number_input(
                        t("Income Return Volatility", "收益型回报波动"),
                        st.session_state.non_super_income_return_std,
                        "non_super_income_return_std_step_input",
                        decimals=1,
                        min_percent=0.0,
                    )
                    non_super_capital_return_std = percentage_number_input(
                        t("Capital Return Volatility", "资本增值回报波动"),
                        st.session_state.non_super_capital_return_std,
                        "non_super_capital_return_std_step_input",
                        decimals=1,
                        min_percent=0.0,
                    )
        else:
            selected_preset = preset_choice if preset_choice in runtime_presets else "Base Case"
            selected_values = runtime_presets[selected_preset]

            st.subheader(t("Return Assumptions", "回报假设"))
            st.info(
                t(
                    f"Using values from Assumption Settings Panel: {selected_preset}",
                    f"使用假设设置面板中的参数：{selected_preset}",
                )
            )

            assumption_rows = []
            if module_super_enabled:
                assumption_rows.extend([
                    (t("Super Income Return Mean", "养老金收益型回报均值"), selected_values["super_income_return_mean"] * 100.0),
                    (t("Super Income Return Std", "养老金收益型回报波动"), selected_values["super_income_return_std"] * 100.0),
                    (t("Super Capital Return Mean", "养老金资本增值回报均值"), selected_values["super_capital_return_mean"] * 100.0),
                    (t("Super Capital Return Std", "养老金资本增值回报波动"), selected_values["super_capital_return_std"] * 100.0),
                ])
            if module_non_super_enabled:
                assumption_rows.extend([
                    (t("Non-Super Income Return Mean", "非养老金收益型回报均值"), selected_values["non_super_income_return_mean"] * 100.0),
                    (t("Non-Super Income Return Std", "非养老金收益型回报波动"), selected_values["non_super_income_return_std"] * 100.0),
                    (t("Non-Super Capital Return Mean", "非养老金资本增值回报均值"), selected_values["non_super_capital_return_mean"] * 100.0),
                    (t("Non-Super Capital Return Std", "非养老金资本增值回报波动"), selected_values["non_super_capital_return_std"] * 100.0),
                ])
            assumption_rows.append((t("Inflation Rate", "通胀率"), selected_values["inflation_rate"] * 100.0))
            display_df = pd.DataFrame(assumption_rows, columns=[t("Assumption", "假设"), t("Value", "数值")])
            st.dataframe(
                display_df,
                width="stretch",
                hide_index=True,
                column_config={
                    t("Assumption", "假设"): st.column_config.TextColumn(t("Assumption", "假设")),
                    t("Value", "数值"): st.column_config.NumberColumn(t("Value", "数值"), format="%.1f%%"),
                },
            )

            super_income_return_mean = float(selected_values["super_income_return_mean"])
            super_income_return_std = float(selected_values["super_income_return_std"])
            super_capital_return_mean = float(selected_values["super_capital_return_mean"])
            super_capital_return_std = float(selected_values["super_capital_return_std"])
            non_super_income_return_mean = float(selected_values["non_super_income_return_mean"])
            non_super_income_return_std = float(selected_values["non_super_income_return_std"])
            non_super_capital_return_mean = float(selected_values["non_super_capital_return_mean"])
            non_super_capital_return_std = float(selected_values["non_super_capital_return_std"])
            inflation_rate = float(selected_values["inflation_rate"])

    elif active_input_section == "cgt_reform":
        st.divider()
        st.subheader(t("2026 Budget CGT Reform", "2026 Budget CGT 改革"))
        st.caption(t(
            "From 2027-28, the pooled model separates deferred pre-1 July 2027 gains from indexed real gains and estimates the Division 119 30% minimum-tax top-up.",
            "从 2027–28 财年起，汇总资产池会区分 2027年7月1日前递延增值与指数化后的实际增值，并估算 Division 119 的 30% 最低税补税。",
        ))
        cgt_reform_enabled = st.checkbox(
            t("Apply legislated 2026 Budget CGT reform", "应用已立法的 2026 Budget CGT 改革"),
            value=bool(st.session_state.cgt_reform_enabled),
        )
        cg1, cg2, cg3 = st.columns(3)
        with cg1:
            cgt_asset_acquired_before_2027 = st.checkbox(
                t("Pool held before 1 July 2027", "资产池在 2027年7月1日前已持有"),
                value=bool(st.session_state.cgt_asset_acquired_before_2027),
            )
            non_super_transition_value_2027 = currency_text_input(
                t("Market Value at 30 June 2027", "2027年6月30日市场价值"),
                st.session_state.non_super_transition_value_2027,
                "non_super_transition_value_2027_input",
                help_text=t("Used to split protected pre-reform gains from post-reform real gains.", "用于区分改革前受保护增值与改革后的实际增值。"),
            )
        with cg2:
            non_super_opening_capital_losses = currency_text_input(
                t("Opening Carried-Forward Capital Losses", "期初结转资本亏损"),
                st.session_state.non_super_opening_capital_losses,
                "non_super_opening_capital_losses_input",
            )
            cgt_indexation_rate = percentage_text_input(
                t("Annual CPI Indexation Estimate", "年度 CPI 指数化估计"),
                st.session_state.cgt_indexation_rate,
                "cgt_indexation_rate_input",
                decimals=2,
                help_text=t("Projection estimate only; actual tax calculations use published CPI index numbers.", "仅用于预测；实际报税应使用正式公布的 CPI 指数。"),
            )
        with cg3:
            cgt_asset_category = st.selectbox(
                t("CGT Asset Category", "CGT 资产类别"),
                options=["Other", "New residential dwelling", "Affordable housing"],
                index=["Other", "New residential dwelling", "Affordable housing"].index(st.session_state.cgt_asset_category),
            )
            cgt_new_residential_method = st.selectbox(
                t("New/Affordable Housing Method", "新建／可负担住房计算方式"),
                options=["Indexation and 30% minimum tax", "50% discount"],
                index=["Indexation and 30% minimum tax", "50% discount"].index(st.session_state.cgt_new_residential_method),
                help=t("Relevant only when the asset category is new residential dwelling or affordable housing.", "仅在资产类别为新建住宅或可负担住房时适用。"),
            )
        cge1, cge2 = st.columns(2)
        with cge1:
            cgt_held_at_least_12_months = st.checkbox(
                t("Asset pool held at least 12 months", "资产池持有至少 12 个月"),
                value=bool(st.session_state.cgt_held_at_least_12_months),
            )
        with cge2:
            cgt_minimum_tax_exempt = st.checkbox(
                t("Minimum-tax exemption confirmed", "已确认符合最低税豁免"),
                value=bool(st.session_state.cgt_minimum_tax_exempt),
                help=t("Use only for a confirmed statutory payment-recipient exemption.", "仅在确认符合法定政府付款领取者豁免时使用。"),
            )
        st.warning(t(
            "This is a homogeneous pooled-asset estimate. The 1 July 2027 transition allocation and annual CPI projection must be replaced with actual asset records and published CPI for tax return work.",
            "这是同质化资产池估算。用于报税时，必须以实际资产记录和正式 CPI 替换 2027年7月1日过渡分配及年度 CPI 预测。",
        ))

    elif active_input_section == "simulation":
        st.subheader(t("Simulation", "模拟设置"))
        st.caption(t(
            f"Monte Carlo simulations: {int(st.session_state.number_of_simulations):,} · controlled by Simulation Depth below.",
            f"蒙特卡洛模拟次数：{int(st.session_state.number_of_simulations):,} · 由下方的模拟深度控制。",
        ))
        number_of_simulations = int(st.session_state.number_of_simulations)
        random_seed = st.number_input(
            t("Random Seed", "随机种子"),
            min_value=0,
            max_value=MAX_RANDOM_SEED,
            value=min(max(int(st.session_state.random_seed), 0), MAX_RANDOM_SEED),
            step=1,
        )
        


    apply_inputs_button = st.form_submit_button(
        t("Apply Inputs", "应用输入"),
        width="stretch",
        on_click=mark_assumption_settings_custom if active_input_section == "returns" else None,
    )
    if apply_inputs_button and active_input_section == "report":
        if scenario_identity == "named" and not scenario_name_input.strip():
            input_field_errors.append("report_title")
            st.error(t("Enter a name for this scenario before applying.", "请先输入自定义情景名称，再应用。"))
        else:
            report_title = scenario_name_input.strip() if scenario_identity == "named" else ""
    if active_input_section == "large_expenses":
        if apply_inputs_button:
            try:
                pending_expenses = normalise_large_expenses(expense_draft_df.to_dict("records"))
            except ValueError as exc:
                st.session_state.large_expense_draft_error = int(str(exc))
            else:
                st.session_state.large_expense_draft_error = None
                if pending_expenses != large_expenses:
                    large_expenses = pending_expenses
                    st.session_state.large_expense_editor_version += 1
        error_row = st.session_state.large_expense_draft_error
        if error_row is not None:
            input_field_errors.append("large_expenses")
            st.error(t(
                f"Row {error_row}: Enter a whole financial year from 2000 to 9999 and a positive amount with no more than two decimal places. Correct or delete the row, then apply again.",
                f"第 {error_row} 行：请输入 2000 至 9999 之间的整数财年及大于零、最多两位小数的金额。请更正或删除该行，再应用输入。",
            ))
        if large_expenses:
            by_year = {}
            for expense in large_expenses:
                by_year.setdefault(expense["financial_year"], []).append(expense["amount"])
            note_count = sum(bool(expense["note"]) for expense in large_expenses)
            count = len(large_expenses)
            receipt_title = t(
                f"Saved expenses: {count} · with notes: {note_count}",
                f"已保存 {count} 笔支出 · {note_count} 笔有备注",
            )
            if error_row is not None:
                receipt_title = t(f"Previously {receipt_title.lower()}", f"上次{receipt_title}")
            first_year = int(start_financial_year)
            last_year = first_year + int(projection_years) - 1
            groups = []
            for year, amounts in sorted(by_year.items()):
                count_label = t(f"{len(amounts)} item" + ("s" if len(amounts) != 1 else ""), f"{len(amounts)} 笔")
                outside = t(" · Outside projection", " · 超出预测期") if not first_year <= year <= last_year else ""
                groups.append(
                    f"<div><dt>FY{year} · {count_label}{outside}</dt><dd>{aud(math.fsum(amounts))}</dd></div>"
                )
            st.markdown(
                f'<div class="expense-receipt" role="status"><strong>{receipt_title}</strong>'
                '<dl>' + "".join(groups) + '</dl></div>',
                unsafe_allow_html=True,
            )
        else:
            st.caption(t("No one-off expenses are saved.", "目前没有已保存的一次性支出。"))
    if active_input_section in {"projection", "person1"} and person1_retirement_age < person1_current_age and person1_annual_income > 0:
        input_field_errors.append("person1_retirement_age")
        st.error(retirement_income_mismatch("person1", person1_current_age, person1_retirement_age).replace("$", r"\$"))
        person1_current_age = st.session_state.person1_current_age
        person1_retirement_age = st.session_state.person1_retirement_age
        person1_annual_income = st.session_state.person1_annual_income
    if not is_one_person_mode and active_input_section in {"projection", "person2"} and person2_retirement_age < person2_current_age and person2_annual_income > 0:
        input_field_errors.append("person2_retirement_age")
        st.error(retirement_income_mismatch("person2", person2_current_age, person2_retirement_age).replace("$", r"\$"))
        person2_current_age = st.session_state.person2_current_age
        person2_retirement_age = st.session_state.person2_retirement_age
        person2_annual_income = st.session_state.person2_annual_income
    if apply_inputs_button and not input_field_errors:
        st.toast(t("Inputs applied.", "输入已应用。"))

# ============================================================
# SECTION: SESSION UPDATE
# ============================================================

st.session_state.start_financial_year = int(start_financial_year)
st.session_state.projection_years = int(projection_years)
st.session_state.retirement_spending_trigger = retirement_spending_trigger
st.session_state.household_mode = household_mode
st.session_state.value_mode = value_mode
st.session_state.workspace_mode = workspace_mode
st.session_state.show_assumption_panel = bool(show_assumption_panel)
st.session_state.show_live_input_checks = bool(show_live_input_checks)
st.session_state.report_title = report_title
st.session_state.large_expenses = large_expenses
st.session_state.person1_name = person1_name
st.session_state.person2_name = person2_name
st.session_state.person1_current_age = int(person1_current_age)
st.session_state.person2_current_age = int(person2_current_age)
st.session_state.person1_retirement_age = int(person1_retirement_age)
st.session_state.person2_retirement_age = int(person2_retirement_age)
st.session_state.person1_pension_start_age = int(person1_pension_start_age)
st.session_state.person2_pension_start_age = int(person2_pension_start_age)
st.session_state.person1_accum_super_balance = person1_accum_super_balance
st.session_state.person1_pension_super_balance = person1_pension_super_balance
st.session_state.person2_accum_super_balance = person2_accum_super_balance
st.session_state.person2_pension_super_balance = person2_pension_super_balance
st.session_state.person1_accum_super_cost_base = person1_accum_super_cost_base
st.session_state.person1_pension_super_cost_base = person1_pension_super_cost_base
st.session_state.person2_accum_super_cost_base = person2_accum_super_cost_base
st.session_state.person2_pension_super_cost_base = person2_pension_super_cost_base
st.session_state.person1_transfer_balance_cap = person1_transfer_balance_cap
st.session_state.person2_transfer_balance_cap = person2_transfer_balance_cap
st.session_state.person1_annual_income = person1_annual_income
st.session_state.person2_annual_income = person2_annual_income
st.session_state.non_super_balance = non_super_balance
st.session_state.non_super_cost_base = non_super_cost_base
st.session_state.cash_reserve_balance = cash_reserve_balance
st.session_state.cash_reserve_floor = cash_reserve_floor
st.session_state.cash_reserve_target = cash_reserve_target
st.session_state.main_residence_value = main_residence_value
st.session_state.main_residence_capital_growth_rate = main_residence_capital_growth_rate
st.session_state.main_residence_loan_balance = main_residence_loan_balance
st.session_state.main_residence_interest_rate = main_residence_interest_rate
st.session_state.main_residence_annual_loan_repayment = main_residence_annual_loan_repayment
st.session_state.main_residence_offset_balance = main_residence_offset_balance
st.session_state.non_deductible_debt_balance = non_deductible_debt_balance
st.session_state.non_deductible_interest_rate = non_deductible_interest_rate
st.session_state.non_deductible_annual_repayment = non_deductible_annual_repayment
st.session_state.non_deductible_offset_balance = non_deductible_offset_balance
st.session_state.deductible_offset_balance = deductible_offset_balance
st.session_state.investment_deductible_debt_balance = investment_deductible_debt_balance
st.session_state.investment_deductible_interest_rate = investment_deductible_interest_rate
st.session_state.investment_deductible_annual_repayment = investment_deductible_annual_repayment
st.session_state.investment_deductible_offset_balance = investment_deductible_offset_balance
st.session_state.surplus_allocation_profile = surplus_allocation_profile
st.session_state.surplus_allocation_order = surplus_allocation_order
st.session_state.non_super_estate_reserve = non_super_estate_reserve
st.session_state.property_estate_reserve = property_estate_reserve
st.session_state.drawdown_profile = drawdown_profile
st.session_state.withdrawal_order = withdrawal_order
st.session_state.cgt_reform_enabled = bool(cgt_reform_enabled)
st.session_state.cgt_asset_acquired_before_2027 = bool(cgt_asset_acquired_before_2027)
st.session_state.non_super_transition_value_2027 = non_super_transition_value_2027
st.session_state.non_super_opening_capital_losses = non_super_opening_capital_losses
st.session_state.cgt_indexation_rate = cgt_indexation_rate
st.session_state.cgt_asset_category = cgt_asset_category
st.session_state.cgt_new_residential_method = cgt_new_residential_method
st.session_state.cgt_held_at_least_12_months = bool(cgt_held_at_least_12_months)
st.session_state.cgt_minimum_tax_exempt = bool(cgt_minimum_tax_exempt)
st.session_state.residential_property_enabled = bool(module_property_enabled)
st.session_state.residential_property_value = residential_property_value
st.session_state.residential_property_sale_cost_rate = residential_property_sale_cost_rate
st.session_state.residential_property_loan_balance = residential_property_loan_balance
st.session_state.residential_property_annual_loan_repayment = residential_property_annual_loan_repayment
st.session_state.residential_property_gross_rent = residential_property_gross_rent
st.session_state.residential_property_operating_expenses = residential_property_operating_expenses
st.session_state.residential_property_interest_rate = residential_property_interest_rate
st.session_state.residential_property_capital_growth_rate = residential_property_capital_growth_rate
st.session_state.residential_property_rent_growth_rate = residential_property_rent_growth_rate
st.session_state.residential_property_expense_growth_rate = residential_property_expense_growth_rate
st.session_state.residential_property_opening_quarantined_loss = residential_property_opening_quarantined_loss
st.session_state.residential_property_acquired_before_budget_time = bool(residential_property_acquired_before_budget_time)
st.session_state.residential_property_is_new_build = bool(residential_property_is_new_build)
st.session_state.residential_property_is_exempt_housing = bool(residential_property_is_exempt_housing)
st.session_state.residential_property_ownership_person1_pct = residential_property_ownership_person1
st.session_state.discretionary_trust_enabled = bool(module_trust_enabled)
st.session_state.discretionary_trust_balance = discretionary_trust_balance
st.session_state.discretionary_trust_cost_base = discretionary_trust_cost_base
st.session_state.discretionary_trust_income_return_mean = discretionary_trust_income_return_mean
st.session_state.discretionary_trust_income_return_std = discretionary_trust_income_return_std
st.session_state.discretionary_trust_capital_return_mean = discretionary_trust_capital_return_mean
st.session_state.discretionary_trust_capital_return_std = discretionary_trust_capital_return_std
st.session_state.discretionary_trust_excluded_income_pct = discretionary_trust_excluded_income_pct
st.session_state.discretionary_trust_net_income = discretionary_trust_net_income
st.session_state.discretionary_trust_excluded_income = discretionary_trust_excluded_income
st.session_state.discretionary_trust_income_growth_rate = discretionary_trust_income_growth_rate
st.session_state.discretionary_trust_subject_to_minimum_tax = bool(discretionary_trust_subject_to_minimum_tax)
st.session_state.discretionary_trust_ownership_person1_pct = discretionary_trust_ownership_person1
st.session_state.annual_living_expenses = annual_living_expenses
st.session_state.retirement_spending = retirement_spending
st.session_state.non_super_ownership_person1_pct = non_super_ownership_person1
st.session_state.cgt_discount_rate = cgt_discount_rate
st.session_state.preset_table_df = preset_table_df.copy()
st.session_state.contribution_events_df = contribution_events_df.copy()
st.session_state.super_income_return_mean = super_income_return_mean
st.session_state.super_income_return_std = super_income_return_std
st.session_state.super_capital_return_mean = super_capital_return_mean
st.session_state.super_capital_return_std = super_capital_return_std
st.session_state.non_super_income_return_mean = non_super_income_return_mean
st.session_state.non_super_income_return_std = non_super_income_return_std
st.session_state.non_super_capital_return_mean = non_super_capital_return_mean
st.session_state.non_super_capital_return_std = non_super_capital_return_std
st.session_state.inflation_rate = inflation_rate
st.session_state.number_of_simulations = int(number_of_simulations)
st.session_state.random_seed = int(random_seed)

if apply_inputs_button and not run_button and not input_field_errors:
    st.rerun()

# ============================================================
# SECTION: BASE INPUT MAP
# ============================================================

base_inputs = {
    "report_title": st.session_state.report_title,
    "large_expenses": st.session_state.large_expenses,
    "person1_name": st.session_state.person1_name,
    "person2_name": "" if is_one_person_mode else st.session_state.person2_name,
    "start_financial_year": int(st.session_state.start_financial_year),
    "projection_years": int(st.session_state.projection_years),
    "retirement_spending_trigger": "Either Retired" if is_one_person_mode else st.session_state.retirement_spending_trigger,
    "household_mode": st.session_state.household_mode,
    "module_second_person_enabled": bool(st.session_state.module_second_person_enabled),
    "module_super_enabled": bool(st.session_state.module_super_enabled),
    "module_pension_enabled": True,
    "module_non_super_enabled": bool(st.session_state.module_non_super_enabled),
    "module_property_enabled": bool(st.session_state.module_property_enabled),
    "module_trust_enabled": bool(st.session_state.module_trust_enabled),
    "module_cash_surplus_enabled": bool(st.session_state.module_cash_surplus_enabled),
    "module_investment_debt_enabled": bool(st.session_state.module_investment_debt_enabled),
    "module_non_deductible_debt_enabled": bool(st.session_state.module_investment_debt_enabled),
    "module_deductible_debt_enabled": bool(st.session_state.module_investment_debt_enabled),
    "ui_language": st.session_state.ui_language,
    "person1_current_age": int(st.session_state.person1_current_age),
    "person2_current_age": 0 if is_one_person_mode else int(st.session_state.person2_current_age),
    "person1_retirement_age": int(st.session_state.person1_retirement_age),
    "person2_retirement_age": 0 if is_one_person_mode else int(st.session_state.person2_retirement_age),
    "person1_pension_start_age": int(st.session_state.person1_pension_start_age),
    "person2_pension_start_age": 0 if is_one_person_mode else int(st.session_state.person2_pension_start_age),
    "person1_accum_super_balance": float(st.session_state.person1_accum_super_balance),
    "person1_pension_super_balance": float(st.session_state.person1_pension_super_balance),
    "person2_accum_super_balance": 0.0 if is_one_person_mode else float(st.session_state.person2_accum_super_balance),
    "person2_pension_super_balance": 0.0 if is_one_person_mode else float(st.session_state.person2_pension_super_balance),
    "person1_transfer_balance_cap": float(st.session_state.person1_transfer_balance_cap),
    "person2_transfer_balance_cap": 0.0 if is_one_person_mode else float(st.session_state.person2_transfer_balance_cap),
    "non_super_balance": float(st.session_state.non_super_balance),
    "non_super_cost_base": float(st.session_state.non_super_cost_base),
    "cash_reserve_balance": float(st.session_state.cash_reserve_balance),
    "cash_reserve_floor": float(st.session_state.cash_reserve_floor),
    "cash_reserve_target": float(st.session_state.cash_reserve_target),
    "main_residence_value": float(st.session_state.main_residence_value),
    "main_residence_capital_growth_rate": float(st.session_state.main_residence_capital_growth_rate),
    "main_residence_loan_balance": float(st.session_state.main_residence_loan_balance),
    "main_residence_interest_rate": float(st.session_state.main_residence_interest_rate),
    "main_residence_annual_loan_repayment": float(st.session_state.main_residence_annual_loan_repayment),
    "main_residence_offset_balance": float(st.session_state.main_residence_offset_balance),
    "non_deductible_debt_balance": float(st.session_state.non_deductible_debt_balance),
    "non_deductible_interest_rate": float(st.session_state.non_deductible_interest_rate),
    "non_deductible_annual_repayment": float(st.session_state.non_deductible_annual_repayment),
    "non_deductible_offset_balance": float(st.session_state.non_deductible_offset_balance),
    "deductible_offset_balance": float(st.session_state.deductible_offset_balance),
    "investment_deductible_debt_balance": float(st.session_state.investment_deductible_debt_balance),
    "investment_deductible_interest_rate": float(st.session_state.investment_deductible_interest_rate),
    "investment_deductible_annual_repayment": float(st.session_state.investment_deductible_annual_repayment),
    "investment_deductible_offset_balance": float(st.session_state.investment_deductible_offset_balance),
    "surplus_allocation_order": list(st.session_state.surplus_allocation_order),
    "surplus_allocation_profile": st.session_state.surplus_allocation_profile,
    "non_super_estate_reserve": float(st.session_state.non_super_estate_reserve),
    "property_estate_reserve": float(st.session_state.property_estate_reserve),
    "withdrawal_order": list(st.session_state.withdrawal_order),
    "cgt_reform_enabled": bool(st.session_state.cgt_reform_enabled),
    "cgt_asset_acquired_before_2027": bool(st.session_state.cgt_asset_acquired_before_2027),
    "non_super_transition_value_2027": float(st.session_state.non_super_transition_value_2027),
    "non_super_opening_capital_losses": float(st.session_state.non_super_opening_capital_losses),
    "cgt_indexation_rate": float(st.session_state.cgt_indexation_rate),
    "cgt_asset_category": st.session_state.cgt_asset_category,
    "cgt_new_residential_method": st.session_state.cgt_new_residential_method,
    "cgt_held_at_least_12_months": bool(st.session_state.cgt_held_at_least_12_months),
    "cgt_minimum_tax_exempt": bool(st.session_state.cgt_minimum_tax_exempt),
    "residential_property_enabled": bool(st.session_state.residential_property_enabled),
    "residential_property_value": float(st.session_state.residential_property_value),
    "residential_property_loan_balance": float(st.session_state.residential_property_loan_balance),
    "residential_property_annual_loan_repayment": float(st.session_state.residential_property_annual_loan_repayment),
    "residential_property_sale_cost_rate": float(st.session_state.residential_property_sale_cost_rate),
    "residential_property_gross_rent": float(st.session_state.residential_property_gross_rent),
    "residential_property_operating_expenses": float(st.session_state.residential_property_operating_expenses),
    "residential_property_interest_rate": float(st.session_state.residential_property_interest_rate),
    "residential_property_capital_growth_rate": float(st.session_state.residential_property_capital_growth_rate),
    "residential_property_rent_growth_rate": float(st.session_state.residential_property_rent_growth_rate),
    "residential_property_expense_growth_rate": float(st.session_state.residential_property_expense_growth_rate),
    "residential_property_opening_quarantined_loss": float(st.session_state.residential_property_opening_quarantined_loss),
    "residential_property_acquired_before_budget_time": bool(st.session_state.residential_property_acquired_before_budget_time),
    "residential_property_is_new_build": bool(st.session_state.residential_property_is_new_build),
    "residential_property_is_exempt_housing": bool(st.session_state.residential_property_is_exempt_housing),
    "residential_property_ownership_person1": 1.0 if is_one_person_mode else float(st.session_state.residential_property_ownership_person1_pct) / 100.0,
    "discretionary_trust_enabled": bool(st.session_state.discretionary_trust_enabled),
    "discretionary_trust_balance": float(st.session_state.discretionary_trust_balance),
    "discretionary_trust_cost_base": float(st.session_state.discretionary_trust_cost_base),
    "discretionary_trust_income_return_mean": float(st.session_state.discretionary_trust_income_return_mean),
    "discretionary_trust_income_return_std": float(st.session_state.discretionary_trust_income_return_std),
    "discretionary_trust_capital_return_mean": float(st.session_state.discretionary_trust_capital_return_mean),
    "discretionary_trust_capital_return_std": float(st.session_state.discretionary_trust_capital_return_std),
    "discretionary_trust_excluded_income_pct": float(st.session_state.discretionary_trust_excluded_income_pct),
    "discretionary_trust_subject_to_minimum_tax": bool(st.session_state.discretionary_trust_subject_to_minimum_tax),
    "discretionary_trust_ownership_person1": 1.0 if is_one_person_mode else float(st.session_state.discretionary_trust_ownership_person1_pct) / 100.0,
    "person1_annual_income": float(st.session_state.person1_annual_income),
    "person2_annual_income": 0.0 if is_one_person_mode else float(st.session_state.person2_annual_income),
    "annual_living_expenses": float(st.session_state.annual_living_expenses),
    "retirement_spending": float(st.session_state.retirement_spending),
    "non_super_ownership_person1": 1.0 if is_one_person_mode else float(st.session_state.non_super_ownership_person1_pct) / 100.0,
    "cgt_discount_rate": float(st.session_state.cgt_discount_rate),
    "inflation_rate": float(st.session_state.inflation_rate),
    "super_income_return_mean": float(st.session_state.super_income_return_mean),
    "super_income_return_std": float(st.session_state.super_income_return_std),
    "super_capital_return_mean": float(st.session_state.super_capital_return_mean),
    "super_capital_return_std": float(st.session_state.super_capital_return_std),
    "non_super_income_return_mean": float(st.session_state.non_super_income_return_mean),
    "non_super_income_return_std": float(st.session_state.non_super_income_return_std),
    "non_super_capital_return_mean": float(st.session_state.non_super_capital_return_mean),
    "non_super_capital_return_std": float(st.session_state.non_super_capital_return_std),
    "number_of_simulations": int(st.session_state.number_of_simulations),
    "assumption_preset": preset_choice,
    "contribution_events": contribution_events_to_records(contribution_events_df, household_mode=household_mode),
    "person1_accum_super_cost_base": float(st.session_state.person1_accum_super_cost_base),
    "person1_pension_super_cost_base": float(st.session_state.person1_pension_super_cost_base),
    "person2_accum_super_cost_base": 0.0 if is_one_person_mode else float(st.session_state.person2_accum_super_cost_base),
    "person2_pension_super_cost_base": 0.0 if is_one_person_mode else float(st.session_state.person2_pension_super_cost_base),
}
base_inputs = apply_module_scope(base_inputs)

if show_live_input_checks:
    render_live_input_feedback(base_inputs)
else:
    render_light_input_badges(base_inputs)

# ============================================================
# SECTION: RUN LOGIC
# ============================================================

def build_scenario_inputs():
    if scenario_mode == "Single Scenario":
        if preset_choice == "Custom":
            scenario_inputs_map = {"Custom": base_inputs.copy()}
        else:
            scenario_inputs_map = {preset_choice: apply_preset_to_inputs(base_inputs, preset_choice, runtime_presets)}
    elif scenario_mode == "Compare Standard Presets":
        scenario_inputs_map = {
            "Conservative": apply_preset_to_inputs(base_inputs, "Conservative", runtime_presets),
            "Base Case": apply_preset_to_inputs(base_inputs, "Base Case", runtime_presets),
            "Optimistic": apply_preset_to_inputs(base_inputs, "Optimistic", runtime_presets),
        }
    elif scenario_mode == "Compare Asset Drawdown Strategies":
        strategy_base = (
            apply_preset_to_inputs(base_inputs, preset_choice, runtime_presets)
            if preset_choice in runtime_presets else base_inputs.copy()
        )
        scenario_inputs_map = {
            strategy_name: apply_strategy_profile(strategy_base, strategy_name)
            for strategy_name in STRATEGY_PROFILES
        }
    else:
        debt_base = (
            apply_preset_to_inputs(base_inputs, preset_choice, runtime_presets)
            if preset_choice in runtime_presets else base_inputs.copy()
        )
        scenario_inputs_map = {
            strategy_name: apply_debt_strategy_profile(debt_base, strategy_name)
            for strategy_name in DEBT_STRATEGY_PROFILES
        }

    return {
        scenario_name: apply_module_scope(scenario_inputs)
        for scenario_name, scenario_inputs in scenario_inputs_map.items()
    }


scenario_inputs_map = build_scenario_inputs()
if run_button and st.session_state.large_expense_draft_error is not None:
    run_feedback.error(t(
        "Correct the highlighted inputs in the large-expense table and apply them before running the simulation.",
        "请更正大额支出表格中标出的输入，应用后再运行模拟。",
    ))
elif run_button and input_field_errors:
    run_feedback.error(t(
        "Correct the highlighted inputs and apply them before running the simulation.",
        "请更正高亮的输入并应用后，再运行模拟。",
    ))
elif run_button:
    all_validation_errors = []
    for person in (("person1",) if is_one_person_mode else ("person1", "person2")):
        current_age = base_inputs[f"{person}_current_age"]
        retirement_age = base_inputs[f"{person}_retirement_age"]
        if retirement_age < current_age and base_inputs[f"{person}_annual_income"] > 0:
            all_validation_errors.append(retirement_income_mismatch(person, current_age, retirement_age).replace("$", r"\$"))
    for scenario_name, scenario_inputs in scenario_inputs_map.items():
        scenario_errors = validate_inputs(scenario_inputs)
        for error in scenario_errors:
            all_validation_errors.append(f"[{scenario_name}] {error}")

    if all_validation_errors:
        for error in all_validation_errors:
            run_feedback.error(error)
    else:
        comparison_results = {}
        input_warnings_by_scenario = {}
        output_warnings_by_scenario = {}

        for scenario_name, scenario_inputs in scenario_inputs_map.items():
            try:
                with run_feedback, st.spinner(t("Running projections…", "正在运行预测……")):
                    scenario_result = run_scenario_cached(scenario_inputs, int(random_seed))
            except ArithmeticError:
                run_feedback.error(t(
                    f"[{scenario_name}] The inputs exceed the supported calculation range. Reduce the amounts or returns and run again.",
                    f"［{scenario_name}］输入超出可计算范围。请降低金额或回报率后重新运行。",
                ))
                break

            input_warnings_by_scenario[scenario_name] = generate_input_warnings(scenario_inputs)
            output_warnings_by_scenario[scenario_name] = generate_output_warnings(
                scenario_result["summary_df"],
                scenario_result["failure_prob_df"],
                scenario_result["det_df"],
            )

            comparison_results[scenario_name] = scenario_result

        else:
            st.session_state.comparison_results = comparison_results
            st.session_state.assumption_details_df = build_assumption_details_df(scenario_inputs_map)
            st.session_state.input_summary_df = build_input_summary_df(scenario_inputs_map)
            st.session_state.contribution_schedule_export_df = build_contribution_schedule_export_df(scenario_inputs_map)
            st.session_state.input_warnings_by_scenario = input_warnings_by_scenario
            st.session_state.output_warnings_by_scenario = output_warnings_by_scenario
            st.session_state.last_run_inputs_by_scenario = scenario_inputs_map
            st.session_state.last_run_random_seed = int(random_seed)
            if not report_title:
                st.session_state.client_base_result_bundle = build_current_result_bundle_from_session_state()
            st.session_state.active_result_set_name = "Current Results"
            st.session_state.refresh_result_set_selector = True
            st.session_state.workspace_mode = "View Results"
            st.rerun()


# ============================================================
# SECTION: RESULTS RENDERING
# ============================================================

active_result_bundle = get_active_result_bundle()

if active_result_bundle is not None and workspace_mode == "View Results":
    comparison_results = active_result_bundle["comparison_results"]
    assumption_details_df = active_result_bundle["assumption_details_df"]
    input_summary_df = active_result_bundle["input_summary_df"]
    contribution_schedule_export_df = active_result_bundle["contribution_schedule_export_df"]
    input_warnings_by_scenario = active_result_bundle["input_warnings_by_scenario"]
    output_warnings_by_scenario = active_result_bundle["output_warnings_by_scenario"]

    active_name_display = st.session_state.get("active_result_set_name", "Current Results")
    results_stale = active_name_display == "Current Results" and not results_match_run(
        scenario_inputs_map, active_result_bundle["last_run_inputs_by_scenario"],
        int(random_seed), st.session_state.last_run_random_seed,
    )
    if active_name_display == "Current Results":
        if results_stale:
            st.warning(t(
                "Inputs have changed. These results use the last successful simulation. Run the simulation again to update them.",
                "输入已变更。当前显示上次成功运行的结果，请重新运行模拟以更新。",
            ))
        else:
            st.caption(t("Showing: Current Results", "当前显示：最新结果"))
    elif active_name_display == "Client Base Scenario":
        st.caption(t("Showing: Client Base Scenario", "当前显示：客户基础情景"))
    else:
        st.caption(t(f"Showing saved snapshot: {active_name_display}", f"当前显示：已保存快照：{active_name_display}"))

    comparison_rows = []
    scenario_det_frames = {}
    scenario_summary_frames = {}
    for scenario_name, result in comparison_results.items():
        inputs = result["inputs"]
        scenario_det_frames[scenario_name] = convert_det_df_for_value_mode(result["det_df"], inputs, value_mode)
        scenario_summary_frames[scenario_name] = convert_summary_df_for_value_mode(result["summary_df"], inputs, value_mode)
        final_wealth = scenario_summary_frames[scenario_name]["final_wealth"]
        comparison_rows.append({
            "scenario": scenario_name,
            "success_rate": result["success_rate"],
            "median_final_wealth": final_wealth.median(),
            "p10_final_wealth": final_wealth.quantile(0.10),
            "p90_final_wealth": final_wealth.quantile(0.90),
        })

    comparison_df = format_comparison_df(pd.DataFrame(comparison_rows))

    selected_scenario = st.selectbox(
        t("Select Scenario", "选择情景"),
        options=list(comparison_results.keys()),
        key="selected_scenario_results",
    )
    selected_result = comparison_results[selected_scenario]
    scenario_title = selected_result["inputs"].get("report_title") or t("Client Base Scenario", "客户基础情景")
    display_det_df = scenario_det_frames[selected_scenario]
    displayed_years = display_det_df["financial_year_end"]
    display_percentile_df = convert_percentile_df_for_value_mode(selected_result["percentile_df"], selected_result["inputs"], value_mode)
    display_summary_df = scenario_summary_frames[selected_scenario]
    pdf_selected_result = {
        **selected_result,
        "det_df": display_det_df,
        "percentile_df": display_percentile_df,
        "summary_df": display_summary_df,
    }
    client_base = None
    raw_base_det = None
    comparable_base_det = None
    if selected_result["inputs"].get("report_title"):
        baseline_bundle = st.session_state.client_base_result_bundle
        if baseline_bundle is None:
            st.info(t("Run the Client Base Scenario to add its comparison lines.", "运行客户基础情景后，图表会显示对应的基线。"))
        else:
            baseline_results = baseline_bundle["comparison_results"]
            baseline = baseline_results.get("Base Case", next(iter(baseline_results.values())))
            raw_base_det = baseline["det_df"]
            baseline_inputs = baseline["inputs"]
            baseline_years = baseline["det_df"]["financial_year_end"]
            overlapping_years = bool(set(displayed_years).intersection(baseline_years))
            basis_year = int(displayed_years.iloc[0]) if overlapping_years else None
            client_base = {
                **baseline,
                "det_df": convert_det_df_for_value_mode(baseline["det_df"], baseline_inputs, value_mode, basis_year=basis_year),
                "percentile_df": convert_percentile_df_for_value_mode(baseline["percentile_df"], baseline_inputs, value_mode, basis_year=basis_year),
                "summary_df": convert_summary_df_for_value_mode(baseline["summary_df"], baseline_inputs, value_mode, basis_year=basis_year),
            }
            pdf_selected_result["client_base"] = client_base
            if baseline_years.tolist() == displayed_years.tolist():
                comparable_base_det = baseline["det_df"]
            if not overlapping_years:
                st.info(t("The baseline and this scenario have no financial years in common.",
                          "客户基础情景与本情景没有重叠的财年。"))
    st.markdown(f"**{escape(scenario_title)}**")
    pdf_comparison_results = {
        scenario_name: {
            **result,
            "det_df": scenario_det_frames[scenario_name],
        }
        for scenario_name, result in comparison_results.items()
    }

    if is_one_person_inputs(selected_result["inputs"]):
        st.info(t("This result is a single-person projection. Person 2 is fully excluded from inputs, calculations, charts, tables, and exports.", "当前结果为单人预测。Person 2 已从输入、计算、图表、表格和导出中完全排除。"))

    selected_success_rate = selected_result["success_rate"]
    selected_median_final_wealth = display_summary_df["final_wealth"].median()
    selected_p10_final_wealth = display_summary_df["final_wealth"].quantile(0.10)
    selected_p90_final_wealth = display_summary_df["final_wealth"].quantile(0.90)

    det_single_compare_df = display_det_df.copy()
    det_single_compare_df["scenario"] = selected_scenario

    if view_mode == "Adviser View":
        st.subheader(t(f"Adviser Summary - {selected_scenario}", f"顾问摘要 - {selected_scenario}"))
        st.info(t("Adviser Note: Outputs are indicative only and should be reviewed in the context of client objectives, risk profile, and current legislation before forming advice.", "顾问提示：本输出仅供指示参考，在形成建议前应结合客户目标、风险承受能力及现行法规进行审阅。"))

        top_col1, top_col2 = st.columns(2)
        top_col1.metric(t("Success Rate", "成功率"), f"{selected_success_rate:.1%}")
        top_col2.metric(t("Median Final Wealth", "最终财富中位数"), result_aud(selected_median_final_wealth))
        bottom_col1, bottom_col2, bottom_col3 = st.columns(3)
        bottom_col1.metric(t("P10 Final Wealth", "P10 最终财富"), result_aud(selected_p10_final_wealth))
        bottom_col2.metric(t("P90 Final Wealth", "P90 最终财富"), result_aud(selected_p90_final_wealth))
        bottom_col3.metric(t("Spread (P90 - P10)", "区间差值（P90 - P10）"), result_aud(selected_p90_final_wealth - selected_p10_final_wealth))

        adviser_sections = [
            "Overview",
            "Strategy Comparison",
            "Wealth Charts",
            "Monte Carlo",
            "Tax",
            "Cashflow",
            "Debug Tables",
            "Export",
        ]
        selected_module_inputs = selected_result["inputs"]
        if (
            selected_module_inputs.get("module_investment_debt_enabled", False)
            or float(selected_module_inputs.get("main_residence_loan_balance", 0.0)) > 0
            or float(selected_module_inputs.get("residential_property_loan_balance", 0.0)) > 0
        ):
            adviser_sections.insert(2, "Debt Strategies")
        adviser_section_labels = {
            "Overview": t("Overview", "总览"),
            "Strategy Comparison": t("Strategy Comparison", "策略对比"),
            "Debt Strategies": t("Debt Strategies", "债务策略"),
            "Wealth Charts": t("Wealth Charts", "财富图表"),
            "Monte Carlo": t("Monte Carlo", "蒙特卡洛"),
            "Tax": t("Tax", "税务"),
            "Cashflow": t("Cashflow", "现金流"),
            "Debug Tables": t("Debug Tables", "调试表"),
            "Export": t("Export", "导出"),
        }
        stored_adviser_section = st.session_state.get("adviser_result_section", "Overview")
        if stored_adviser_section not in adviser_sections:
            stored_adviser_section = "Overview"
        adviser_result_section_label = st.radio(
            t("Adviser Display Section", "顾问显示区"),
            options=[adviser_section_labels[option] for option in adviser_sections],
            index=adviser_sections.index(stored_adviser_section),
            horizontal=True,
            help=t("Only the selected section is rendered. This keeps result navigation fast.", "只渲染当前选择的区域，从而提升结果页切换速度。"),
        )
        adviser_result_section = adviser_sections[
            [adviser_section_labels[option] for option in adviser_sections].index(adviser_result_section_label)
        ]
        st.session_state.adviser_result_section = adviser_result_section

        if adviser_result_section == "Overview":
            render_saved_result_comparison_section(st.session_state.get("saved_result_sets", {}), value_mode, client_base)
            render_assumption_details(assumption_details_df)
            render_warning_sections(input_warnings_by_scenario, output_warnings_by_scenario, view_mode)

            st.subheader(t("Scenario Comparison Summary", "情景比较摘要"))
            st.dataframe(
                comparison_df[["scenario", "success_rate_label", "median_final_wealth_label", "p10_final_wealth_label", "p90_final_wealth_label"]],
                width="stretch",
            )

            success_fig = create_success_rate_comparison_chart(comparison_df)
            success_fig.update_layout(title=t("Success Rate by Scenario", "各情景成功率"), xaxis_title=t("Scenario", "情景"), yaxis_title=t("Success Rate", "成功率"))
            plot_result_chart(success_fig, client_base=client_base if comparable_base_det is not None else None,
                              comparison_metric="success_rate",
                              width="stretch", key="success_rate_comparison")

            median_fig = create_median_wealth_comparison_chart(comparison_df)
            median_fig.update_layout(title=t("Median Final Wealth by Scenario", "各情景最终财富中位数"), xaxis_title=t("Scenario", "情景"), yaxis_title=t("Median Final Wealth", "最终财富中位数"))
            plot_result_chart(median_fig, client_base=client_base if comparable_base_det is not None else None,
                              comparison_metric="median_comparison",
                              width="stretch", key="median_wealth_comparison")

        elif adviser_result_section == "Strategy Comparison":
            st.subheader(t("Strategy Comparison", "策略对比"))
            st.caption(t(
                "Compares asset drawdown order, after-tax cashflow, retirement wealth, final wealth, failure probability, cumulative tax, advantage timing and key risks. Differences are modelled outcomes, not personal advice.",
                "比较资产提取顺序、税后现金流、退休时财富、最终财富、失败概率、累计税、优势起点、break-even 和关键风险。差异属于模型结果，不构成个人建议。",
            ))
            strategy_df = build_strategy_comparison_df(comparison_results, is_chinese=is_cn())
            assumption_change_df = build_assumption_change_df(comparison_results, is_chinese=is_cn())
            if strategy_df.empty:
                st.info(t("Run at least one scenario to build the comparison.", "请至少运行一个情景以生成比较。"))
            else:
                display_strategy_df = strategy_df.copy()
                display_strategy_df["failure_probability"] = display_strategy_df["failure_probability"].map(lambda value: f"{value:.1%}")
                for column in ["after_tax_cashflow", "retirement_wealth", "final_wealth", "final_wealth_delta", "cumulative_tax", "cumulative_tax_delta"]:
                    display_strategy_df[column] = display_strategy_df[column].map(result_aud)
                display_strategy_df["first_advantage_year"] = display_strategy_df["first_advantage_year"].map(lambda value: "-" if pd.isna(value) else f"FY{int(value)}")
                display_strategy_df["break_even_year"] = display_strategy_df["break_even_year"].map(lambda value: "-" if pd.isna(value) else f"FY{int(value)}")
                display_strategy_df = display_strategy_df.rename(columns={
                    "scenario": t("Scenario", "情景"),
                    "strategy_description": t("Strategy", "策略"),
                    "after_tax_cashflow": t("Cumulative After-tax Cashflow", "累计税后现金流"),
                    "retirement_wealth": t("Wealth at Retirement", "退休时财富"),
                    "final_wealth": t("Final Wealth", "最终财富"),
                    "final_wealth_delta": t("Final Wealth vs Base", "最终财富较 Base 差异"),
                    "failure_probability": t("Failure Probability", "失败概率"),
                    "cumulative_tax": t("Cumulative Tax", "累计税款"),
                    "cumulative_tax_delta": t("Tax vs Base", "税款较 Base 差异"),
                    "first_advantage_year": t("First Advantage", "首次产生优势"),
                    "break_even_year": t("Break-even", "收支平衡年"),
                    "key_risks": t("Key Risks", "关键风险"),
                })
                st.dataframe(display_strategy_df, width="stretch", hide_index=True)

                sc1, sc2 = st.columns(2)
                benchmark_wealth_delta = benchmark_tax_delta = None
                if comparable_base_det is not None:
                    reference = strategy_df.iloc[0]
                    benchmark_wealth_delta = (
                        comparable_base_det["total_wealth"].iloc[-1]
                        - (reference["final_wealth"] - reference["final_wealth_delta"])
                    )
                    benchmark_tax_delta = (
                        comparable_base_det["total_tax_paid"].sum()
                        - (reference["cumulative_tax"] - reference["cumulative_tax_delta"])
                    )
                with sc1:
                    wealth_delta_fig = px.bar(
                        strategy_df,
                        x="scenario",
                        y="final_wealth_delta",
                        color="scenario",
                        title=t("Final Wealth Difference vs Base Case", "最终财富相对 Base Case 的差异"),
                    )
                    wealth_delta_fig.update_layout(showlegend=False, xaxis_title=t("Scenario", "情景"), yaxis_title=t("Difference", "差异"))
                    plot_result_chart(wealth_delta_fig, monetary_y=True, reference_value=benchmark_wealth_delta,
                                      width="stretch", key="strategy_final_wealth_delta")
                with sc2:
                    tax_delta_fig = px.bar(
                        strategy_df,
                        x="scenario",
                        y="cumulative_tax_delta",
                        color="scenario",
                        title=t("Cumulative Tax Difference vs Base Case", "累计税款相对 Base Case 的差异"),
                    )
                    tax_delta_fig.update_layout(showlegend=False, xaxis_title=t("Scenario", "情景"), yaxis_title=t("Difference", "差异"))
                    plot_result_chart(tax_delta_fig, monetary_y=True, reference_value=benchmark_tax_delta,
                                      width="stretch", key="strategy_tax_delta")

                st.subheader(t("Key Assumption Changes", "关键假设变化"))
                st.dataframe(assumption_change_df, width="stretch", hide_index=True)
                st.session_state.adviser_notes = st.text_area(
                    t("Adviser Notes", "顾问备注"),
                    value=st.session_state.get("adviser_notes", ""),
                    height=130,
                    help=t("Included in Advice Support and Technical Appendix reports.", "将纳入 Advice Support 和 Technical Appendix 报告。"),
                )

        elif adviser_result_section == "Debt Strategies":
            st.subheader(t("Debt Repayment & Surplus Allocation Comparison", "债务偿还与盈余分配比较"))
            st.caption(t(
                "Compares annual interest, tax, debt-free timing, ending debt, offset liquidity, final wealth and failure probability. A lower deductible-interest bill can also reduce tax deductions, so interest saved and tax paid should be considered together.",
                "比较年度利息、税款、清债时间、期末债务、Offset 流动性、最终财富及失败概率。降低可抵扣利息也会减少税务扣除，因此应结合利息节省与税款变化一并判断。",
            ))
            debt_df = build_debt_strategy_comparison_df(comparison_results, is_chinese=is_cn())
            if debt_df.empty:
                st.info(t("Run a scenario to build the debt comparison.", "请先运行情景以生成债务比较。"))
            else:
                display_debt_df = debt_df.copy()
                for column in [
                    "cumulative_interest",
                    "interest_saved_vs_base",
                    "cumulative_tax",
                    "ending_non_deductible_debt",
                    "ending_deductible_debt",
                    "ending_property_loan",
                    "ending_home_loan",
                    "ending_offset_balance",
                    "final_wealth",
                    "final_wealth_delta",
                ]:
                    display_debt_df[column] = display_debt_df[column].map(result_aud)
                display_debt_df["failure_probability"] = display_debt_df["failure_probability"].map(lambda value: f"{value:.1%}")
                for column in ["non_deductible_debt_free_year", "deductible_debt_free_year", "property_loan_free_year", "home_loan_free_year"]:
                    display_debt_df[column] = display_debt_df[column].map(lambda value: "-" if pd.isna(value) else f"FY{int(value)}")
                display_debt_df = display_debt_df.rename(columns={
                    "scenario": t("Scenario", "情景"),
                    "strategy_description": t("Strategy", "策略"),
                    "allocation_order": t("Surplus Allocation Order", "盈余分配顺序"),
                    "cumulative_interest": t("Cumulative Interest", "累计利息"),
                    "interest_saved_vs_base": t("Interest Saved vs Base", "较 Base 节省利息"),
                    "cumulative_tax": t("Cumulative Tax", "累计税款"),
                    "ending_non_deductible_debt": t("Ending Other Non-deductible Investment Debt", "期末其他不可抵扣投资债务"),
                    "ending_deductible_debt": t("Ending Other Deductible Investment Debt", "期末其他可抵扣投资债务"),
                    "ending_property_loan": t("Ending Investment Property Loan", "期末投资物业贷款"),
                    "ending_home_loan": t("Ending Home Loan", "期末自住房贷款"),
                    "ending_offset_balance": t("Ending Offset", "期末 Offset"),
                    "non_deductible_debt_free_year": t("Other Non-deductible Debt-free", "其他不可抵扣投资债务清偿年"),
                    "deductible_debt_free_year": t("Other Deductible Debt-free", "其他可抵扣投资债务清偿年"),
                    "property_loan_free_year": t("Property Loan Debt-free", "投资物业贷款清偿年"),
                    "home_loan_free_year": t("Home Loan Debt-free", "自住房贷款清偿年"),
                    "final_wealth": t("Final Wealth", "最终财富"),
                    "final_wealth_delta": t("Final Wealth vs Base", "最终财富较 Base 差异"),
                    "failure_probability": t("Failure Probability", "失败概率"),
                })
                st.dataframe(display_debt_df, width="stretch", hide_index=True)

                dc1, dc2 = st.columns(2)
                with dc1:
                    interest_fig = px.bar(
                        debt_df,
                        x="scenario",
                        y="cumulative_interest",
                        color="scenario",
                        title=t("Cumulative Debt Interest", "累计债务利息"),
                    )
                    interest_fig.update_layout(showlegend=False, xaxis_title=t("Scenario", "情景"), yaxis_title=t("Interest", "利息"))
                    plot_result_chart(interest_fig, monetary_y=True,
                                      reference_value=None if comparable_base_det is None else comparable_base_det["total_debt_interest"].sum(),
                                      width="stretch", key="debt_strategy_interest")
                with dc2:
                    debt_fig = px.bar(
                        debt_df,
                        x="scenario",
                        y=["ending_home_loan", "ending_property_loan", "ending_non_deductible_debt", "ending_deductible_debt"],
                        barmode="stack",
                        title=t("Ending Debt by Type", "按类别划分的期末债务"),
                        labels={"value": t("Debt", "债务"), "variable": t("Debt Type", "债务类别")},
                    )
                    debt_fig.update_layout(xaxis_title=t("Scenario", "情景"), yaxis_title=t("Debt", "债务"))
                    plot_result_chart(debt_fig, monetary_y=True,
                                      reference_value=None if comparable_base_det is None else sum(
                                          comparable_base_det.iloc[-1].get(field, 0) for field in DEBT_BALANCE_COLUMNS
                                      ), width="stretch", key="debt_strategy_ending_debt")

                debt_path_columns = ["financial_year_end", *DEBT_BALANCE_COLUMNS, *DEBT_OFFSET_COLUMNS]
                path_frames = []
                for scenario_name, result in comparison_results.items():
                    available = [column for column in debt_path_columns if column in result["det_df"].columns]
                    path = result["det_df"][available].copy()
                    path["scenario"] = scenario_name
                    path_frames.append(path)
                if path_frames:
                    debt_paths = pd.concat(path_frames, ignore_index=True)
                    debt_paths["net_debt"] = net_debt_series(debt_paths)
                    debt_path_fig = px.line(
                        debt_paths,
                        x="financial_year_end",
                        y="net_debt",
                        color="scenario",
                        title=t("Net Debt Projection", "净债务预测"),
                    )
                    debt_path_fig.update_layout(xaxis_title=t("Financial Year", "财政年度"), yaxis_title=t("Net Debt", "净债务"))
                    debt_baseline = None if client_base is None else {**client_base, "det_df": raw_base_det}
                    plot_result_chart(debt_path_fig, monetary_y=True, client_base=debt_baseline,
                                      comparison_metric="net_debt", years=displayed_years,
                                      width="stretch", key="debt_strategy_paths")

        elif adviser_result_section == "Wealth Charts":
            st.subheader(t("Wealth Charts", "财富图表"))
            det_scenarios_df = pd.concat([
                det.assign(scenario=name) for name, det in scenario_det_frames.items()
            ], ignore_index=True)
            det_all_fig = create_deterministic_wealth_chart_comparison(det_scenarios_df, selected_result["inputs"])
            det_all_fig.update_layout(title=t("Deterministic Total Wealth Projection", "确定性总财富预测"), xaxis_title=t("Financial Year", "财政年度"), yaxis_title=t("Total Wealth", "总财富"))
            plot_result_chart(det_all_fig, client_base=client_base, comparison_metric="wealth", years=displayed_years,
                              width="stretch", key=chart_key("deterministic_all", selected_scenario, view_mode, "adviser_lazy"))

            income_spending_fig = create_income_vs_spending_chart(display_det_df, selected_result["inputs"], t(f"Income vs Spending - {selected_scenario}", f"收入与支出 - {selected_scenario}"))
            income_spending_fig.update_layout(xaxis_title=t("Financial Year", "财政年度"), yaxis_title=t("Annual Amount", "年度金额"))
            plot_result_chart(income_spending_fig, client_base=client_base, comparison_metric="spending", years=displayed_years,
                              width="stretch", key=chart_key("income_spending", selected_scenario, view_mode, "adviser_lazy"))

        elif adviser_result_section == "Monte Carlo":
            st.subheader(t("Monte Carlo", "蒙特卡洛"))
            percentile_fig = create_percentile_paths_chart(display_percentile_df, selected_result["inputs"], t(f"Monte Carlo Percentile Paths - {selected_scenario}", f"蒙特卡洛百分位路径 - {selected_scenario}"))
            percentile_fig.update_layout(xaxis_title=t("Financial Year", "财政年度"), yaxis_title=t("Total Wealth", "总财富"))
            plot_result_chart(percentile_fig, client_base=client_base, comparison_metric="percentile", years=displayed_years,
                              width="stretch", key=chart_key("percentile", selected_scenario, view_mode, "adviser_lazy"))

            failure_fig = create_failure_probability_chart(selected_result["failure_prob_df"], selected_result["inputs"], t(f"Cumulative Probability of Running Out of Money - {selected_scenario}", f"资金耗尽累计概率 - {selected_scenario}"))
            failure_fig.update_layout(xaxis_title=t("Financial Year", "财政年度"), yaxis_title=t("Failure Probability", "资金耗尽概率"))
            plot_result_chart(failure_fig, client_base=client_base, comparison_metric="failure", years=displayed_years,
                              width="stretch", key=chart_key("failure", selected_scenario, view_mode, "adviser_lazy"))

            histogram_fig = create_histogram(display_summary_df, show_p10=True, show_p50=True, show_p90=True, title_text=t(f"Distribution of Final Wealth - {selected_scenario}", f"最终财富分布 - {selected_scenario}"))
            histogram_fig.update_layout(xaxis_title=t("Final Wealth", "最终财富"), yaxis_title=t("Frequency", "次数"))
            histogram_base = client_base if client_base is not None and displayed_years.iloc[-1] == baseline_years.iloc[-1] else None
            plot_result_chart(histogram_fig, client_base=histogram_base, comparison_metric="histogram",
                              width="stretch", key=chart_key("histogram", selected_scenario, view_mode, "adviser_lazy"))

        elif adviser_result_section == "Tax":
            st.subheader(t("Tax", "税务"))
            tax_breakdown_fig = create_tax_breakdown_chart(display_det_df, selected_result["inputs"], t(f"Tax Breakdown - {selected_scenario}", f"税务明细 - {selected_scenario}"))
            tax_breakdown_fig.update_layout(xaxis_title=t("Financial Year", "财政年度"), yaxis_title=t("Annual Tax", "年度税款"))
            plot_result_chart(tax_breakdown_fig, client_base=client_base, comparison_metric="tax", years=displayed_years,
                              width="stretch", key=chart_key("tax_breakdown", selected_scenario, view_mode, "adviser_lazy"))

            total_tax_fig = create_total_tax_paid_chart(display_det_df, selected_result["inputs"], t(f"Total Tax Paid - {selected_scenario}", f"总税款 - {selected_scenario}"))
            total_tax_fig.update_layout(xaxis_title=t("Financial Year", "财政年度"), yaxis_title=t("Annual Tax", "年度税款"))
            plot_result_chart(total_tax_fig, client_base=client_base, comparison_metric="tax", years=displayed_years,
                              width="stretch", key=chart_key("total_tax", selected_scenario, view_mode, "adviser_lazy"))

            if selected_result["inputs"].get("module_property_enabled", False) or selected_result["inputs"].get("module_trust_enabled", False):
                st.subheader(t("Residential Property & Trust Tax Detail", "住宅物业与信托税务明细"))
                if selected_result["inputs"].get("module_trust_enabled", False):
                    st.caption(t(
                        "Trust minimum tax rows are exposure-draft estimates, not enacted-law outcomes.",
                        "信托最低税栏位为 exposure draft 估算，并非已生效法案结果。",
                    ))
                st.dataframe(build_residential_trust_tax_detail_df(display_det_df), width="stretch")

            st.subheader(t("2026 Budget CGT Reconciliation", "2026 Budget CGT 对账"))
            st.caption(t(
                "Core CGT reform is enacted. Transition allocation and CPI values shown here are pooled planning estimates and require asset-level tax-return reconciliation.",
                "CGT 核心改革已经立法；此处的过渡分配和 CPI 数值属于汇总规划估算，报税时必须按单项资产对账。",
            ))
            st.dataframe(build_cgt_validation_df(display_det_df, selected_result["inputs"]), width="stretch")

            pension_tax_free_summary_df = build_pension_tax_free_summary_df(display_det_df, selected_result["inputs"])
            st.subheader(t("Pension Tax-Free Validation Summary", "退休金免税验证摘要"))
            st.dataframe(pension_tax_free_summary_df, width="stretch")

        elif adviser_result_section == "Cashflow":
            st.subheader(t("Cashflow", "现金流"))
            if create_cashflow_chart is None:
                st.info(t(
                    "The cash flow chart is temporarily unavailable while the app update completes. The cashflow tables remain available below.",
                    "应用更新完成前，现金流图暂时不可用；下方现金流表格仍可正常查看。",
                ))
            else:
                cashflow_fig = create_cashflow_chart(
                    display_det_df,
                    selected_result["inputs"],
                    t(f"Cash Flow - {selected_scenario}", f"现金流 - {selected_scenario}"),
                )
                plot_result_chart(
                    cashflow_fig,
                    client_base=client_base, comparison_metric="adviser_cashflow", years=displayed_years,
                    width="stretch",
                    key=chart_key("cashflow", selected_scenario, view_mode, "adviser_lazy"),
                )

            adviser_cashflow_df = build_adviser_cashflow_df(display_det_df)
            st.subheader(t("Adviser Cashflow Summary", "顾问现金流摘要"))
            st.dataframe(round_result_table(adviser_cashflow_df, adviser_cashflow_df.columns.drop("Year")), width="stretch")

            adviser_cashflow_asset_movement_tax_df = build_adviser_cashflow_asset_movement_tax_df(display_det_df, selected_result["inputs"])
            st.subheader(t("Cashflow, Net Asset Movement & Income Tax by Person", "现金流、净资产变动与个人所得税明细"))
            st.caption(t(
                "This table separates cashflow, net asset movement, and total income tax per person for adviser review.",
                "该表将现金流、净资产变动以及每个人的总所得税拆开，供顾问审阅。",
            ))
            st.dataframe(round_result_table(
                adviser_cashflow_asset_movement_tax_df,
                adviser_cashflow_asset_movement_tax_df.columns.drop("Year"),
            ), width="stretch")

        elif adviser_result_section == "Debug Tables":
            st.subheader(t("Debug Tables", "调试表"))
            missing_validation_cols = get_missing_validation_columns(display_det_df, selected_result["inputs"])
            if missing_validation_cols:
                st.warning(t("Validation table is using fallback zeros for missing columns.", "验证表对缺失栏位使用了回退零值。"))
                st.caption(", ".join(missing_validation_cols))

            debug_df = build_adviser_debug_df(display_det_df, selected_result["inputs"])
            st.subheader(t("Adviser Debug Table", "顾问调试表"))
            st.dataframe(debug_df, width="stretch")

            if st.checkbox(t("Show detailed CGT / pension validation table", "显示详细 CGT / 退休金验证表"), value=False):
                cgt_validation_df = build_cgt_validation_df(display_det_df, selected_result["inputs"])
                st.dataframe(cgt_validation_df, width="stretch")

            if st.checkbox(t("Show full deterministic projection table", "显示完整确定性预测表"), value=False):
                key_cols = [col for col in ["financial_year_end", "total_wealth", "ending_total_super_balance", "ending_non_super_balance", "spending", "total_tax_paid", "unmet_shortfall"] if col in display_det_df.columns]
                st.dataframe(display_det_df[key_cols], width="stretch")

            if st.checkbox(t("Show Monte Carlo summary tables", "显示蒙特卡洛摘要表"), value=False):
                st.dataframe(display_summary_df[[col for col in ["simulation_id", "success", "final_wealth"] if col in display_summary_df.columns]], width="stretch")
                st.dataframe(display_percentile_df, width="stretch")
                st.dataframe(selected_result["failure_prob_df"], width="stretch")

        elif adviser_result_section == "Export":
            st.subheader(t("Export", "导出"))
            render_pdf_export_controls(
                selected_result=pdf_selected_result,
                comparison_results=pdf_comparison_results,
                selected_scenario=scenario_title if selected_result["inputs"].get("report_title") else selected_scenario,
                value_mode=value_mode,
                input_warnings=(input_warnings_by_scenario or {}).get(selected_scenario, []),
                output_warnings=(output_warnings_by_scenario or {}).get(selected_scenario, []),
                widget_scope=f"{active_name_display}_{selected_scenario}_{value_mode}_adviser",
                results_stale=results_stale,
            )

            st.divider()
            st.subheader(t("Excel Workbook", "Excel 工作簿"))
            st.caption(t("Excel is prepared only on demand to avoid slowing down result navigation.", "Excel 只在需要时生成，避免拖慢结果页切换。"))
            prepare_export = st.button(t("Prepare Excel Export", "准备 Excel 导出"), width="stretch")
            if prepare_export:
                adviser_cashflow_df = build_adviser_cashflow_df(display_det_df)
                adviser_cashflow_asset_movement_tax_df = build_adviser_cashflow_asset_movement_tax_df(display_det_df, selected_result["inputs"])
                pension_tax_free_summary_df = build_pension_tax_free_summary_df(display_det_df, selected_result["inputs"])
                debug_df = build_adviser_debug_df(display_det_df, selected_result["inputs"])
                cgt_validation_df = build_cgt_validation_df(display_det_df, selected_result["inputs"])
                export_tables = {
                    "input_summary": input_summary_df,
                    "assumption_details": assumption_details_df,
                    "contribution_schedule": contribution_schedule_export_df,
                    "deterministic_projection": display_det_df,
                    "simulation_summary": display_summary_df,
                    "percentile_table": display_percentile_df,
                    "failure_probability": selected_result["failure_prob_df"],
                    "adviser_cashflow_summary": adviser_cashflow_df,
                    "cashflow_asset_tax_detail": adviser_cashflow_asset_movement_tax_df,
                    "adviser_debug_table": debug_df,
                    "pension_tax_free_summary": pension_tax_free_summary_df,
                    "cgt_validation_detail": cgt_validation_df,
                    "large_expenses": pd.DataFrame(
                        selected_result["inputs"].get("large_expenses", []),
                        columns=["financial_year", "amount", "note"],
                    ),
                }
                if client_base is not None:
                    export_tables["client_base_projection"] = client_base["det_df"]
                    export_tables["client_base_percentiles"] = client_base["percentile_df"]
                if selected_result["inputs"].get("module_property_enabled", False) or selected_result["inputs"].get("module_trust_enabled", False):
                    export_tables["property_trust_tax"] = build_residential_trust_tax_detail_df(display_det_df)
                excel_file = dataframe_to_excel_bytes(export_tables)
                st.download_button(
                    label=t("Download Excel", "下载 Excel"),
                    data=excel_file,
                    file_name=build_export_filename(selected_result["inputs"].get("report_title", ""), "financial_projection", selected_scenario, "xlsx"),
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    width="stretch",
                )

    else:
        render_warning_sections(input_warnings_by_scenario, output_warnings_by_scenario, view_mode)

        pdf_what_if = render_deterministic_what_if(
            selected_result,
            display_det_df,
            value_mode,
            f"{active_name_display}_{selected_scenario}_client",
            client_base=client_base,
        )

        percentile_fig = create_percentile_paths_chart(display_percentile_df, selected_result["inputs"], t(f"Monte Carlo Percentile Paths - {selected_scenario}", f"蒙特卡洛百分位路径 - {selected_scenario}"))
        percentile_fig.update_layout(xaxis_title=t("Financial Year", "财政年度"), yaxis_title=t("Total Wealth", "总财富"))
        plot_result_chart(percentile_fig, client_base=client_base, comparison_metric="percentile", years=displayed_years,
                          width="stretch", key=chart_key("percentile", selected_scenario, view_mode, "client"))

        with st.expander(t("Explain the Monte Carlo range", "解读蒙特卡洛范围")):
            result_value_caption(value_mode)
            st.write(t(
                "P10, P50 and P90 are the 10th, 50th (median) and 90th percentiles of simulated wealth for each year. The shaded band spans the middle 80% of simulated outcomes for that year under the selected assumptions.",
                "P10、P50 和 P90 分别是各财年模拟财富的第 10、50（中位数）和 90 百分位。阴影表示在所选假设下，当年模拟结果中间 80% 的范围。",
            ))
            target_year, retirement, end = percentile_explanation_points(
                display_percentile_df, selected_result["inputs"],
            )
            points = []
            if retirement is not None:
                points.append((t("Household retirement spending starts", "家庭退休支出开始"), retirement))
            else:
                st.caption(t(
                    f"The household retirement trigger (FY{target_year}) falls outside the years shown.",
                    f"家庭退休触发年份（FY{target_year}）在图表所示范围之外。",
                ))
            points.append((t("Projection end", "预测期末"), end))
            for label, point in points:
                amounts = " · ".join(f"{key.upper()} {result_aud(point[key], 2)}" for key in ("p10", "p50", "p90"))
                st.markdown(f"**{label} · FY{int(point['financial_year_end'])}** · " + amounts.replace("$", r"\$"))

        cashflow_inputs = {**selected_result["inputs"], "ui_language": st.session_state.ui_language}
        cashflow_breakdown = build_cashflow_breakdown(display_det_df, cashflow_inputs)
        income_cashflow_fig = create_income_spending_cashflow_chart(
            display_det_df,
            cashflow_inputs,
            t(
                f"Income, Spending & Net Cash Flow - {selected_scenario}",
                f"收入、支出与净现金流 - {selected_scenario}",
            ),
            breakdown=cashflow_breakdown,
        )
        plot_result_chart(
            income_cashflow_fig,
            client_base=client_base, comparison_metric="cashflow", years=displayed_years,
            width="stretch",
            key=chart_key("income_spending_cashflow", selected_scenario, view_mode, "client"),
        )

        with st.expander(t("Check cash-flow detail by year", "按财年核对现金流明细")):
            year = st.selectbox(
                t("Financial year ending", "财年结束年份"),
                display_det_df["financial_year_end"].tolist(),
                format_func=lambda value: f"FY{value}",
            )
            idx = display_det_df.index[display_det_df["financial_year_end"] == year][0]
            table_groups = []
            subtotal = t("Subtotal", "小计")

            def cashflow_row(label, amount, row_class):
                return (
                    f'<tr class="{row_class}"><th scope="row">{escape(label)}</th>'
                    f'<td class="cashflow-amount">{escape(result_aud(amount, 2))}</td></tr>'
                )

            def cashflow_group(label, rows):
                return (
                    '<tbody>'
                    f'<tr class="cashflow-section"><th scope="rowgroup" colspan="2">{escape(label)}</th></tr>'
                    + "".join(rows) + '</tbody>'
                )

            group_labels = {
                "employment": t("Employment income", "工作收入"),
                "investment": t("Investment cash flow & withdrawals", "投资现金流与提款"),
                "spending": t("Spending and scheduled debt payments", "支出及计划还款"),
                "tax": t("Household cash taxes", "家庭现金税款"),
                "allocation": t("Allocations and extra repayments", "资金配置及额外还本"),
            }
            totals = {}
            for group, lines in cashflow_breakdown.items():
                totals[group] = sum(amounts.loc[idx] for _, amounts in lines)
                if group == "allocation":
                    before_allocation = sum(totals[g] for g in group_labels if g != "allocation")
                    table_groups.append('<tbody>' + cashflow_row(
                        t("Net cash flow before allocation", "配置前净现金流"), before_allocation, "cashflow-net",
                    ) + '</tbody>')
                group_rows = [
                    cashflow_row(label, amounts.loc[idx], "cashflow-line")
                    for label, amounts in lines if abs(amounts.loc[idx]) >= 0.005
                ]
                group_rows.append(cashflow_row(subtotal, totals[group], "cashflow-subtotal"))
                table_groups.append(cashflow_group(group_labels[group], group_rows))

            shortfall = display_det_df.at[idx, "unmet_shortfall"]
            table_groups.append('<tbody>' + cashflow_row(
                t("Balance after allocations", "配置后余额"), sum(totals.values()), "cashflow-net cashflow-ending",
            ) + cashflow_row(
                t("Unfunded shortfall (model)", "未获资金覆盖的缺口（模型）"),
                shortfall, "cashflow-shortfall" if shortfall >= 0.005 else "",
            ) + '</tbody>')
            account_items = (
                ("non_super_income_earnings", t("Non-Super income credited to account", "计入非 Super 账户的投资收益"), 1),
                ("non_super_tax_paid", t("Tax deducted in Non-Super account", "非 Super 账户内扣税"), -1),
                ("total_super_withdrawal_cgt_tax", t("Super withdrawal CGT deducted in Super", "Super 账户内扣除的提款资本利得税"), -1),
            )
            account_rows = [
                cashflow_row(label, sign * display_det_df.at[idx, field], "cashflow-line")
                for field, label, sign in account_items if abs(display_det_df.at[idx, field]) >= 0.005
            ]
            if account_rows:
                table_groups.append(cashflow_group(
                    t("Account activity (excluded)", "账户内变动（不计入现金流）"), account_rows,
                ))
            st.markdown(t("**How to read this year**", "**如何看这一年**"))
            result_value_caption(value_mode)
            inflow = result_aud(totals["employment"] + totals["investment"], 2)
            spending = result_aud(-totals["spending"], 2)
            taxes = result_aud(totals["tax"], 2)
            net = result_aud(before_allocation, 2)
            st.markdown(t(
                f"FY{year} cash inflows (including withdrawals) total {inflow}. Spending and scheduled debt payments total {spending}. The net tax effect is {taxes}, leaving {net} before allocation.",
                f"FY{year} 的现金流入（含提款）合计 {inflow}，支出及计划还款合计 {spending}，税款对现金流的净影响为 {taxes}，配置前净现金流为 {net}。",
            ).replace("$", r"\$"))
            if shortfall >= 0.005:
                amount = result_aud(shortfall, 2)
                if st.session_state.round_result_amounts and result_amount(shortfall) == 0:
                    amount = t("less than $5,000", "不到 5,000 澳元")
                st.markdown(t(f"The model shows {amount} of cash needs still unfunded after available withdrawals.",
                              f"计入可用提款后，模型仍显示有 {amount} 的资金需求未获覆盖。").replace("$", r"\$"))
            year_position = display_det_df.index.get_loc(idx)
            if year_position > 0:
                previous = display_det_df.index[year_position - 1]
                drivers = cashflow_change_drivers(cashflow_breakdown, idx, previous)
                if drivers:
                    prior_year = display_det_df.at[previous, "financial_year_end"]
                    st.caption(t(f"Largest changes versus FY{prior_year} (effect on net cash flow)",
                                 f"相比 FY{prior_year} 变化最大的项目（对净现金流的影响）"))
                    st.text("\n".join(f"{label} · {'+' if result_amount(change, 2) > 0 else ''}{result_aud(change, 2)}"
                                      for label, change in drivers[:2]))
            st.markdown(
                '<table class="cashflow-detail"><thead><tr>'
                f'<th scope="col">{t("Item", "项目")}</th>'
                f'<th scope="col" class="cashflow-amount">{t("Amount (AUD)", "金额（澳元）")}</th>'
                '</tr></thead>' + "".join(table_groups) + '</table>',
                unsafe_allow_html=True,
            )
            for expense in selected_result["inputs"].get("large_expenses", []):
                if expense["financial_year"] == year and expense["note"]:
                    st.text(t("One-off expense: ", "一次性支出备注：") + expense["note"])
            st.caption(t(
                "The table uses the selected value display. Withdrawals include transfers from existing assets. Earnings and taxes booked inside investment accounts do not enter this household cash-flow view. Rental interest is already in net rental cash flow.",
                "表格沿用当前的现值或终值设置。提款包含从已有资产转出的资金。投资账户内记账的收益和税款不计入家庭现金流。出租物业利息已计入租赁净现金流。",
            ))

        with st.expander(t("Export PDF Report", "导出 PDF 报告"), expanded=False):
            render_pdf_export_controls(
                selected_result={**pdf_selected_result, "what_if": pdf_what_if},
                comparison_results=pdf_comparison_results,
                selected_scenario=scenario_title if selected_result["inputs"].get("report_title") else selected_scenario,
                value_mode=value_mode,
                input_warnings=(input_warnings_by_scenario or {}).get(selected_scenario, []),
                output_warnings=(output_warnings_by_scenario or {}).get(selected_scenario, []),
                widget_scope=f"{active_name_display}_{selected_scenario}_{value_mode}_client",
                results_stale=results_stale,
            )

elif active_result_bundle is not None and workspace_mode != "View Results":
    st.info(t(
        "Results are available but hidden while you are editing inputs. Switch Workspace to 'View Results' in the sidebar to render charts and tables.",
        "结果已经存在，但在编辑输入时已隐藏以提升速度。请在侧边栏把工作区切换为“查看结果”来显示图表和表格。",
    ))
else:
    st.info(t("Adjust the inputs above, then click Run Simulation in the sidebar. Saved snapshots can also be reopened from the sidebar.", "请先在上方区域调整输入，再点击侧边栏中的“运行模拟”。已保存快照也可以在侧边栏重新打开。"))

render_prepared_pdf_reports()
