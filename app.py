
import copy
import hashlib
import json
import io
import logging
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
    cashflow_asset_funding_need,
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
import result_chat
from results_story import (
    RETURN_RATE_GROUPS,
    adjustable_retirement_ages,
    build_deterministic_what_if_frame,
    build_deterministic_what_if_inputs,
    cashflow_year_change,
    first_unfunded_year,
    household_retirement_offset,
    latest_shared_wealth,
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
        }

        /* Let Streamlit reclaim the layout width after the sidebar closes. */
        [data-testid="stSidebar"][aria-expanded="true"] {
            border-right: 1px solid var(--jbw-grid);
            min-width: min(480px, 92vw);
            max-width: min(480px, 92vw);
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

        .st-key-chat_launcher,
        :is(.st-key-chat_compact, .st-key-chat_expanded) {
            position: fixed;
            right: 1.25rem;
            bottom: 1.25rem;
            z-index: 1000000;
        }

        .st-key-chat_launcher {
            width: max-content !important;
        }

        .st-key-chat_launcher .stButton > button {
            box-sizing: border-box;
            width: 3.25rem;
            height: 3.25rem;
            min-height: 3.25rem;
            padding: 0;
            border-radius: 50% !important;
            box-shadow: 0 8px 20px rgba(0, 32, 91, 0.22);
        }

        .st-key-chat_launcher button [data-testid="stMarkdownContainer"] {
            position: absolute;
            width: 1px;
            height: 1px;
            overflow: hidden;
            clip-path: inset(50%);
            white-space: nowrap;
        }

        :is(.st-key-chat_compact, .st-key-chat_expanded) {
            box-sizing: border-box;
            width: min(27rem, calc(100vw - 2.5rem)) !important;
            height: min(34rem, calc(100dvh - 2.5rem)) !important;
            overflow: hidden;
            padding: 0.85rem 0.95rem;
            background: #fff;
            border: 1px solid var(--jbw-grid);
            border-radius: 1.25rem;
            box-shadow: 0 18px 55px rgba(0, 32, 91, 0.2), 0 3px 10px rgba(0, 32, 91, 0.1);
        }

        .st-key-chat_expanded {
            width: min(48rem, calc(100vw - 2.5rem)) !important;
            height: min(52rem, calc(100dvh - 2.5rem)) !important;
        }

        .st-key-chat_header {
            padding: 0 0.05rem 0.45rem;
            border-bottom: 1px solid #e0e9ef;
        }

        .st-key-chat_header strong {
            font-size: 1.02rem;
            color: var(--jbw-navy);
        }

        .st-key-chat_header .st-key-chat_controls button {
            width: 2.3rem;
            height: 2.3rem;
            min-height: 0;
            padding: 0;
            border-radius: 50%;
            background: transparent;
            border-color: transparent;
            color: var(--jbw-navy) !important;
        }

        .st-key-chat_header .st-key-chat_controls button:not(:disabled):hover {
            background: var(--jbw-mist);
        }

        :is(.st-key-chat_launcher, .st-key-chat_controls) button:focus-visible {
            outline: 2px solid var(--jbw-blue);
            outline-offset: 2px;
        }

        .st-key-chat_header .st-key-chat_controls button:disabled {
            opacity: 0.38;
        }

        .st-key-chat_controls button [data-testid="stIconMaterial"] {
            font-size: 1.15rem;
            color: currentColor;
        }

        /* Keep icon button names available to assistive technology. */
        .st-key-chat_controls button [data-testid="stMarkdownContainer"] {
            position: absolute;
            width: 1px;
            height: 1px;
            overflow: hidden;
            clip-path: inset(50%);
            white-space: nowrap;
        }

        [data-testid="stLayoutWrapper"]:has(> .st-key-chat_thread) {
            flex: 1 1 0;
            min-height: 0;
        }

        .st-key-chat_thread {
            min-height: 0;
            padding-inline: 0.1rem 0.25rem;
            scrollbar-width: thin;
            scrollbar-color: #acbdcc transparent;
            overscroll-behavior: contain;
            overflow-x: hidden;
        }

        .st-key-chat_scenario_preview [data-testid="stCaptionContainer"] p {
            font-size: 0.74rem;
            color: #4c6276;
        }

        .st-key-chat_scenario_preview .st-key-result_chat_cancel_preview button {
            background: transparent;
            border-color: #b3c4d2;
            color: var(--jbw-navy) !important;
        }

        .st-key-chat_context details {
            border-color: #e2ebf1;
            border-radius: 0.65rem;
        }

        .st-key-chat_context summary {
            padding: 0.4rem 0.65rem;
            min-height: 1.9rem;
            background: #f7fafc;
        }

        .st-key-chat_context summary p {
            font-size: 0.77rem;
            color: #4c6276;
        }

        .st-key-chat_context [data-testid="stExpanderDetails"] {
            max-height: min(11rem, 30dvh);
            overflow-y: auto;
        }

        .st-key-chat_context [data-testid="stText"] {
            font-size: 0.84rem;
            font-weight: 600;
            color: var(--jbw-navy);
            overflow-wrap: anywhere;
        }

        .st-key-chat_context [data-testid="stCaptionContainer"] p {
            color: #4c6276;
            font-size: 0.73rem;
        }

        .st-key-chat_prompts .stButton > button {
            min-height: 2.1rem;
            justify-content: flex-start;
            padding: 0.4rem 0.65rem;
            background: #fff;
            border: 1px solid #dce7ef;
            border-radius: 0.65rem;
        }

        .st-key-chat_prompts .stButton > button:hover {
            background: var(--jbw-mist);
            border-color: #aabfd2;
        }

        .st-key-chat_prompts .stButton > button p {
            text-align: start;
            color: var(--jbw-navy) !important;
        }

        .st-key-chat_thread [data-testid="stChatMessage"] {
            min-width: 0;
            padding: 0.65rem 0.75rem;
            gap: 0.6rem;
            border: 1px solid #e5edf2;
            border-radius: 0.9rem;
            background: #f8fafc;
        }

        .st-key-chat_thread [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
            margin-inline-start: 1.5rem;
            border-color: #dce9f4;
            background: #eaf3fc;
        }

        .st-key-chat_thread :is([data-testid="stChatMessageAvatarUser"], [data-testid="stChatMessageAvatarAssistant"]) {
            width: 1.75rem;
            height: 1.75rem;
            border-radius: 0.55rem;
            background: #e1edf8;
            color: var(--jbw-navy);
        }

        .st-key-chat_thread [data-testid="stChatMessageAvatarAssistant"] {
            background: #dcefeb;
            color: #21594e;
        }

        .st-key-chat_thread [data-testid="stChatMessage"] :is([data-testid="stText"], [data-testid="stMarkdownContainer"]) {
            color: var(--jbw-ink);
            font-size: 0.88rem;
            line-height: 1.5;
            overflow-wrap: anywhere;
        }

        .st-key-chat_thread [data-testid="stMarkdownContainer"] :is(p, li) {
            font-size: inherit;
            line-height: inherit;
        }

        .st-key-chat_thread [data-testid="stMarkdownContainer"] h4 {
            padding: 0;
            margin: 0.75rem 0 0.25rem;
            border: 0;
            font-size: 0.96rem;
        }

        .st-key-chat_thread [data-testid="stChatMessage"] [data-testid="stCaptionContainer"] p {
            color: #4c6276;
            font-size: 0.74rem;
        }

        .st-key-chat_composer {
            padding-top: 0.45rem;
            border-top: 1px solid #e0e9ef;
        }

        .st-key-chat_composer textarea {
            font-size: 0.88rem;
        }

        @media (max-width: 520px) {
            .st-key-chat_launcher,
            :is(.st-key-chat_compact, .st-key-chat_expanded) {
                right: max(0.65rem, env(safe-area-inset-right));
                bottom: max(0.65rem, env(safe-area-inset-bottom));
            }
            :is(.st-key-chat_compact, .st-key-chat_expanded) {
                width: calc(100vw - 1.3rem) !important;
                height: min(30rem, 72dvh) !important;
            }
            .st-key-chat_expanded {
                height: calc(100dvh - 1.3rem) !important;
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
    st.session_state.pop("result_chat", None)
    st.session_state.result_chat_ai_session_authorized = False
    st.session_state.result_chat_dialogue_consent = False
    st.session_state.pop("result_chat_allow_dialogue", None)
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
def run_scenario_cached(scenario_inputs, random_seed, cache_version="performance_v3"):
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
    first_gap_rows = (all_paths_df.loc[all_paths_df["unmet_shortfall"].gt(0),
                                      ["simulation_id", "financial_year_end", "unmet_shortfall"]]
                      .sort_values("financial_year_end").drop_duplicates("simulation_id"))
    first_market_gaps = list(first_gap_rows[["financial_year_end", "unmet_shortfall"]].itertuples(index=False, name=None))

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
        "first_market_gaps": first_market_gaps,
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


@st.cache_data(show_spinner=False, max_entries=80)
def retirement_market_counts(scenario_inputs, seed):
    summary, all_paths = run_monte_carlo(scenario_inputs, random_seed=int(seed))
    require_finite_projection(summary, all_paths)
    return int(summary["success"].sum()), len(summary)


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


def result_change(value):
    if value != 0 and result_amount(value, 2) == 0:
        return t("Rounds to $0", "取整后为 $0")
    return ("+" if value > 0 else "") + result_aud(value, 2)


def shortfall_amount(value):
    if result_amount(value, 2) != 0:
        return result_aud(value, 2)
    if st.session_state.get("round_result_amounts", False):
        return t("less than $5,000", "不到 5,000 澳元")
    return t("less than $0.01", "不到 0.01 澳元")


def chat_model_reading(topic, facts, reason):
    def amount_text(value):
        return result_chat.chat_amount(value, is_cn())

    if reason == "no_baseline":
        return t("Select a named scenario and run the Client Base Scenario to compare the two.",
                 "请先运行客户基础情景，再选择一个命名情景进行比较。")
    if reason == "no_shared_years":
        return t("The scenarios share no projected financial years.", "两个情景没有共同的预测财年。")
    if reason == "not_shared_year":
        if facts:
            return t(f"Both scenarios cover FY{facts['start_year']} to FY{facts['end_year']}. Choose a year in that range.",
                     f"两个情景都覆盖 FY{facts['start_year']} 至 FY{facts['end_year']}。请选择这个范围内的财年。")
        return t("That financial year is not covered by both scenarios.", "两个情景并未同时覆盖该财年。")
    if reason == "no_result":
        return t("That result is unavailable for this projection.", "此预测中没有该结果。")
    if reason == "outside_projection":
        return t(f"Choose a year between FY{facts['start_year']} and FY{facts['end_year']}.",
                 f"请选择 FY{facts['start_year']} 至 FY{facts['end_year']} 之间的财年。")

    year = facts["year"]
    if topic in ("overview", "strategy"):
        start = facts["start_year"]
        lines = [t(f"Opening position · FY{start}", f"期初财务状况 · FY{start}")]
        for key, label in (
            ("opening_cash_reserve", t("Cash reserve", "现金储备")),
            ("opening_super_and_pension", t("Super and pension", "Super 及养老金账户")),
            ("opening_non_super_investments", t("Non-super investments", "非 Super 投资")),
            ("opening_property", t("Property value", "物业价值")),
            ("opening_debt", t("Gross debt", "债务总额")),
        ):
            if facts.get(key) is not None:
                lines.append(f"{label} · {amount_text(facts[key])}")
        lines.extend([
            "",
            t("Projected cash flow before allocation", "预测配置前净现金流"),
            f"FY{start} · {amount_text(facts['first_year_net_cashflow'])}",
        ])
        if topic == "strategy":
            for key, label in (
                ("first_year_gross_employment_income", t("Gross employment income", "工资总收入")),
                ("first_year_recurring_spending", t("Recurring spending", "经常性支出")),
                ("first_year_employer_super", t("Employer Super contributions", "雇主 Super 供款")),
                ("first_year_personal_contributions", t("Personal Super contributions from cash", "个人现金 Super 供款")),
            ):
                if facts.get(key) is not None:
                    lines.append(f"{label} · {amount_text(facts[key])}")
        retirement_year = facts["retirement_year"]
        if retirement_year is not None and retirement_year not in (start, year):
            cashflow = amount_text(facts["retirement_net_cashflow"])
            lines.append(t(f"FY{retirement_year} · Retirement spending begins · {cashflow}",
                           f"FY{retirement_year} · 开始采用退休支出 · {cashflow}"))
        if year != start:
            lines.append(f"FY{year} · {amount_text(facts['last_year_net_cashflow'])}")
        if (drawdown_year := facts.get("first_pension_drawdown_year")) is not None:
            lines.append(t(f"First modelled minimum Super pension drawdown · FY{drawdown_year}",
                           f"模型首次最低 Super 养老金提款 · FY{drawdown_year}"))
        if (pre_pension_year := facts.get("last_pre_pension_year")) is not None:
            amount = amount_text(facts["last_pre_pension_cash_and_non_super"])
            lines.append(t(f"Cash reserve and non-super investments before that drawdown · FY{pre_pension_year} · {amount}",
                           f"首次提款前的现金储备及非 Super 投资 · FY{pre_pension_year} · {amount}"))
        first_gap = facts["first_shortfall_year"]
        if facts["funding_gap_status"] == "unavailable":
            lines.append(t("Deterministic funding-gap results are unavailable.", "该情景没有可用的确定性缺口结果。"))
        elif first_gap is None:
            lines.append(t("No deterministic funding gap within the projection.",
                           "确定性预测期内未显示资金缺口。"))
        else:
            amount = amount_text(facts["first_shortfall_amount"])
            lines.append(t(f"First deterministic funding gap · FY{first_gap} · {amount}",
                           f"首次确定性资金缺口 · FY{first_gap} · {amount}"))
        final_wealth = amount_text(facts["final_wealth"])
        lines.extend(["", t(f"Deterministic year-end wealth · FY{year} · {final_wealth}",
                            f"确定性期末财富 · FY{year} · {final_wealth}")])
        if "final_p50" in facts:
            lines.append(t("Monte Carlo", "蒙特卡洛") + " · " + " · ".join(
                f"{key.upper()} {amount_text(facts[f'final_{key}'])}" for key in ("p10", "p50", "p90")
            ))
        if facts["monte_carlo_success_rate"] is not None:
            rate = result_chat.chat_rate(facts["monte_carlo_success_rate"])
            lines.append(t(f"Simulations without a funding gap · {rate}", f"未出现资金缺口的模拟比例 · {rate}"))
        return "\n".join(lines)
    if topic == "shortfall":
        if year is None:
            return t(f"No unfunded shortfall is shown from FY{facts['start_year']} to FY{facts['end_year']} in the deterministic projection.",
                     f"确定性预测在 FY{facts['start_year']} 至 FY{facts['end_year']} 期间未显示资金缺口。")
        if not facts.get("first", True):
            if facts["amount"] is None:
                return t(f"No unfunded shortfall is shown in FY{year}.", f"FY{year} 未显示资金缺口。")
            amount = amount_text(facts["amount"])
            return t(f"FY{year} · Unfunded shortfall: {amount}", f"FY{year} · 未覆盖的资金缺口：{amount}")
        amount = amount_text(facts["amount"])
        return t(f"FY{year} is the first projected funding shortfall. After available withdrawals, {amount} remains unfunded.",
                 f"首个预测资金缺口出现在 FY{year}。计入可用提款后，仍有 {amount} 未获资金覆盖。")
    if topic == "plan_comparison":
        base = amount_text(facts["base"])
        adjusted = amount_text(facts["selected"])
        relative = result_chat.wealth_change_words(facts["change"], is_cn())
        lines = t(f"FY{year} · Base plan: {base}\nAdjusted plan: {adjusted}\nProjected total wealth {relative}.",
                  f"FY{year} · 基准方案：{base}\n调整方案：{adjusted}\n预计总财富{relative}。")
        if "adjusted_year_change" in facts:
            movement = amount_text(facts["adjusted_year_change"])
            lines += "\n" + t(f"Adjusted plan movement since FY{year - 1}: {movement}",
                              f"调整方案较 FY{year - 1} 的变动：{movement}")
        return lines
    if topic == "comparison":
        selected = amount_text(facts["selected"])
        base = amount_text(facts["base"])
        relative = result_chat.wealth_change_words(facts["change"], is_cn())
        label = t(f"FY{year}, last shared year", f"FY{year}，最后一个共同财年") if facts.get("last_shared", True) else f"FY{year}"
        lines = [t(f"{label} · Selected scenario: {selected}\nClient base scenario: {base}\nProjected total wealth {relative}.",
                   f"{label} · 当前情景：{selected}\n客户基础情景：{base}\n预计总财富{relative}。")]
        if "selected_net_cashflow" in facts:
            selected_flow = amount_text(facts["selected_net_cashflow"])
            baseline_flow = amount_text(facts["baseline_net_cashflow"])
            lines.append(t(f"Money left after bills, including withdrawals · Selected: {selected_flow} · Base: {baseline_flow}",
                           f"计入提款、付完账后剩下 · 当前：{selected_flow} · 基准：{baseline_flow}"))
        for key, name in (("selected", t("Selected scenario", "当前情景")),
                          ("baseline", t("Client base scenario", "客户基础情景"))):
            points = [f"{metric.upper()} {amount_text(facts[f'{key}_{metric}'])}" for metric in ("p10", "p50", "p90")
                      if f"{key}_{metric}" in facts]
            if points:
                lines.append(f"{name} · " + " · ".join(points))
        if "same_projection_years" in facts:
            for key, name in (("selected", t("Selected scenario", "当前情景")),
                              ("baseline", t("Client base scenario", "客户基础情景"))):
                status = facts[f"{key}_gap_status"]
                gap_year = facts[f"{key}_gap_year"]
                description = {
                    "gap": t(f"First year with a funding gap: FY{gap_year}", f"首次资金缺口：FY{gap_year}"),
                    "none": t("No funding gap in this projection", "预测期内未显示资金缺口"),
                    "unavailable": t("Funding-gap data unavailable", "没有可用的资金缺口数据"),
                }
                line = f"{name} · {description[status]}"
                gap_value = facts.get(f"{key}_gap_amount")
                if f"{key}_gap_amount" in facts:
                    amount = amount_text(gap_value)
                    line += t(f" · FY{year} funding gap: {amount}", f" · FY{year} 资金缺口：{amount}")
                if (rate := facts.get(f"{key}_success_rate")) is not None:
                    display_rate = result_chat.chat_rate(rate)
                    line += t(f" · Simulations without a gap: {display_rate}", f" · 未出现缺口的模拟比例：{display_rate}")
                lines.append(line)
            if not facts["same_projection_years"]:
                lines.append(t("The plans cover different years. Review each plan's funding gaps over its own horizon.",
                               "两个方案的预测期不同，请按各自的预测期看资金缺口。"))
        return "\n".join(lines)
    if topic == "wealth":
        amount = amount_text(facts["wealth"])
        lines = [t(f"FY{year} · Deterministic total wealth: {amount}", f"FY{year} · 确定性预测总财富：{amount}")]
        for key, title in (
            ("ending_home_equity", t("Equity in the home", "自住房净值")),
            ("ending_cash", t("Cash reserve", "现金储备")),
            ("ending_outside_super_investments", t("Investments outside Super", "Super 以外的投资")),
            ("ending_offsets", t("Money in offset accounts", "贷款抵消账户余额")),
            ("ending_super", t("Super balance", "Super 余额")),
            ("ending_other_property_equity", t("Investment property equity", "投资物业净值")),
            ("ending_trust", t("Trust investments", "信托投资")),
            ("year_funding_gap", t("Bills still unfunded that year", "当年仍未覆盖的账单")),
        ):
            if key in facts and (facts[key] != 0 or key in ("ending_cash", "ending_outside_super_investments")):
                lines.append(f"{title} · {amount_text(facts[key])}")
        return "\n".join(lines)
    if topic == "year_summary":
        cashflow = amount_text(facts["net_cashflow"])
        if facts["p50"] is None:
            wealth = t("Mid-range simulated wealth unavailable", "暂无模拟财富的中位结果")
        else:
            value = amount_text(facts["p50"])
            wealth = t(f"Middle simulated wealth (P50): {value}", f"模拟财富的中间结果（P50）：{value}")
        lines = t(f"FY{year}\n{wealth}\nMoney left after bills, including withdrawals: {cashflow}",
                  f"FY{year}\n{wealth}\n计入提款、付完账后剩下：{cashflow}")
        if facts["asset_withdrawals"] > 0:
            withdrawals = amount_text(facts["asset_withdrawals"])
            lines += "\n" + t(f"Money taken from existing assets to help pay the bills: {withdrawals}",
                              f"用来付账的资产提款：{withdrawals}")
        return lines + "\n\n" + t(
            "Wealth shows what assets are worth at the end of the year. Cash flow shows what is left after paying that year's bills.",
            "财富是财年结束时资产值多少钱。现金流是那一年付完账后还剩多少钱。",
        )
    if topic == "percentiles":
        lines = f"FY{year} · " + " · ".join(f"{key.upper()} {amount_text(facts[key])}" for key in ("p10", "p50", "p90"))
        if "median_year_change" in facts:
            movement = amount_text(facts["median_year_change"])
            lines += "\n" + t(f"Middle result change since FY{year - 1}: {movement}",
                              f"模拟中间结果较 FY{year - 1} 的变动：{movement}")
        return lines

    lines = []
    if (prior_year := facts.get("prior_year")) is not None:
        net_change = amount_text(facts["change"])
        lines.append(t(f"FY{prior_year} to FY{year} · Change in net cash flow before allocation: {net_change}",
                       f"FY{prior_year} 至 FY{year} · 配置前净现金流变动：{net_change}"))
        lines.extend(f"{driver['label']} · {amount_text(driver['change'])}" for driver in facts["drivers"])
        if facts.get("cashflow_display_unchanged"):
            same_amount = amount_text(facts["net_cashflow"])
            lines.append(t(f"Both years display as {same_amount} at this rounding level.",
                           f"按千澳元取整显示，两年均为 {same_amount}。"))
        if facts.get("explicit_year_comparison"):
            spending = amount_text(facts["comparison_spending_and_debt_payments"])
            cash_tax = (facts["comparison_cash_tax_credit"] or 0) - (facts["comparison_cash_tax_paid"] or 0)
            lines.append(t(f"FY{prior_year} · Spending and scheduled debt payments: {spending} · Net effect of tax: {amount_text(cash_tax)}",
                           f"FY{prior_year} · 支出及计划还款：{spending} · 税款对现金流的净影响：{amount_text(cash_tax)}"))
    else:
        lines.append(t(f"FY{year} is the first projected year.", f"FY{year} 是首个预测财年。"))
    balance = amount_text(facts["net_cashflow"])
    lines.append(t(f"FY{year} · Net cash flow including withdrawals: {balance}",
                   f"FY{year} · 计入提款后的净现金流：{balance}"))
    for key, label in (
        ("employment_income", t("Employment income", "工资收入")),
        ("rental_and_trust_income", t("Rental and trust cash received", "租赁和信托现金收入")),
        ("cash_and_offset_withdrawals", t("Taken from cash or mortgage offset", "从现金储备或房贷抵消账户提取")),
        ("non_super_withdrawals", t("Taken from investments outside Super", "从 Super 以外的投资提取")),
        ("super_withdrawals", t("Taken from Super accounts", "从 Super 账户提取")),
        ("property_sale_proceeds", t("Net proceeds from property sale", "物业出售净款")),
        ("spending_outflow", t("Spending and scheduled debt payments", "支出及计划还款")),
        ("tax_effect", t("Net effect of tax", "税款对现金流的净影响")),
    ):
        if abs(facts[key]) >= 0.005:
            lines.append(f"{label} · {amount_text(facts[key])}")
    if facts["asset_withdrawals"] or facts["property_sale_proceeds"]:
        before = amount_text(facts["cashflow_before_asset_funding"])
        lines.append(t(f"Balance without withdrawals and property sales · {before}",
                       f"扣除提款及售房净款后的现金收支差额 · {before}"))
    return "\n".join(lines)


def append_chat_turn(chat, question, reply, source, ai, notice):
    chat.setdefault("turn_value_modes", {})[len(chat["turns"])] = chat["scope"][2]
    chat["turns"].append((question, reply, source, ai, notice))


def earlier_chat_display(chat, index, value_mode):
    earlier_mode = chat.get("turn_value_modes", {}).get(index, value_mode)
    if earlier_mode != value_mode:
        return (t("Earlier chart display · Present value", "提问时图表显示为现值")
                if earlier_mode == "Present Value"
                else t("Earlier chart display · Future value", "提问时图表显示为终值"))
    return None


def chat_transcript_bytes(context, chat):
    value_mode = context["scope"][2]
    value_label = t("Present value", "现值") if value_mode == "Present Value" else t("Future value", "终值")
    precision = t("Model amounts generally rounded to A$1,000 · statutory amounts exact", "模型金额通常取整到千澳元 · 法定金额按原值")
    sections = ["\n".join((
        t("Retirement model chat", "退休模型聊天记录"),
        t(f"Results: {context['selected_title']}", f"当前结果：{context['selected_title']}"),
        t(f"Current chart display · {value_label} · {precision}", f"当前图表显示 · {value_label} · {precision}"),
    ))]
    for index, (question, reply, source, ai, notice) in enumerate(chat["turns"]):
        answer = [t("Assistant", "助手")]
        if earlier_display := earlier_chat_display(chat, index, value_mode):
            answer.append(earlier_display)
        if ai:
            answer.extend([t("AI explanation", "AI 解读"), ai])
        answer.extend(line for line in (notice, reply, source, chat.get("worked_examples", {}).get(index)) if line)
        sections.extend([f"{t('You', '你')}\n{question}", "\n".join(answer)])
    return ("\n\n".join(sections) + "\n").encode("utf-8-sig")


def render_chat_focus_button(scope, key, label, topic, *, year=None, stale=False):
    st.button(t("Ask about " + label[0], "询问" + label[1]), key=key, type="tertiary",
              icon=":material/chat:", disabled=stale, on_click=st.session_state.update, args=({
                  "result_chat_window": "compact", "pending_result_chat_focus": (scope, label, topic, year),
              },))


def results_chat_revision(inputs, seed):
    return hashlib.sha256(json.dumps([inputs, seed], sort_keys=True, default=str).encode()).hexdigest()


def render_result_chat(context):
    chat = st.session_state.get("result_chat")
    if context is not None:
        scope = context["scope"]
        old_scope = chat["scope"] if chat else None
        if old_scope is None or (old_scope[:2], old_scope[5]) != (scope[:2], scope[5]):
            chat = {"scope": scope, "turns": [], "topic": None}
            st.session_state.result_chat = chat
        elif old_scope[2] != scope[2]:
            value_modes = chat.setdefault("turn_value_modes", {})
            for index in range(len(chat["turns"])):
                value_modes.setdefault(index, old_scope[2])
            # Keep the transcript and pending reply, but don't reuse calculations at the old value basis.
            retained_keys = {
                "scope", "turns", "turn_value_modes", "worked_examples", "topic", "fact_year",
                "pending_answer", "queued_question", "retry_request", "usage",
            }
            for key in chat.keys() - retained_keys:
                del chat[key]
        chat["scope"] = scope
    if (pending := st.session_state.pop("pending_result_chat_focus", None)) and context is not None:
        focus_scope, label, topic, year = pending
        if focus_scope == context["scope"] and not context["results_stale"]:
            chat["focus"] = (label, topic, year)

    mode = st.session_state.get("result_chat_window", "minimised")
    if mode == "minimised":
        with st.container(key="chat_launcher", width="content"):
            st.button(t("Open chat", "打开聊天"), icon=":material/chat:", type="primary",
                      on_click=st.session_state.update, args=({"result_chat_window": "compact"},),
                      key="result_chat_open")
        return

    with st.container(key=f"chat_{mode}", gap="xsmall"):
        with st.container(key="chat_header", horizontal=True, horizontal_alignment="distribute",
                          vertical_alignment="center", gap="xxsmall"):
            st.markdown(t("**Results chat**", "**结果聊天**"), width="content")
            change_size = "expanded" if mode == "compact" else "compact"
            with st.container(key="chat_controls", horizontal=True, width="content", gap=None):
                download_slot = st.empty()
                resize_label = t("Expand", "放大") if mode == "compact" else t("Reduce", "缩小")
                st.button(resize_label, help=resize_label, type="tertiary",
                          icon=":material/open_in_full:" if mode == "compact" else ":material/close_fullscreen:",
                          on_click=st.session_state.update, args=({"result_chat_window": change_size},),
                          key="result_chat_resize")
                minimise_label = t("Minimise", "最小化")
                st.button(minimise_label, help=minimise_label, icon=":material/remove:", type="tertiary",
                          on_click=st.session_state.update,
                          args=({"result_chat_window": "minimised"},), key="result_chat_minimise")
        if context is None:
            st.info(t("Run a simulation and view the results to start chatting.",
                      "请先运行模拟并查看结果，再开始对话。"))
        else:
            render_result_chat_body(chat, **context)
        turns = chat["turns"] if context is not None else []
        export_label = t("Download chat transcript", "导出聊天记录")
        download_slot.download_button(
            export_label, data=chat_transcript_bytes(context, chat) if turns else b"",
            file_name="retirement-chat.txt", mime="text/plain; charset=utf-8", icon=":material/download:",
            help=export_label if turns else t("Send a message to enable export", "发送消息后即可导出"),
            type="tertiary", disabled=not turns, on_click="ignore", key="result_chat_export",
        )


def remember_result_chat_consent():
    st.session_state.result_chat_ai_consent = st.session_state.result_chat_allow_ai
    if not st.session_state.result_chat_ai_consent:
        st.session_state.result_chat_ai_session_authorized = False
        st.session_state.result_chat_dialogue_consent = False
        st.session_state.pop("result_chat_allow_dialogue", None)
        st.session_state.result_chat.pop("dialogue_history", None)


def remember_result_dialogue_consent():
    st.session_state.result_chat_dialogue_consent = st.session_state.result_chat_allow_dialogue
    if not st.session_state.result_chat_dialogue_consent:
        st.session_state.result_chat.pop("dialogue_history", None)


def start_pending_chat_request(chat, api_key, model, request):
    options = dict(request["options"])
    if request["dialogue"] is None:
        provider = result_chat.request_explanation
    else:
        provider = result_chat.request_result_dialogue
        options["history"] = list(chat.get("dialogue_history", []))
    st.session_state.result_chat_request_count = st.session_state.get("result_chat_request_count", 0) + 1
    chat["pending_answer"] = {
        **request, "model": model, "future": result_chat.start_chat_request(provider, api_key, model, **options),
    }
    index = request["index"]
    question, reply, source, _, _ = chat["turns"][index]
    chat["turns"][index] = (question, reply, source, None, t("Preparing an explanation…", "正在生成解读…"))


def finish_chat_request(chat, sources, *, wait=False):
    pending = chat.get("pending_answer")
    if pending is not None and wait:
        try:
            pending["future"].result(timeout=0.03)
        except Exception:
            pass
    if pending is None or not pending["future"].done():
        return
    index = pending["index"]
    chinese = pending.get("chinese", is_cn())
    question, reply, source, _, _ = chat["turns"][index]
    ai = notice = None
    history_entry = result_state = None
    topic = pending["topic"]
    try:
        answer, usage, error = pending["future"].result()
    except Exception:
        answer, usage, error = None, (), "response"
    if error:
        logging.getLogger("result_chat").warning("OpenAI chat request failed (%s)", error)
        notice = t(*result_chat.OPENAI_FAILURES[error])
        if source:
            notice += " " + t("Showing the model figures.", "以下为模型结果。")
        if error in ("timeout", "connection", "service", "response"):
            chat["retry_request"] = {key: value for key, value in pending.items() if key not in ("future", "model")}
    elif pending["dialogue"] is not None:
        ai, used_topic, used_facts, issue = answer
        if issue == "out_of_scope":
            reply, source = pending["out_of_scope"], None
        elif used_topic:
            topic = used_topic
            reply = chat_model_reading(used_topic, used_facts, issue)
            source = sources[used_topic] if issue is None else None
            if issue is None:
                result_state = (used_topic, used_facts["year"])
        elif ai:
            reply, source = "", None
        if ai:
            ai = result_chat.format_chat_explanation(
                ai, used_facts or {}, chinese, exact=result_chat.requests_exact_chat_amounts(question),
            )
            if (st.session_state.get("result_chat_dialogue_consent", True)
                    and chat.get("turn_value_modes", {}).get(index, chat["scope"][2]) == chat["scope"][2]):
                history_entry = {"question": pending["dialogue"], "answer": ai}
    else:
        ai = result_chat.format_chat_explanation(
            answer, pending["options"]["facts"], chinese, exact=result_chat.requests_exact_chat_amounts(question),
        )
    if ai:
        links = []
        for key in result_chat.public_reference_keys(question, topic):
            en, zh, url, _ = result_chat.PUBLIC_RETIREMENT_REFERENCES[key]
            links.append(f"[{t(en, zh)}]({url})")
        if links:
            source = "\n\n".join(part for part in (source, " · ".join(links)) if part)
    if history_entry:
        history = chat.setdefault("dialogue_history", [])
        history.append(history_entry)
        del history[:-3]
    if usage:
        recent = chat.setdefault("usage", [])
        recent.append((pending["model"], *map(sum, zip(*usage)), len(usage)))
        del recent[:-10]
    if result_state:
        chat["topic"], chat["fact_year"] = result_state
    chat["turns"][index] = (question, reply, source, ai, notice)
    chat.pop("pending_answer")


@st.fragment(run_every=0.5)
def poll_chat_request(future):
    if future.done():
        st.rerun()


def queue_chat_question(chat):
    question = st.session_state.get("result_chat_input")
    if question and not chat.get("pending_answer"):
        chat["queued_question"] = question


def chat_worked_examples(question, inputs, nominal, displayed, value_mode, *, broad=False, requested_year=None, contribution_person=None):
    """Calculate a few discrete comparison cases on a copy of the displayed inputs."""
    first, last = nominal.iloc[0], displayed.iloc[-1]
    year, final_year = int(first["financial_year_end"]), int(last["financial_year_end"])
    if requested_year is not None and not year <= requested_year <= final_year:
        return "", {}
    cases = []
    evidence = []
    base_breakdown = build_cashflow_breakdown(displayed, inputs)
    retirement_offset = household_retirement_offset(inputs)
    retirement_year = year + retirement_offset
    current_budget = float(inputs["annual_living_expenses"])
    retirement_budget = float(inputs["retirement_spending"])
    kinds = result_chat.worked_example_topics(question)
    if broad:
        kinds |= {"cashflow", "retirement_spending", "retirement"}
    if result_chat.keeps_spending_unchanged(question):
        kinds -= {"cashflow", "retirement_spending"}
    example_facts = {}

    def money(value):
        return result_chat.chat_amount(value, is_cn())

    def input_money(value):
        return result_chat.chat_amount(value, is_cn(), exact=True)

    def change(value):
        if abs(value) < 0.005:
            return t("stays the same", "没有变化")
        magnitude = money(abs(value))
        return t(f"{'falls' if value < 0 else 'rises'} by {magnitude}",
                 f"{'减少' if value < 0 else '增加'}{magnitude}")

    base_gap = first_unfunded_year(nominal)

    def end_change(converted, gap):
        delta = float(converted.iloc[-1]["total_wealth"] - last["total_wealth"])
        wealth_delta = result_chat.render_chat_reference("example_budget_wealth_change", delta, is_cn())
        def gap_label(gap_year):
            return f"FY{gap_year}" if gap_year is not None else t("none", "无")
        gap_summary = f"{gap_label(base_gap)} → {gap_label(gap)}"
        return t(f"Projected FY{final_year} total wealth {wealth_delta}. First funding gap {gap_summary}.",
                 f"FY{final_year} 预计期末总财富{wealth_delta}。预测期内首个资金缺口 {gap_summary}。")

    def compare(kind, label, updates, at, context, *, extra=None):
        adjusted = {**inputs, **updates}
        if validate_inputs(adjusted):
            return
        path = run_deterministic_what_if_cached(adjusted)
        converted = convert_det_df_for_value_mode(path, adjusted, value_mode)
        position = at - year
        before, after = displayed.iloc[position], converted.iloc[position]
        revised_breakdown = build_cashflow_breakdown(converted, adjusted)
        base_cash = result_chat.annual_cashflow(before, base_breakdown)["cashflow_before_asset_funding"]
        new_cash = result_chat.annual_cashflow(after, revised_breakdown)["cashflow_before_asset_funding"]
        assets = ("ending_cash_reserve_balance", "ending_non_super_balance")
        liquid_before, liquid_after = (sum(float(row[key]) for key in assets) for row in (before, after))
        gap = first_unfunded_year(path)
        values = {
            "cash_before": base_cash, "cash_after": new_cash, "cash_change": new_cash - base_cash,
            "assets_change": liquid_after - liquid_before,
            "wealth_change": float(converted.iloc[-1]["total_wealth"] - last["total_wealth"]),
        }
        if gap is not None:
            values["gap_amount"] = float(converted.iloc[gap - year]["unmet_shortfall"])
            example_facts[f"example_{kind}_gap_year"] = gap
        extra_line = ""
        if extra:
            column, english, chinese = extra
            value = (float(path.iloc[position][column]) - float(nominal.iloc[position][column]))
            if value_mode != "Future Value":
                value /= _discount_factor_for_year(inputs, at)
            values["component_change"] = value
            extra_line = t(f" {english} {change(value)}.", f"{chinese}{change(value)}。")
        example_facts.update({f"example_{kind}_{key}": value for key, value in values.items()})
        example_facts.update({f"example_{kind}_{key}": context[key] for key in result_chat.WORKED_INPUT_FIELDS if key in context})
        example_facts[f"example_{kind}_year"] = at
        example_facts["example_final_year"] = final_year
        evidence.append({
            "kind": kind, "financial_year": at, "input_change": context,
            "base_first_funding_gap": base_gap, "first_funding_gap": gap, "comparison_basis": "fixed returns",
        })
        assets_change = change(values["assets_change"])
        cases.append(t(
            f"**{label[0]}** In FY{at}, cash flow before asset withdrawals and property sales "
            f"goes from {money(base_cash)} to {money(new_cash)} ({change(new_cash - base_cash)}). "
            f"Year-end cash and non-Super investments {assets_change}.",
            f"**{label[1]}** FY{at} 在动用存量资产或出售物业前，现金流从{money(base_cash)}变为"
            f"{money(new_cash)}（{change(new_cash - base_cash)}）。当年底现金及 Super 外投资合计"
            f"{assets_change}。",
        ) + extra_line + " " + end_change(converted, gap))
        if gap is not None:
            unpaid = result_chat.render_chat_reference(f"example_{kind}_gap_amount", values["gap_amount"], is_cn())
            cases[-1] += " " + t(f"FY{gap} unpaid bills total {unpaid}.", f"FY{gap} 未覆盖的开支合计 {unpaid}。")

    if result_chat.SUPER_TAX_QUESTION.search(question):
        person = result_chat.question_person(question, inputs) or contribution_person
        if example := result_chat.deductible_contribution_example(
            inputs, first, person, result_chat.requested_super_contribution(question),
        ):
            number, amount = example
            event = {"financial_year": year, "person": f"Person {number}",
                     "contribution_type": "personal_deductible", "amount": amount}
            adjusted = {**inputs, "contribution_events": [*(inputs.get("contribution_events") or []), event]}
            path = run_deterministic_what_if_cached(adjusted)
            revised = path.iloc[0]
            key = f"person{number}_"
            personal = float(first[key + "personal_tax_total"] - revised[key + "personal_tax_total"])
            fund = float(revised[key + "super_contributions_tax"] - first[key + "super_contributions_tax"])
            div293 = float(revised["total_division_293_tax"] - first["total_division_293_tax"])
            net = personal - fund - div293
            available = float(sum(revised[field] - first[field] for field in (
                "ending_cash_reserve_balance", "ending_non_super_balance",
            )))
            example_facts.update(
                example_super_year=year, example_super_person=number, example_super_amount=amount,
                example_super_personal_tax_change=-personal, example_super_fund_tax_change=fund,
                example_super_div293_change=div293, example_super_combined_tax_change=-net,
                example_super_available_assets_change=available,
            )
            principle = t(
                f"**Add {input_money(amount)} of deductible personal Super contributions for Person {number} in FY{year}.** "
                f"In the model, their personal tax {change(-personal)}, fund contributions tax {change(fund)}, "
                f"and household Division 293 tax {change(div293)}. Combined tax across these items {change(-net)}. ",
                f"**FY{year} 给人物 {number} 测试额外 {input_money(amount)} 的个人可扣税 Super 供款。** "
                f"模型算出的个人税{change(-personal)}，基金供款税{change(fund)}，"
                f"家庭的 Division 293 税{change(div293)}。这三项税合计{change(-net)}。",
            )
            cases.append(principle + " " + t(
                f"Year-end cash and investments outside Super {change(available)}.",
                f"当年年底现金储备和 Super 外投资合计{change(available)}。",
            ) + " " + end_change(convert_det_df_for_value_mode(path, adjusted, value_mode), first_unfunded_year(path)) + " " + t(
                "The contribution uses cash today and puts money in Super. The example assumes a valid deduction and uses the model's standard cap.",
                "这笔钱需要先从手头资金拿出来，进入 Super 后可动用时间受限。示例假设扣除成立，并按模型里的标准供款上限试算。",
            ))
        else:
            cases.append(t(
                "The displayed first year has no suitable deductible Super example within the model's standard cap for the selected person or household.",
                "当前方案的首年数据中，找不到可按模型标准上限试算的个人可扣税 Super 供款金额。",
            ))
    if ("cashflow" in kinds and current_budget > 0 and retirement_offset > 0
            and (broad or requested_year is None or requested_year < retirement_year)):
        budget = max(0, current_budget - 10_000)
        at = requested_year if requested_year is not None and requested_year < retirement_year else year
        compare("budget", (
            f"Set annual living expenses before retirement to {input_money(budget)} instead of {input_money(current_budget)}.",
            f"把退休前每年生活费从 {input_money(current_budget)} 降至 {input_money(budget)}。",
        ), {"annual_living_expenses": budget}, at, {"annual_budget_before": current_budget, "annual_budget_after": budget})
    if retirement_year <= final_year and (
        ("retirement_spending" in kinds and retirement_budget > 0)
        or ("cashflow" in kinds and (retirement_offset == 0 or requested_year is not None and requested_year >= retirement_year))
    ):
        budget = max(0, retirement_budget - 10_000)
        if budget != retirement_budget:
            at = max(retirement_year, requested_year or year)
            compare("retirement_budget", (
                f"Set annual retirement spending to {input_money(budget)} instead of {input_money(retirement_budget)}.",
                f"把退休年支出从 {input_money(retirement_budget)} 降至 {input_money(budget)}。",
            ), {"retirement_spending": budget}, at, {"annual_budget_before": retirement_budget, "annual_budget_after": budget})
    if kinds & {"expense", "shortfall"}:
        at = requested_year if requested_year is not None else min(year + 1, final_year)
        amount = 50_000
        event = {"financial_year": at, "amount": amount, "note": ""}
        compare("purchase", (
            f"Add a one-off {input_money(amount)} after-tax expense in FY{at}.",
            f"在 FY{at} 增加 {input_money(amount)} 的税后一次性支出。",
        ), {"large_expenses": [*(inputs.get("large_expenses") or []), event]}, at,
            {"expense_amount": amount, "one_time": True})
    people = (1,) if inputs["household_mode"] == "One Person" else (1, 2)
    person = result_chat.question_person(question, inputs)
    candidates = (person,) if person in people else people
    if "income" in kinds:
        for number in candidates:
            at = requested_year if requested_year is not None else year
            if nominal.iloc[at - year][f"person{number}_gross_income"] <= 0:
                continue
            key = f"person{number}_annual_income"
            old_salary, increase = float(inputs[key]), 10_000
            compare("pay", (
                f"Increase Person {number}'s starting annual gross salary by {input_money(increase)}.",
                f"把人物 {number} 的期初税前年薪提高 {input_money(increase)}。",
            ), {key: old_salary + increase}, at, {"person": number, "starting_annual_salary_increase": increase})
            example_facts["example_pay_person"] = number
            break
    if "retirement" in kinds:
        for number in candidates:
            previous = inputs[f"person{number}_retirement_age"]
            current = inputs[f"person{number}_current_age"]
            later = bool(re.search(r"延迟退休|延后退休|晚点退休|多工作|retir\w* later|work longer", question, re.IGNORECASE))
            age = previous + 2 if later else max(current, previous - 2)
            at = year + min(previous, age) - current
            if age == previous or not year <= at <= final_year or age - current >= inputs["projection_years"]:
                continue
            compare("retire", (
                f"Person {number} retires at {age} years old instead of {previous} years old, with all other ages fixed.",
                f"人物 {number} 从 {previous} 岁改为 {age} 岁退休，其他年龄输入保持不变。",
            ), {f"person{number}_retirement_age": age}, at,
                {"person": number, "base_retirement_age": previous, "adjusted_retirement_age": age})
            example_facts["example_retire_person"] = number
            break
    if "property" in kinds and inputs.get("residential_property_enabled") and nominal.iloc[0]["residential_property_enabled"]:
        rent = float(inputs["residential_property_gross_rent"])
        if rent > 0:
            lower = min(5_000, rent)
            compare("rent", (
                f"Reduce the starting gross annual rent by {input_money(lower)}.",
                f"把期初年度租金总收入调低 {input_money(lower)}。",
            ), {"residential_property_gross_rent": rent - lower}, requested_year or year,
                {"starting_annual_rent_reduction": lower},
                extra=("residential_property_net_cashflow", "Rental cash flow after operating costs and interest", "租金扣除运营开支和利息后的现金流"))
    if "trust" in kinds and bool(first.get("discretionary_trust_enabled")):
        trust_income = float(first["discretionary_trust_net_income"])
        lower = min(5_000, trust_income)
        if lower > 0:
            if "discretionary_trust_balance" in inputs:
                key = "discretionary_trust_income_return_mean"
                updates = {key: max(0, float(inputs[key]) - lower / float(first["opening_discretionary_trust_balance"]))}
            else:
                key = "discretionary_trust_net_income"
                updates = {key: trust_income - lower, "discretionary_trust_excluded_income":
                           float(inputs.get("discretionary_trust_excluded_income", 0)) * (trust_income - lower) / trust_income}
            compare("trust", (
                f"Model {input_money(lower)} less trust income in the first year.",
                f"测试首年信托收入减少 {input_money(lower)}。",
            ), updates, requested_year or year, {"annual_trust_income_reduction": lower},
                extra=("discretionary_trust_net_income", "Trust income", "信托收入"))
    if "debt" in kinds:
        debt_options = (
            ("opening_main_residence_loan_balance", "main_residence_interest_rate", "main_residence_loan_interest", "home loan", "自住房贷款"),
            ("opening_residential_property_loan_balance", "residential_property_interest_rate", "residential_property_loan_interest", "rental property loan", "投资物业贷款"),
            ("opening_non_deductible_debt_balance", "non_deductible_interest_rate", "non_deductible_debt_interest", "non-deductible debt", "不可扣税债务"),
            ("opening_investment_deductible_debt_balance", "investment_deductible_interest_rate", "investment_deductible_debt_interest", "deductible investment debt", "可扣税投资债务"),
        )
        for balance, rate, interest, english, chinese in debt_options:
            if first.get(balance, 0) <= 0 or interest not in nominal:
                continue
            compare("loan", (
                f"Raise the {english} interest rate by one percentage point, keeping the repayment setting.",
                f"把{chinese}利率提高一个百分点，保持还款设置。",
            ), {rate: float(inputs[rate]) + 0.01}, requested_year or year,
                {"interest_rate_increase": 0.01, "modelled_loan": english}, extra=(interest, "Loan interest", "贷款利息"))
            break
    if "returns" in kinds:
        affected = {
            field: float(inputs[field]) - 0.01
            for balance, field in (
                ("opening_non_super_balance", "non_super_capital_return_mean"),
                ("opening_person1_accum_super_balance", "super_capital_return_mean"),
                ("opening_person2_accum_super_balance", "super_capital_return_mean"),
            )
            if first.get(balance, 0) > 0 and float(inputs[field]) - 0.01 > -1
        }
        if not affected and inputs.get("module_super_enabled", True) and sum(
            float(inputs.get(f"person{number}_{account}_super_balance", 0)) for number in people for account in ("accum", "pension")
        ) > 0 and float(inputs["super_capital_return_mean"]) - 0.01 > -1:
            affected["super_capital_return_mean"] = float(inputs["super_capital_return_mean"]) - 0.01
        if affected:
            accounts = ("Super and non-Super investments", "Super 和非 Super 投资") if len(affected) == 2 else (
                ("Super", "Super") if "super_capital_return_mean" in affected else ("non-Super investments", "非 Super 投资")
            )
            compare("returns", (
                f"Reduce assumed annual capital growth for {accounts[0]} by one percentage point.",
                f"把{accounts[1]}的假设年资本增值率调低一个百分点。",
            ), affected, requested_year or year, {"accounts": accounts[0], "capital_growth_reduction": 0.01})
    unavailable = {
        "property": ("No positive rental income is modelled for this plan.", "当前方案没有可供这项试算的正租金收入。"),
        "debt": ("There is no eligible opening loan balance for the interest-rate example.", "当前方案没有适合做利率试算的期初贷款余额。"),
        "trust": ("There is no eligible trust income for this example.", "当前方案没有适合做这项试算的信托收入。"),
    }
    modelled = {case["kind"] for case in evidence}
    for kind, case in (("property", "rent"), ("debt", "loan"), ("trust", "trust")):
        if kind in kinds and case not in modelled:
            cases.append(t(*unavailable[kind]))
            example_facts.setdefault("unavailable_worked_comparisons", []).append(unavailable[kind][0])
    if evidence:
        example_facts["worked_comparisons"] = evidence
    if not cases:
        return "", example_facts
    notes = t(
        "Each example is compared independently with the displayed plan. Future amounts use fixed returns and the current value display.",
        "每个例子分别与当前方案对比。未来金额采用固定回报及当前的现值或终值设置。",
    )
    if "example_super_amount" in example_facts:
        notes += " " + t(
            "[ATO personal Super contributions](https://www.ato.gov.au/individuals-and-families/income-deductions-offsets-and-records/deductions-you-can-claim/investments-insurance-and-super/personal-super-contributions)",
            "[ATO 个人 Super 供款](https://www.ato.gov.au/individuals-and-families/income-deductions-offsets-and-records/deductions-you-can-claim/investments-insurance-and-super/personal-super-contributions)",
        )
    return (t("#### Worked examples using this plan", "#### 用这份方案算出的金额示例") + "\n\n"
            + "\n".join("- " + case for case in cases) + "\n\n" + notes), example_facts

def chat_asset_sources(row):
    """Amounts the projection actually draws from each category for one year."""
    return {
        "cash": float(row.get("cash_reserve_withdrawal", 0)),
        "investments": float(row.get("non_super_withdrawal", 0)),
        "super": float(row.get("total_minimum_pension_drawdown", 0) + row.get("total_extra_super_withdrawal", 0)),
        "property": float(row.get("residential_property_sale_proceeds", 0)),
    }


def chat_funding_sources_text(amounts, *, additional=False):
    labels = {
        "cash": t("cash or mortgage offsets", "存款或房贷抵消账户"),
        "investments": t("investments outside Super", "Super 外投资"),
        "super": "Super",
        "property": t("net proceeds from investment property sales", "出售投资物业的净收入"),
    }
    items = []
    for key, label in labels.items():
        amount = amounts[key]
        if abs(amount) < 0.005:
            continue
        value = result_chat.chat_amount(abs(amount), is_cn())
        if additional:
            items.append(t(f"{value} {'more' if amount > 0 else 'less'} from {label}",
                           f"从{label}{'多' if amount > 0 else '少'}拿{value}"))
        else:
            items.append(t(f"{value} from {label}", f"从{label}拿{value}"))
    return t(", ", "、").join(items)


def chat_peak_asset_draw(projection, inputs, question, value_mode, *, funding_need):
    after_wages = bool(re.search(r"退休后|退休期间|工资.{0,8}(?:停|归零)|after.{0,20}(?:retire|retirement|wages stop)|in retirement|once.{0,15}retire",
                                question, re.IGNORECASE))
    needed = -result_chat.cashflow_before_assets(projection, build_cashflow_breakdown(projection, inputs)) if funding_need else None
    row, issue = result_chat.peak_asset_draw_row(projection, after_wages_stop=after_wages, needed=needed)
    if issue == "wages_continue":
        return t("The plan still shows household wages at the end of the forecast, so it does not show the period after both wages stop.",
                 "预测到最后一年都还有工资，所以这份结果还看不到两人都停薪后的提款。"), None
    if issue == "unavailable":
        return t("This result does not have the annual withdrawal detail needed to find the largest draw.",
                 "这份结果缺少年度提款明细，无法核对动用资产最多的一年。"), None
    if issue == "no_draw" and funding_need:
        return t("Income covers planned outgoings in every year covered by your question before asset withdrawals or property sales.",
                 "在你问的这段时间里，按预测，每年收入都能覆盖计划内支出，无需提款或靠卖房来补差额。"), None
    if issue == "no_draw":
        return t("The years covered by your question show no asset withdrawals or investment property sales.",
                 "你问的这段时间，预测里没有资产提款或投资物业出售。"), None
    year = int(row["financial_year_end"])
    sources = chat_asset_sources(row)
    total = result_chat.chat_amount(sum(sources.values()), is_cn())
    gap = float(row.get("unmet_shortfall", 0))
    basis = t("in today's dollars", "按今天购买力") if value_mode == "Present Value" else t("in that year's dollars", "按当年金额")
    when = t("after household wages stop", "家庭工资停止后") if after_wages else t("across the projection", "整个预测期内")
    if funding_need:
        need_text = result_chat.chat_amount(float(needed.at[row.name]), is_cn())
        lead = t(f"FY{year} has the largest gap between income and bills {when}. Before taking money from assets, the plan needs {need_text} {basis}.",
                 f"{when}，收入最不够付账的是 FY{year}。在动用资产之前，{basis}差{need_text}。")
        if total == need_text and gap < 0.005:
            note = t("The projection covers that gap using assets.", "预测中，这笔差额由资产补上。")
        else:
            note = t(f"The plan records {total} from asset withdrawals and any investment property sales in that year.",
                     f"方案显示，那年共从资产提款和投资物业出售取得{total}。")
    else:
        lead = t(f"The largest draw {when} is in FY{year}, at {total} {basis}.",
                 f"{when}，预测动用资产最多的是 FY{year}，{basis}共动用{total}。")
        note = t("This adds recorded withdrawals and any modeled investment property sale proceeds. Some withdrawals can be larger than the amount needed for bills.",
                 "这个数加总模型里的提款和投资物业出售净收入。提款有时会超过当年付账需要。")
    if gap >= 0.005:
        amount = result_chat.chat_amount(gap, is_cn())
        note += " " + t(f"Even after funding, the model leaves {amount} of bills unpaid that year.",
                        f"动用资产后，这一年仍有{amount}的账单付不起。")
    return lead + " " + note, (year, sources)


def chat_purchase_funding(record, *, show_buffer=True):
    year, amounts, buffer, gap = record
    funding = chat_funding_sources_text(amounts, additional=True)
    if funding:
        reply = t(f"In FY{year}, compared with the plan with no extra purchase, you would take {funding}.",
                  f"FY{year} 加上这笔开支后，跟原方案相比，需要{funding}。")
    else:
        reply = t(f"In FY{year}, the purchase does not increase withdrawals.", f"FY{year} 的试算没有增加提款。")
        if gap < 0.005:
            reply += " " + t("It uses cash the plan would otherwise have left over.", "这笔开支会用掉原本能留下的一部分钱。")
    if amounts["cash"] > 0.005 and amounts["investments"] <= 0.005 and amounts["property"] <= 0.005:
        reply += " " + t("The purchase does not require extra investment sales that year.",
                          "这笔开支在当年不需要额外卖投资。")
    if gap >= 0.005:
        unpaid = result_chat.chat_amount(gap, is_cn())
        reply += " " + t(f"Even after taking money out, {unpaid} of bills remain unpaid that year.",
                          f"动用资金后，那年仍有{unpaid}的账单付不起。")
    money = result_chat.chat_amount(buffer, is_cn()) if buffer is not None else None
    if show_buffer and money is not None:
        reply += " " + t(f"At year-end, cash and investments outside Super total {money}.",
                          f"当年年底，现金和 Super 外投资合计还有{money}。")
    return reply


def chat_home_sale_reading(projection, nominal):
    years = nominal["financial_year_end"]
    sales = nominal.get("residential_property_sale_proceeds")
    if sales is None:
        return t("This saved result does not include property sale details.", "这份旧结果没有物业出售明细。")
    sale_years = years.loc[sales.gt(0.005)]
    if sale_years.empty:
        reply = t("The projection shows no investment property sales across the forecast.",
                  "整个预测期都没有靠卖投资物业来付账。")
    else:
        year = int(sale_years.iloc[0])
        amount = result_chat.chat_amount(float(projection.loc[years.eq(year), "residential_property_sale_proceeds"].iloc[0]), is_cn())
        reply = t(f"The projection first uses investment property sale proceeds in FY{year}, at {amount} net.",
                  f"模型在 FY{year} 首次用卖投资物业的钱来付账，净收入{amount}。")
    reply += " " + t("Your main home is included in wealth, but its sale is outside this model's cash-flow assumptions.",
                      "自住房算进总财富。这个模型的现金流没有模拟出售自住房。")
    wages = nominal["household_gross_income"].gt(0.005)
    after_pay = years.loc[years.gt(years.loc[wages].max())] if wages.any() else years
    if not after_pay.empty:
        year = int(after_pay.iloc[0])
        row = projection.loc[years.eq(year)].iloc[0]
        funding = chat_funding_sources_text(chat_asset_sources(row))
        if funding:
            reply += " " + t(f"In the first year without wages (FY{year}), the plan takes {funding} to help cover bills.",
                              f"工资停下后的第一年（FY{year}），模型用这些钱来付账：{funding}。")
    return reply


def chat_retirement_spending_today(nominal, inputs):
    start = int(nominal.iloc[0]["financial_year_end"])
    year = start + max(household_retirement_offset(inputs), 0)
    budget_row = nominal.loc[nominal["financial_year_end"].eq(year), "recurring_spending"]
    if budget_row.empty:
        return float(inputs["retirement_spending"]), False
    return float(budget_row.iloc[0]) / _discount_factor_for_year(inputs, year), True


def chat_fire_check(nominal, inputs):
    budget, projected = chat_retirement_spending_today(nominal, inputs)
    label = t("Your projected regular retirement spending in today’s dollars", "按今天购买力折算的预计退休日常开支") if projected else t(
        "Your entered retirement budget", "按填写的退休生活费",
    )
    budget_text = result_chat.chat_amount(budget, is_cn())
    target_text = result_chat.chat_amount(budget * 25, is_cn())
    return t(
        f"{label} is {budget_text} a year. If investments had to cover that whole budget, 25 times that is "
        f"{target_text} in today’s dollars. The classic 4% rule came from US historical market research for "
        "about 30 years of withdrawals. Retiring early can mean a longer period to fund.\n\n"
        "Your home helps pay bills if you plan to release equity. Super can help once you qualify to take it out. "
        "For an earlier retirement, check whether accessible money covers the years before then, and test "
        "the date using your own income, costs and taxes.",
        f"{label}是每年{budget_text}。如果这笔钱全靠投资来出，乘以 25 得到{target_text}，"
        "也按今天的购买力算。这个数字只用来粗估。早期的 4% 研究用的是美国历史市场数据，主要看约 30 年。"
        "越早退休，钱可能就要撑越久。\n\n"
        "自住房得有变现安排才能拿来付账。Super 要等符合条件才能用。要判断能不能提早退休，先看"
        "可以动用的钱够不够撑过这段时间，再把日期放进模型，连同收入、开支和税一起试算。",
    )


def chat_fire_withdrawal_reading(amount, rates, from_capital=False):
    if not rates:
        return t("Enter up to three withdrawal rates from 0.01% to 100%.",
                 "请给出一到三个初始提款率，每个都要在 0.01% 到 100% 之间。")
    display_amount = result_chat.chat_amount(amount, is_cn())
    estimates = []
    for rate in rates:
        percent = format(rate.normalize(), "f")
        fraction = float(rate) / 100
        if from_capital:
            annual = amount * fraction
            yearly = result_chat.chat_amount(annual, is_cn(), exact=True)
            monthly = result_chat.chat_amount(round(annual / 12, 2), is_cn(), exact=True)
            estimates.append(t(f"- At {percent}%: {yearly} in year one, about {monthly} per month.",
                               f"- 按 {percent}% 算，第一年可取 {yearly}，平均每月约 {monthly}。"))
        else:
            needed = result_chat.chat_amount(amount / fraction, is_cn())
            estimates.append(t(f"- At {percent}%: {needed} invested.", f"- 按 {percent}% 算，约需准备 {needed.removeprefix('约 ')}。"))
    heading = t(f"Starting with {display_amount} in investable savings:", f"如果有{display_amount}可以用来投资养老：") if from_capital else t(
        f"If your investments need to supply {display_amount} in the first year:", f"如果退休第一年要从投资里拿出{display_amount}：",
    )
    return heading + (
        "\n\n" + "\n".join(estimates) + "\n\n"
        + t("This is a first-year illustration before tax. How long the money lasts depends on the retirement period, market returns, costs and when you can use Super.",
            "这是第一年的税前粗算。钱实际能撑多久，还要看退休年数、市场、开支，以及什么时候能用 Super。")
    )


def chat_part_time_budget_reading(nominal, inputs, kind, annual_income):
    if kind == "need_net_pay":
        return t("How much would the part-time work pay after tax, and is that per week, month or year? With that I can show what is left to cover.",
                 "兼职到手大约多少钱，是按周、月还是年？有了这个数字，我就能算还要从储蓄里拿多少来付日常开支。")
    budget, _ = chat_retirement_spending_today(nominal, inputs)
    with_work = max(budget - annual_income, 0)
    cost, pay, balance, difference = (
        result_chat.chat_amount(value, is_cn()) for value in (budget, annual_income, with_work, budget - with_work)
    )
    if kind == "without_work":
        lead = t(f"Without work, regular living costs would need {cost} from other money each year. With the part-time pay you mentioned, the gap was {balance}. That is {difference} more to cover without work.",
                 f"完全不打工的话，每年日常开支要从其他钱里出{cost}。按刚才的兼职收入算，差额是{balance}。不打工就要多补{difference}。")
    elif with_work == 0:
        lead = t(f"The part-time take-home pay of {pay} a year covers the regular living budget of {cost}.",
                 f"兼职每年到手{pay}，足够覆盖每年{cost}的日常开支。")
    else:
        lead = t(f"You would need to find {balance} a year for regular bills. That is {cost} of living costs less {pay} of after-tax part-time pay.",
                 f"每年还要自己补{balance}。这是日常开支{cost}减去兼职到手的{pay}。")
    return lead + " " + t(
        "This is a budget comparison in today’s dollars. It leaves out other income, loan repayments, one-off bills and investment growth.",
        "这是按今天购买力算的日常预算差额，其他收入、还贷、大额支出和投资回报都没算进去。",
    )


def chat_monthly_amount(annual):
    monthly = abs(annual) / 12
    rounded = math.floor(monthly / 100 + 0.5) * 100 if monthly >= 100 else round(monthly, 2)
    return result_chat.chat_amount(rounded, is_cn(), exact=True)


def chat_monthly_surplus(nominal, inputs):
    first = nominal.iloc[0]
    year = int(first["financial_year_end"])
    breakdown = build_cashflow_breakdown(nominal, inputs)
    flow = result_chat.annual_cashflow(first, breakdown)["cashflow_before_asset_funding"]
    amount = chat_monthly_amount(flow)
    if abs(flow) < 0.005:
        answer = t("The first-year budget roughly breaks even.", "按首年预算，收支大致打平。")
    elif flow > 0:
        answer = t(f"The plan leaves about {amount} a month for saving or other uses.",
                   f"按现在的计划，平均每月约有 {amount} 可以留起来，或另作安排。")
    else:
        answer = t(f"On average, the plan needs about {amount} a month from existing assets to cover bills.",
                   f"平均每月约要从已有资产里拿 {amount} 补贴开支。")
    return answer + " " + t(
        f"That is the FY{year} average after planned bills and tax, before taking money from existing assets or deciding where to put any surplus.",
        f"这是 FY{year} 的月平均，已扣掉计划内开支和税，也没把从已有资产提出来的钱算进去。",
    )


def chat_monthly_budget_change(nominal, inputs):
    start = int(nominal.iloc[0]["financial_year_end"])
    year = start + max(household_retirement_offset(inputs), 0)
    rows = nominal.loc[nominal["financial_year_end"].eq(year)]
    if rows.empty:
        return t("The retirement budget starts after the last year shown in this projection.",
                 "退休生活费从本次预测期结束之后才开始，图里还没有退休后的开支。")
    if year == start:
        current = float(inputs["annual_living_expenses"])
        earlier = t("Working-years budget entered", "填写的退休前年预算折算")
    else:
        current = float(nominal.iloc[0]["recurring_spending"])
        earlier = t(f"First forecast year (FY{start})", f"预测首年（FY{start}）")
    retired = float(rows.iloc[0]["recurring_spending"]) / _discount_factor_for_year(inputs, year)
    before, after = chat_monthly_amount(current), chat_monthly_amount(retired)
    difference = retired - current
    if abs(difference) < 0.005:
        lead = t("Regular living costs are about the same each month.", "退休前后，每个月的日常生活费差不多。")
    else:
        change = chat_monthly_amount(difference)
        lead = t(f"Regular living costs {'rise' if difference > 0 else 'fall'} by about {change} a month.",
                 f"退休后，每个月日常生活费约{'多' if difference > 0 else '少'} {change}。")
    return lead + "\n\n" + t(
        f"- {earlier}: about {before}/month\n- When retirement spending starts (FY{year}): about {after}/month\n\nBoth use today’s purchasing power and cover regular living costs.",
        f"- {earlier}：每月约 {before}。\n- 开始用退休预算时（FY{year}）：每月约 {after}。\n\n两笔都按今天的购买力折算，只比较日常生活费。",
    )


def chat_wealth_purchasing_power(nominal, inputs, value_mode):
    last = nominal.iloc[-1]
    year = int(last["financial_year_end"])
    future = float(last["total_wealth"])
    discounted = future / _discount_factor_for_year(inputs, year)
    raw_amount = result_chat.chat_amount(future, is_cn())
    today_amount = result_chat.chat_amount(discounted, is_cn())
    mode = t("today’s dollars", "按今天购买力折算的金额") if value_mode == "Present Value" else t("future dollars", "未来金额")
    return t(
        f"Your chart is showing {mode}. In FY{year}, projected wealth is {raw_amount} in that year’s dollars, equivalent to {today_amount} at today’s prices under the plan’s inflation assumption.",
        f"图里显示的是{mode}。到 FY{year}，预计总财富是{raw_amount}。按这份方案的通胀假设，那笔钱大约能买到今天{today_amount.removeprefix('约 ')}能买到的东西。",
    )


def chat_liquid_assets_reading(nominal, inputs, query, value_mode):
    stage, year = query
    if stage == "ambiguous":
        return t("Which financial year should I use for the balance?", "你想用哪个财年的余额来算？"), None, query
    years = nominal["financial_year_end"]
    if stage == "no_wages":
        paid_years = years[nominal["household_gross_income"].gt(0.005)]
        year = int(paid_years.iloc[-1]) + 1 if not paid_years.empty else int(years.iloc[0])
        if year > int(years.iloc[-1]):
            return t("Household wages continue through the last year of this projection.",
                     "这次预测到最后一年都还有工资，暂时看不到两人都停薪时的余额。"), None, query
        stage = "opening"
    current = year is None
    year = int(years.iloc[0]) if current else year
    rows = nominal.loc[years.eq(year)]
    if rows.empty:
        return t(f"FY{year} is outside this projection.", f"FY{year} 超出了这次预测范围。"), None, query
    row = rows.iloc[0]
    cash, investments = (row.get(f"{stage}_{name}_balance") for name in ("cash_reserve", "non_super"))
    if pd.isna(cash) or pd.isna(investments):
        return t("This result does not include the cash and non-Super balances for that date.",
                 "这份结果没有保留这个时点的现金和 Super 外投资余额。"), None, query
    factor = _discount_factor_for_year(inputs, year) if not current and value_mode == "Present Value" else 1
    amounts = [result_chat.chat_amount(value / factor, is_cn()) for value in (cash + investments, cash, investments)]
    position = t("At the start of the plan", "按模型期初") if current else t(
        f"At the {'start' if stage == 'opening' else 'end'} of FY{year}",
        f"按 FY{year} {'年初' if stage == 'opening' else '年底'}预测",
    )
    answer = t(
        f"{position}, cash and investments outside Super total {amounts[0]}. Cash is {amounts[1]} and investments outside Super are {amounts[2]}.",
        f"{position}，现金和 Super 外投资合计{amounts[0]}。其中现金{amounts[1]}，Super 外投资{amounts[2]}。",
    )
    answer += " " + t("This excludes the balance of Super, property and trust assets. The investment balance is before any tax or costs of selling.",
                       "这里不把 Super、房产和信托余额加进去。投资金额也还没扣掉卖出时可能产生的税费。")
    if not current:
        answer += " " + (t("Figures are in today's dollars.", "金额按今天的购买力显示。")
                         if value_mode == "Present Value" else t("Figures use that year's prices.", "金额按那个财年的价格水平显示。"))
        earlier = nominal.loc[years.lt(year) if stage == "opening" else years.le(year)]
        sales = earlier.get("residential_property_sale_proceeds", pd.Series(dtype=float)).gt(0.005).any()
        super_draws = any(earlier.get(column, pd.Series(dtype=float)).gt(0.005).any() for column in
                          ("total_minimum_pension_drawdown", "total_extra_super_withdrawal"))
        if sales or super_draws:
            movements = [label for exists, label in (
                (sales, t("sold investment property", "卖过投资物业")),
                (super_draws, t("taken money from Super", "从 Super 提过款")),
            ) if exists]
            action = t(" and ", "、").join(movements)
            answer += " " + t(f"Before that point, the displayed plan has already {action}. A plan excluding those cash movements could have different balances.",
                               f"到这个时点前，原方案已经{action}。如果把这些资金变动拿掉，余额需要另外试算。")
    units = "" if current else t(
        "in today's dollars" if value_mode == "Present Value" else "in that year's dollars",
        "按今天的购买力" if value_mode == "Present Value" else "按该财年金额",
    )
    date = (stage, None if current else year)
    return answer, (float(cash) / factor, float(investments) / factor, position, units), date


def chat_liquid_equity_reading(balances, drop, weight):
    cash, investments, position, units = balances
    if not 0 <= drop <= 100 or (weight is not None and not 0 <= weight <= 100):
        return t("Please use a fall and a share allocation between 0% and 100%.",
                 "跌幅和股票占比都请输入 0% 到 100% 之间的数。")
    if investments < 0.005:
        return t(f"{position}, there are no investments outside Super. The assumed fall does not reduce this balance.",
                 f"{position}，没有 Super 外投资。假设的股市下跌不会减少这笔手头资金。")
    share = 50.0 if weight is None else weight
    lost = investments * share / 100 * drop / 100
    left, loss, untouched = (result_chat.chat_amount(value, is_cn()) for value in (cash + investments - lost, lost, cash))
    intro = t(f"If shares make up {share:g}% of the investments and fall {drop:g}%", f"如果股票占投资的 {share:g}%，而股价跌 {drop:g}%")
    reply = t(
        f"{intro}, cash and investments outside Super would total {left}. The investment value falls by {loss} and bank cash stays at {untouched}.",
        f"{intro}，现金和 Super 外投资合计会剩{left}。投资市值会少{loss}，银行现金还是{untouched}。",
    )
    anchor = t(f"Using the balance {position[0].lower() + position[1:]}", position)
    if units:
        anchor += t(f" ({units})", f"（{units}）")
    reply = anchor + t(". ", "。") + reply
    if weight is None:
        reply += " " + t("I used 50% for illustration because the plan does not show your share allocation. What proportion of these investments is in shares?",
                          "模型里没填股票占比，所以先用五成举个例子。你的 Super 外投资里，实际有几成是股票？")
    return reply + " " + t(
        "This is a one-off price change. The rest of the investments stay fixed and tax or sale costs are excluded.",
        "这只估算一次股价变动。其他投资价格保持不变，卖出时的税费另计。",
    )


def chat_cash_runway_reading(nominal_projection):
    first = nominal_projection.iloc[0]
    cash = first.get("opening_cash_reserve_balance")
    annual = first.get("recurring_spending")
    if pd.isna(cash) or pd.isna(annual):
        return t("I need the opening cash balance and regular living costs to work out the months.",
                 "要算能撑几个月，需要有期初存款和日常生活费这两个数字。")
    if annual <= 0:
        return t("There are no regular living costs in the opening year of this plan. Check that input before estimating how long the cash will last.",
                 "这份方案的首年日常生活费填的是零。先核对这项开支，才能估算存款能撑多久。")
    cash_value = result_chat.chat_amount(float(cash), is_cn())
    monthly_value = result_chat.chat_amount(float(annual) / 12, is_cn())
    months = float(cash) / float(annual) * 12
    if months <= 0:
        duration = t("There is no opening cash reserve to cover those costs.", "期初没有存款可以用来付这些开支。")
    elif months < 1:
        duration = t("Your cash would cover less than one month of regular living costs.",
                     "现有存款连一个月的日常生活费都撑不到。")
    else:
        duration = t(f"Your cash would cover roughly {months:.1f} months of regular living costs.",
                     f"只靠存款，日常生活费大约能撑 {months:.1f} 个月。")
    return duration + " " + t(
        f"That's {cash_value} in opening cash at {monthly_value} a month. Investments, Super, other income, and bills outside regular living costs are excluded.",
        f"按期初存款{cash_value}、每月日常开支{monthly_value}估算。这里没算投资、Super、其他收入，也没算日常生活费以外的账单。",
    )


def chat_bridge_reading(projection, nominal):
    years = nominal["financial_year_end"]
    wage = nominal["household_gross_income"].gt(0.005)
    last_pay = years.loc[wage]
    start = int(last_pay.iloc[-1]) + 1 if not last_pay.empty else int(years.iloc[0])
    end = int(years.iloc[-1])
    if start > end:
        return t("Wages continue through the last forecast year, so this run does not show the period after wages stop.",
                 "工资持续到最后一个预测财年，这次结果还没有覆盖工资停止后的生活费。")
    draw_years = years.loc[result_chat.projected_super_draws(nominal).ge(0.005)]
    prior_draws = draw_years.loc[draw_years.lt(start)]
    later_draws = draw_years.loc[draw_years.ge(start)]
    first_draw = None if later_draws.empty else int(later_draws.iloc[0])
    intro = ""
    if not prior_draws.empty:
        earlier = int(prior_draws.iloc[0])
        intro = t(f"The model already shows Super withdrawals in FY{earlier}, before household wages ended.",
                  f"模型在 FY{earlier} 已记录 Super 提款，当时家庭还有工资收入。") + " "
    stop = end if first_draw is None else max(start, first_draw - 1)
    block = projection.loc[years.between(start, stop)]
    gap_years = years.loc[years.between(start, stop) & nominal["unmet_shortfall"].gt(0.005)]
    sources = []
    for column, label in (
        ("cash_reserve_withdrawal", t("cash and offsets", "现金和房贷抵消账户")),
        ("non_super_withdrawal", t("investments outside Super", "Super 外投资")),
        ("residential_property_sale_proceeds", t("property sale proceeds", "卖投资物业所得")),
        ("residential_property_net_cashflow", t("net rental income", "租金净收入")),
        ("discretionary_trust_net_income", t("trust income", "信托收入")),
        ("total_minimum_pension_drawdown", t("regular Super payments", "Super 定期提款")),
        ("total_extra_super_withdrawal", t("extra Super withdrawals", "额外 Super 提款")),
    ):
        if column in block and (total := float(block[column].sum())) >= 0.005:
            amount = result_chat.chat_amount(total, is_cn())
            sources.append(t(f"{amount} from {label}", f"{label} {amount}"))
    timing = f"FY{start}–FY{stop}" if start != stop else f"FY{start}"
    if sources:
        funding = t(f"In {timing}, the plan uses " + ", ".join(sources) + " to help pay the bills.",
                    f"{timing} 用来付生活费的钱包括：" + "、".join(sources) + "。")
    else:
        funding = t(f"The plan shows no withdrawals from cash or investments and no property sales in {timing}.",
                    f"{timing} 的预测中没有动用现金或投资，也没有靠出售物业筹钱。")
    funding = intro + funding
    if not gap_years.empty:
        first_gap = int(gap_years.iloc[0])
        value = result_chat.chat_amount(float(projection.loc[years.eq(first_gap), "unmet_shortfall"].iloc[0]), is_cn())
        gap = t(f"The first unpaid bills in this period are in FY{first_gap}. There is still {value} to pay that year.",
                f"这段时间最早在 FY{first_gap} 出现付不起的账单，当年还差{value}。")
        if first_draw is not None and first_draw > stop:
            when = t("next", "下一次") if not prior_draws.empty else t("first", "首次")
            gap += " " + t(f"The {when} modelled Super withdrawal is in FY{first_draw}.",
                           f"模型里{when} Super 提款在 FY{first_draw}。")
        return funding + "\n\n" + gap
    if first_draw == start:
        return funding + " " + t(f"The forecast covers all bills in FY{start}, the first year without household wages.",
                                  f"FY{start} 是家庭没有工资收入的第一个预测财年，按这份方案，当年的账单都能付清。")
    if first_draw is not None:
        if not prior_draws.empty:
            return funding + " " + t(
                f"The forecast covers this period before Super withdrawals resume in FY{first_draw}.",
                f"按这份测算，这段开支能付清，到 FY{first_draw} 再次从 Super 提款。",
            )
        return funding + " " + t(f"That covers the {stop - start + 1}-year gap until the first modelled Super withdrawal in FY{first_draw}.",
                                  f"按这份测算，够撑 {stop - start + 1} 年，接到 FY{first_draw} 模型开始从 Super 提款。")
    return funding + " " + t(f"Projected bills are covered through FY{end}, the last year modelled, with no Super withdrawal in that period.",
                              f"按这份测算，够用到最后一个预测财年 FY{end}。这段期间模型没有显示 Super 提款。")


def simulated_gap_facts(curve, samples, nominal, inputs, value_mode):
    if curve is None or curve.empty:
        return None
    cumulative = curve["failed_by_year_count"]
    failed = int(cumulative.iloc[-1])
    total = int(curve["total_simulations"].iloc[-1])
    if failed == 0:
        return {"failed": 0, "total": total}
    midpoint = curve.loc[cumulative.ge((failed + 1) // 2)].iloc[0]
    pay = nominal.loc[nominal["household_gross_income"].gt(0.005), "financial_year_end"]
    wage_end = int(pay.iloc[-1]) + 1 if not pay.empty else None
    amounts = [amount if value_mode == "Future Value" else amount / _discount_factor_for_year(inputs, int(year))
               for year, amount in (samples or ())]
    return {
        "failed": failed, "total": total,
        "median_year": int(midpoint["financial_year_end"]), "failed_by_median_year": int(midpoint["failed_by_year_count"]),
        "wage_end": wage_end if wage_end is not None and wage_end <= int(nominal["financial_year_end"].iloc[-1]) else None,
        "median_amount": float(pd.Series(amounts).median()) if amounts else None, "value_mode": value_mode,
    }


def chat_simulated_gap_reading(facts):
    if facts is None:
        return t("Run the simulation to see when market outcomes first leave bills unpaid.",
                 "运行模拟后，就能查看市场情景下通常在哪一年开始付不起账单。")
    failed, total = facts["failed"], facts["total"]
    if failed == 0:
        return t(f"All {total:,} simulated paths covered the projected bills.",
                 f"这 {total:,} 次模拟都付清了预计开支。")
    median_year, count = facts["median_year"], facts["failed_by_median_year"]
    timing = t(
        f"{failed:,} of {total:,} simulations missed a bill. Of those {failed:,}, {count:,} first ran short by FY{median_year}.",
        f"{total:,} 次模拟中，有 {failed:,} 次出现付不起的账单。其中 {count:,} 次在 FY{median_year} 或更早首次出现缺口。",
    )
    if count == failed:
        timing = t(f"By FY{median_year}, {failed:,} of {total:,} simulations had already missed a bill.",
                   f"截至 FY{median_year}，{total:,} 次模拟中有 {failed:,} 次已出现付不起的账单。")
    if (wage_end := facts["wage_end"]) is not None:
        offset = median_year - wage_end
        years = "year" if abs(offset) == 1 else "years"
        relation = t(f" That's {abs(offset)} {years} {'before' if offset < 0 else 'after'} household wages stop.",
                     f" 那是家庭工资停止{'前' if offset < 0 else '后'} {abs(offset)} 年。") if offset else t(
            " That's the same year household wages stop.", " 正好是家庭工资停发的那一年。")
        timing += relation
    if facts["median_amount"] is None:
        return timing + " " + t("Rerun this saved result to calculate the first unpaid amounts.",
                                  "重新运行这份旧结果，就能看到第一次付不起的金额。")
    median = result_chat.chat_amount(facts["median_amount"], is_cn())
    basis = t("in today's dollars", "按今天购买力") if facts["value_mode"] == "Present Value" else t("in each year's dollars", "按各年金额")
    return timing + "\n\n" + t(f"The typical first unpaid amount was {median} {basis}, using the median of the runs that missed a bill.",
                                 f"在出现缺口的模拟里，第一次付不起的金额中位数是{median}（{basis}）。")


def chat_retirement_timing(inputs, people, start, end):
    lines = []
    future_years = []
    for number in people:
        age = int(inputs[f"person{number}_retirement_age"])
        year = start + age - int(inputs[f"person{number}_current_age"])
        if year < start:
            timeline = t(f"Already retired at age {age}, according to the plan.",
                         f"按填写的资料，已在 {age} 岁退休。")
        elif year > end:
            timeline = t(f"Target age {age} is beyond the projection period.", f"目标退休年龄是 {age} 岁，超出本次预测期。")
        else:
            timeline = t(f"Retirement age {age} · FY{year}", f"{age} 岁退休 · FY{year}")
            future_years.append(year)
        lines.append(t(f"Person {number} · {timeline}", f"人物 {number} · {timeline}"))
    if len(future_years) == 2:
        gap = abs(future_years[0] - future_years[1])
        lines.append(t("Both targets fall in the same financial year.", "两人的目标退休时间在同一财年。") if not gap else
                     t(f"Their targets are {gap} financial years apart.", f"两人的目标退休时间相差 {gap} 个财年。"))
    lines.append(t("These are dates in the plan. Super access and the government Age Pension have separate rules.",
                   "以上是方案中的退休时间。Super 提取和政府 Age Pension 另有各自条件。"))
    return "\n\n".join(lines)


def chat_compare_tested_plans(first, second, *, cash_first=False, exact_cash=False, include_purchase_funding=True):
    plans = (first, second)
    if cash_first and all(plan.get("purchase_funding") for plan in plans):
        purchases = [dict(plan["identity"]).get("large_expenses") for plan in plans]
        if (all(plan["changed"] == ("large_expenses",) for plan in plans)
                and purchases[0][0] != purchases[1][0] and purchases[0][1] == purchases[1][1]):
            early, late = sorted(plans, key=lambda plan: plan["purchase_funding"][0])
            early_year, year = early["purchase_funding"][0], late["purchase_funding"][0]
            early_balance, late_balance = (plan.get("year_end_accessible", {}).get(year) for plan in (early, late))
            if early_balance is not None and late_balance is not None:
                difference = late_balance - early_balance
                amount = result_chat.chat_amount(abs(difference), is_cn(), exact=exact_cash)
                if abs(difference) < 0.005:
                    lead = t(f"By the end of FY{year}, both dates leave the same amount available outside Super.",
                             f"到 FY{year} 年底，两个日期留下的 Super 外可动用资金一样多。")
                else:
                    better = year if difference > 0 else early_year
                    lead = t(
                        f"Buying in FY{better} leaves {amount} more in cash and investments outside Super at the end of FY{year}.",
                        f"同样看到 FY{year} 年底，在 FY{better} 买，手里的现金和 Super 外投资会多{amount}。",
                    )
                left, right = (result_chat.chat_amount(value, is_cn(), exact=exact_cash)
                               for value in (early_balance, late_balance))
                balances = t(
                    f"At that same year-end, you would have {left} if you buy in FY{early_year}, or {right} if you buy in FY{year}.",
                    f"在同一个年底，FY{early_year} 买会剩{left}，FY{year} 买会剩{right}。",
                )
                if not exact_cash and left == right and abs(difference) >= 0.005:
                    balances += " " + t("Both balances round to the same figure.", "两笔余额取整到千元后显示相同。")
                answer = [lead, balances]
                if include_purchase_funding:
                    answer.extend(chat_purchase_funding(plan["purchase_funding"], show_buffer=False) for plan in (early, late))
                return "\n\n".join(answer)
        lines = [t("Here’s how the two dates affect the money you can use in the year of purchase.",
                   "先看两个日期各要动用哪笔钱，以及各自年底手边还剩多少。")]
        lines.extend(chat_purchase_funding(plan["purchase_funding"]) for plan in plans)
        lines.append(t("Each balance is for that option’s purchase year, so the dates differ.",
                       "这两个余额各自对应购买当年的年底。"))
        return "\n\n".join(lines)
    gaps = tuple(plan["adjusted_gap"] for plan in plans)
    market = all(plan["adjusted_outcomes"] is not None for plan in plans)
    comparison = []
    if gaps[0] != gaps[1]:
        stronger = max(plans, key=lambda plan: plan["adjusted_gap"] or math.inf)
        tail = t("shows no funding gap in the projection", "在预测期内没有资金缺口")
        if stronger["adjusted_gap"] is not None:
            tail = t(f"first shows a gap later, in FY{stronger['adjusted_gap']}",
                     f"的首个资金缺口较晚，出现在 FY{stronger['adjusted_gap']}")
        comparison.append(t(
            f"If paying every planned bill is your priority, start with “{stronger['label']}”. Under fixed returns, that option {tail}.",
            f"如果优先考虑能否付清预计开支，先看「{stronger['label']}」。按固定回报，这个方案{tail}。",
        ))
    elif gaps[0] is None:
        comparison.append(t("Under fixed returns, both options pay all projected bills.",
                            "按固定回报，两种方案都能付清预测期内的开支。"))
    else:
        comparison.append(t(f"Both options first show unpaid bills in FY{gaps[0]}.",
                            f"两种方案都在 FY{gaps[0]} 首次出现付不起的账单。"))
    if market:
        rates = [plan["adjusted_outcomes"][0] / plan["adjusted_outcomes"][1] for plan in plans]
        counts = [result_chat.chat_rate(rate) for rate in rates]
        comparison.append(t(
            f"With market variation, the first and second tests covered every bill in {counts[0]} and {counts[1]} of runs, respectively.",
            f"考虑市场波动后，第一和第二个方案分别有 {counts[0]} 和 {counts[1]} 的模拟路径能一路付清预计开支。",
        ))
        if rates[0] != rates[1]:
            if counts[0] == counts[1]:
                paid_1, runs_1 = first["adjusted_outcomes"][:2]
                paid_2, runs_2 = second["adjusted_outcomes"][:2]
                comparison.append(t(
                    f"The percentages round to the same figure. The actual counts were {paid_1:,} of {runs_1:,} "
                    f"and {paid_2:,} of {runs_2:,}.",
                    f"取整后比例相同。原始结果分别是 {runs_1:,} 次中有 {paid_1:,} 次付清所有开支，"
                    f"以及 {runs_2:,} 次中有 {paid_2:,} 次。",
                ))
            better_market = plans[0 if rates[0] > rates[1] else 1]
            comparison.append(t(f"“{better_market['label']}” held up better on that measure.",
                                f"按这一项看，「{better_market['label']}」表现较好。"))
    else:
        comparison.append(t("To compare which is more resilient in weaker markets, run Monte Carlo for both.",
                            "要比较哪种更能扛住较差市场，可以给两个方案都跑一次蒙特卡洛。"))
    lines = [" ".join(comparison),
             t("Here are the two confirmed tests against the same displayed plan.",
               "以下是以同一份当前方案为基准、已确认运行的两次试算。")]
    for plan in plans:
        wealth = result_chat.render_chat_reference("final_wealth", plan["wealth"], is_cn())
        gap_year = plan["adjusted_gap"]
        gap = f"FY{gap_year}" if gap_year is not None else t("none in projection", "预测期内无缺口")
        line = plan["label"] + "\n" + t(f"Ending wealth {wealth} · First funding gap {gap}",
                                        f"期末财富 {wealth} · 首个资金缺口 {gap}")
        if plan.get("cashflow"):
            line += "\n" + plan["cashflow"]
        lines.append(line)
    if first["wealth"] != second["wealth"]:
        better = max(plans, key=lambda plan: plan["wealth"])
        delta = result_chat.render_chat_reference("final_wealth", abs(first["wealth"] - second["wealth"]), is_cn())
        lines.append(t(f"The higher projected ending wealth is in “{better['label']}”, by {delta}.",
                       f"到预测期末，「{better['label']}」预计会比另一方案多{delta}。"))
    return "\n\n".join(lines)


def render_chat_scenario_preview(chat, inputs, projection, nominal_projection, value_mode, seed, success_rate):
    preview = chat.get("scenario_preview")
    if not preview:
        return
    changes, request = preview
    with st.container(border=True, key="chat_scenario_preview", gap="xxsmall"):
        st.markdown(t("**Preview scenario**", "**预览试算情景**"))
        for key, value in changes.items():
            if key == "large_expenses":
                expense = value[-1]
                year, amount = expense["financial_year"], expense["amount"]
                exact = aud(amount)
                st.text(t(f"FY{year} · Add {exact} in one-off after-tax spending",
                          f"FY{year} · 新增税后一次性支出 {exact}"))
            elif key in result_chat.ANNUAL_SPENDING_LABELS:
                label = t(*result_chat.ANNUAL_SPENDING_LABELS[key])
                st.text(f"{label} · {aud(inputs[key])} → {aud(value)}")
                st.caption(t("Annual budget in starting-year dollars.", "年支出预算以模型起始年的金额填写。"))
            else:
                number = key[6]
                st.text(t(f"Person {number} · retirement age: {inputs[key]} years old → {value} years old",
                          f"人物 {number} · 退休年龄：{inputs[key]} 岁 → {value} 岁"))
                pension_age = inputs.get(f"person{number}_pension_start_age")
                if pension_age and inputs.get("module_pension_enabled", True):
                    st.caption(t(f"Modelled Super pension still starts at age {pension_age}.",
                                 f"模型中的 Super 养老金开始年龄仍为 {pension_age} 岁。"))
        st.caption(t("Your inputs stay unchanged.", "这次试算不会改动当前输入。"))
        run, cancel = st.columns(2)
        if cancel.button(t("Cancel", "取消"), key="result_chat_cancel_preview", width="stretch"):
            chat.pop("scenario_preview")
            st.rerun()
        run_base = run.button(t("Run comparison", "运行比较"), key="result_chat_run_preview", type="primary", width="stretch")
        include_market = st.button(t("Run with Monte Carlo", "运行比较并加入蒙特卡洛"), key="result_chat_preview_market",
                                   disabled=seed is None, width="stretch")
        if not (run_base or include_market):
            return
    adjusted_inputs = {**inputs, **changes}
    adjusted_gap_facts = None
    try:
        if validate_inputs(adjusted_inputs):
            raise ValueError
        with st.spinner(t("Running scenario comparison…", "正在运行情景比较……")):
            if include_market:
                simulation = run_scenario_cached(adjusted_inputs, seed)
                nominal_adjusted = simulation["det_df"]
                adjusted_outcomes = result_chat.simulated_risk_summary(
                    convert_summary_df_for_value_mode(simulation["summary_df"], adjusted_inputs, value_mode),
                )
                adjusted_gap_facts = simulated_gap_facts(
                    simulation["failure_prob_df"], simulation.get("first_market_gaps"), nominal_adjusted, adjusted_inputs, value_mode,
                )
            else:
                nominal_adjusted = run_deterministic_what_if_cached(adjusted_inputs)
                adjusted_outcomes = None
            adjusted = convert_det_df_for_value_mode(nominal_adjusted, adjusted_inputs, value_mode)
    except (ArithmeticError, ValueError):
        reply = t("This scenario could not be calculated. Check the requested ages and amounts and try again.",
                  "这个情景无法计算。请检查指定的年龄和金额后重试。")
    else:
        base_final = float(projection.iloc[-1]["total_wealth"])
        alt_final = float(adjusted.iloc[-1]["total_wealth"])
        base_gap = first_unfunded_year(nominal_projection)
        alt_gap = first_unfunded_year(nominal_adjusted)
        gap_details = None
        if alt_gap is not None:
            unmet = float(adjusted.loc[adjusted["financial_year_end"].eq(alt_gap), "unmet_shortfall"].iloc[0])
            amount = result_chat.render_chat_reference("final_wealth", unmet, is_cn())
            gap_details = t(
                f"FY{alt_gap} · Bills left unpaid in the adjusted plan: {amount}",
                f"FY{alt_gap} · 调整方案当年付不起的预计开支：{amount}",
            )
        def gap_label(year):
            return f"FY{year}" if year is not None else t("None in projection", "预测期内无缺口")
        b, a = (result_chat.render_chat_reference("final_wealth", amount, is_cn()) for amount in (base_final, alt_final))
        relative_wealth = result_chat.wealth_change_words(alt_final - base_final, is_cn())
        labels, checkpoints = [], []
        if "large_expenses" in changes:
            expense = changes["large_expenses"][-1]
            year = expense["financial_year"]
            checkpoints.append(year)
            amount = result_chat.render_chat_reference("final_wealth", expense["amount"], is_cn())
            labels.append(t(f"FY{year} · One-off expense {amount}", f"FY{year} · 一次性支出 {amount}"))
        if spending_key := next((key for key in changes if key in result_chat.ANNUAL_SPENDING_LABELS), None):
            label = t(*result_chat.ANNUAL_SPENDING_LABELS[spending_key])
            old, new = (result_chat.render_chat_reference("final_wealth", value, is_cn())
                        for value in (inputs[spending_key], changes[spending_key]))
            labels.append(f"{label} · {old} → {new}")
            checkpoints.append(inputs["start_financial_year"] + (
                household_retirement_offset(adjusted_inputs) if spending_key == "retirement_spending" else 0
            ))
        for key, age in changes.items():
            if not key.endswith("_retirement_age"):
                continue
            person = key[6]
            labels.append(t(f"Person {person} retires at {age} years old", f"人物 {person} 在 {age} 岁退休"))
            first_changed_age = max(inputs[f"person{person}_current_age"], min(age, inputs[key]))
            checkpoints.append(
                inputs["start_financial_year"] + first_changed_age - inputs[f"person{person}_current_age"]
            )
        change_label, checkpoint = " · ".join(labels), min(checkpoints)
        reply = t(
            f"Deterministic scenario comparison\n{change_label}\nFinal wealth · {b} → {a}\nProjected ending wealth {relative_wealth}.\n"
            f"First funding gap · {gap_label(base_gap)} → {gap_label(alt_gap)}\n"
            "The left value is the displayed plan. This comparison assumes fixed investment returns.",
            f"确定性情景比较\n{change_label}\n期末财富 · {b} → {a}\n预计期末总财富{relative_wealth}。\n"
            f"首个资金缺口 · {gap_label(base_gap)} → {gap_label(alt_gap)}\n"
            "左侧为当前显示的方案。此试算按固定投资回报计算。",
        )
        if gap_details:
            reply += "\n\n" + gap_details
        if any(key.endswith("_retirement_age") for key in changes):
            if alt_gap is not None:
                projected_gaps = adjusted["unmet_shortfall"]
                index = projected_gaps.idxmax()
                tight_year = int(adjusted.loc[index, "financial_year_end"])
                amount = result_chat.chat_amount(float(projected_gaps.loc[index]), is_cn())
                reply += "\n\n" + t(f"FY{tight_year} has the most unpaid bills, at {amount}.",
                                      f"最吃紧的是 FY{tight_year}，当年付不起的账单最多，合计{amount}。")
            else:
                need = cashflow_asset_funding_need(adjusted, build_cashflow_breakdown(adjusted, adjusted_inputs))
                base_need = cashflow_asset_funding_need(projection, build_cashflow_breakdown(projection, inputs))
                additional = need - base_need
                if not additional.empty and additional.max() >= 0.005:
                    tight_year = int(adjusted.loc[additional.idxmax(), "financial_year_end"])
                    amount = result_chat.chat_amount(float(additional.max()), is_cn())
                    reply += "\n\n" + t(
                        f"FY{tight_year} feels the biggest squeeze from this change: it needs {amount} more from assets or other funding. The forecast covers those bills.",
                        f"这项调整让 FY{tight_year} 的现金压力增加最多，要比原方案多动用{amount}的资产或另筹资金。按这份试算，当年的账单仍能付清。",
                    )
        balances = ("ending_cash_reserve_balance", "ending_non_super_balance")
        comparison_cash = scenario_cashflow = funding_at_checkpoint = purchase_funding = None
        year_end_accessible = {}
        if checkpoint in projection["financial_year_end"].values and all(
            col in projection and col in adjusted for col in balances
        ):
            base_buffer, adjusted_buffer = (
                float(frame.loc[frame["financial_year_end"].eq(checkpoint), list(balances)].iloc[0].sum())
                for frame in (projection, adjusted)
            )
            cash_values = " → ".join(result_chat.render_chat_reference("final_wealth", value, is_cn())
                                     for value in (base_buffer, adjusted_buffer))
            comparison_cash = t(
                f"FY{checkpoint} year-end cash reserves and non-Super investments · {cash_values}",
                f"FY{checkpoint} 年底现金储备与 Super 外投资 · {cash_values}",
            )
            reply += "\n\n" + comparison_cash
            displayed_years = []
            for frame, scenario in ((projection, inputs), (adjusted, adjusted_inputs)):
                row = frame.loc[frame["financial_year_end"].eq(checkpoint)].iloc[0]
                breakdown = build_cashflow_breakdown(frame, scenario)
                displayed_years.append(result_chat.annual_cashflow(row, breakdown)["cashflow_before_asset_funding"])
            cash_values = " → ".join(result_chat.chat_amount(value, is_cn()) for value in displayed_years)
            difference = result_chat.chat_amount(displayed_years[1] - displayed_years[0], is_cn())
            funding_at_checkpoint = (checkpoint, displayed_years[1])
            scenario_cashflow = t(
                f"FY{checkpoint} cash flow before asset withdrawals and property sales · {cash_values} · Change {difference}",
                f"FY{checkpoint} 动用存量资产或出售物业前的现金流 · {cash_values} · 变化 {difference}",
            )
            reply += "\n\n" + scenario_cashflow
            if "large_expenses" in changes:
                purchase_year = changes["large_expenses"][-1]["financial_year"]
                base_sources, adjusted_sources = (
                    chat_asset_sources(frame.loc[frame["financial_year_end"].eq(purchase_year)].iloc[0])
                    for frame in (projection, adjusted)
                )
                buffer = float(adjusted.loc[adjusted["financial_year_end"].eq(purchase_year), list(balances)].iloc[0].sum())
                unpaid = float(adjusted.loc[adjusted["financial_year_end"].eq(purchase_year), "unmet_shortfall"].iloc[0])
                purchase_funding = (purchase_year, {key: adjusted_sources[key] - base_sources[key] for key in base_sources}, buffer, unpaid)
                year_end_accessible = adjusted.set_index("financial_year_end")[list(balances)].sum(axis=1).to_dict()
        if adjusted_outcomes is not None and success_rate is not None:
            adjusted_success = adjusted_outcomes[0] / adjusted_outcomes[1]
            comparison = f"{result_chat.chat_rate(success_rate)} → {result_chat.chat_rate(adjusted_success)}"
            reply += "\n\n" + t(
                f"Monte Carlo · Share of runs with no funding gap: {comparison}",
                f"蒙特卡洛 · 未出现资金缺口的模拟比例：{comparison}",
            )
        identity = tuple((key, (value[-1]["financial_year"], value[-1]["amount"]) if key == "large_expenses" else value)
                         for key, value in changes.items())
        chat["last_scenario_comparison"] = {"base_gap": base_gap, "adjusted_gap": alt_gap, "changed": tuple(changes),
                                            "adjusted_outcomes": adjusted_outcomes, "cash": comparison_cash,
                                            "adjusted_gap_facts": adjusted_gap_facts,
                                            "gap_details": gap_details, "label": change_label, "wealth": alt_final,
                                            "cashflow": scenario_cashflow,
                                            "funding_at_checkpoint": funding_at_checkpoint, "purchase_funding": purchase_funding,
                                            "year_end_accessible": year_end_accessible,
                                            "identity": identity, "preview": (changes, request)}
        tested = chat.setdefault("tested_scenarios", [])
        tested[:] = [record for record in tested if record["identity"] != identity]
        tested.append(chat["last_scenario_comparison"])
        del tested[:-6]
        chat["last_scenario_preview"] = (changes, request)
    chat.pop("scenario_preview")
    append_chat_turn(chat, t("Run comparison", "运行比较"), reply, None, None, None)
    st.rerun()


def render_chat_analysis_preview(chat, inputs, projection, nominal_projection, value_mode, seed, simulation_outcomes):
    preview = chat.get("analysis_preview")
    if not preview:
        return
    kind, selection = preview
    if kind == "retirement_budget":
        if isinstance(selection, tuple):
            budget_target, budgets, original_budgets = selection
        else:
            budget_target = selection
            budgets = original_budgets = result_chat.retirement_budget_grid(inputs["retirement_spending"])
        budget_label = f"{budget_target:f}%"
        runs = int(inputs["number_of_simulations"])
        text = t(
            f"Annual retirement budget in starting-year dollars · A${budgets[-1]:,} to A${budgets[0]:,} in A${-budgets.step:,} steps\n"
            f"Target {budget_label} · {runs:,} simulations per budget",
            f"退休后年预算（起始年币值）· {budgets[-1]:,} 至 {budgets[0]:,} 澳元，每档 {-budgets.step:,} 澳元\n"
            f"门槛 {budget_label} · 每档模拟 {runs:,} 次",
        )
        go = t("Search retirement budgets", "逐档试算退休预算")
    elif kind == "retirement_market":
        person, target, *bounds = selection
        end_age = bounds[0] if bounds else None
        ages = result_chat.retirement_scan_ages(inputs, person, end_age)
        threshold, runs = f"{target:f}%", int(inputs["number_of_simulations"])
        text = t(
            f"Person {person} · ages {ages.start} to {ages.stop - 1} · target {threshold} · {runs:,} simulations per age",
            f"人物 {person} · {ages.start} 至 {ages.stop - 1} 岁 · 门槛 {threshold} · 每个年龄模拟 {runs:,} 次",
        )
        go = t("Search with Monte Carlo", "逐年运行蒙特卡洛")
    elif kind == "retirement":
        person, end_age = selection if isinstance(selection, tuple) else (selection, None)
        ages = result_chat.retirement_scan_ages(inputs, person, end_age)
        text = t(f"Person {person} · ages {ages.start} to {ages.stop - 1} · fixed returns",
                 f"人物 {person} · {ages.start} 至 {ages.stop - 1} 岁 · 固定回报")
        go = t("Check retirement ages", "逐年试算退休年龄")
    else:
        combined, components = selection
        text = t("Run the retirement and spending changes separately against the same plan.",
                 "以同一方案为基准，分别运行退休调整和支出调整。") + "\n" + combined["label"]
        go = t("Run separately", "分别运行")
    with st.container(border=True, key="chat_analysis_preview", gap="xxsmall"):
        st.text(text)
        st.caption(t("The displayed plan stays unchanged.", "当前显示的方案会保留。"))
        run, cancel = st.columns(2)
        if cancel.button(t("Cancel", "取消"), key="result_chat_cancel_analysis", width="stretch"):
            chat.pop("analysis_preview")
            st.rerun()
        if not run.button(go, key="result_chat_run_analysis", type="primary", width="stretch"):
            return
    try:
        with st.spinner(t("Testing changes…", "正在试算……")):
            if kind == "retirement_budget":
                required = result_chat.retirement_successes_required(budget_target, runs)
                end = int(projection["financial_year_end"].iloc[-1])
                progress = st.progress(0)
                previous = None
                bracket = None
                try:
                    for index, budget in enumerate(budgets, 1):
                        progress.progress((index - 1) / len(budgets), text=t(
                            f"Testing A${budget:,} a year ({index}/{len(budgets)})", f"试算每年 {budget:,} 澳元（{index}/{len(budgets)}）",
                        ))
                        if budget == inputs["retirement_spending"] and simulation_outcomes:
                            passed, total = simulation_outcomes[:2]
                        else:
                            passed, total = retirement_market_counts({**inputs, "retirement_spending": float(budget)}, seed)
                        if total != runs:
                            raise ValueError("Inconsistent simulation count")
                        if passed >= required:
                            reply = t(
                                f"The highest tested budget to reach {budget_label} was A${budget:,} a year in starting-year dollars. "
                                f"{passed:,} of {total:,} runs ({passed / total:.2%}) covered all planned bills through FY{end}.",
                                f"达到 {budget_label} 门槛的最高试算预算为每年 {budget:,} 澳元（起始年币值）。"
                                f"{total:,} 次模拟中有 {passed:,} 次（{passed / total:.2%}）付清截至 FY{end} 的所有预计开支。",
                            )
                            if previous:
                                larger, larger_passed = previous
                                bracket = (budget, larger)
                                reply += "\n\n" + t(
                                    f"The next higher budget, A${larger:,}, fell short with {larger_passed:,}/{total:,} runs ({larger_passed / total:.2%}).",
                                    f"上一档每年 {larger:,} 澳元只有 {larger_passed:,}/{total:,} 次达标（{larger_passed / total:.2%}），低于门槛。",
                                )
                            else:
                                prior_search = chat.get("last_retirement_budget_search")
                                if prior_search and prior_search["target"] == budget_target and prior_search["bracket"]:
                                    _, known_failure = prior_search["bracket"]
                                    if budget < known_failure:
                                        bracket = (budget, known_failure)
                                reply += "\n\n" + t(
                                    "This is the upper end of this search. The result applies to this range and step size.",
                                    "这一档是本轮搜索的上限，结果适用于本轮范围和步长。",
                                )
                            break
                        previous = (budget, passed)
                    else:
                        reply = t(
                            f"No tested retirement budget from A${budgets[-1]:,} to A${budgets[0]:,} reached {budget_label} through FY{end}.",
                            f"每年 {budgets[-1]:,} 至 {budgets[0]:,} 澳元的所有试算档位都未达到 {budget_label} 门槛，预测截至 FY{end}。",
                        )
                finally:
                    progress.empty()
                chat["last_market_search_kind"] = "budget"
                chat["last_retirement_budget_search"] = {
                    "target": budget_target, "grid": budgets, "original": original_budgets, "bracket": bracket,
                }
                reply += "\n\n" + t(
                    f"I tested in A${-budgets.step:,} steps with the same seed and simulation count. Other inputs stayed fixed.",
                    f"每隔 {-budgets.step:,} 澳元试一档，随机种子与模拟次数保持一致，其他输入沿用当前方案。",
                )
            elif kind == "retirement_market":
                chat["last_market_search_kind"] = "age"
                chat["last_retirement_market_search"] = (person, target, end_age)
                chat.pop("retirement_scan_result", None)
                chat.pop("retirement_scan_market_outcome", None)
                key = f"person{person}_retirement_age"
                start = int(projection["financial_year_end"].iloc[0])
                end = int(projection["financial_year_end"].iloc[-1])
                best = previous = None
                progress = st.progress(0)
                try:
                    for index, age in enumerate(ages, 1):
                        progress.progress((index - 1) / len(ages), text=t(
                            f"Testing age {age} ({index}/{len(ages)})", f"试算 {age} 岁（{index}/{len(ages)}）",
                        ))
                        if age == inputs[key] and simulation_outcomes:
                            passed, total = simulation_outcomes[:2]
                        else:
                            passed, total = retirement_market_counts({**inputs, key: age}, seed)
                        if total != runs:
                            raise ValueError("Inconsistent simulation count")
                        year = start + age - ages.start
                        current = (age, year, passed, total)
                        counts = f"{passed:,}/{total:,} ({passed / total:.2%})"
                        if passed >= result_chat.retirement_successes_required(target, total):
                            chat["retirement_scan_result"] = (person, age, year)
                            chat["retirement_scan_market_outcome"] = (passed, total)
                            reply = t(
                                f"Person {person} first met the {threshold} target at age {age} (FY{year}). "
                                f"{counts} of the simulated paths covered all planned bills through FY{end}.",
                                f"人物 {person} 最早在 {age} 岁（FY{year}）达到 {threshold} 门槛。"
                                f"{total:,} 次模拟中，有 {passed:,} 次（{passed / total:.2%}）付清了截至 FY{end} 的所有预计开支。",
                            )
                            if previous is not None:
                                prior_age, prior_year, prior_pass, prior_total = previous
                                prior_counts = f"{prior_pass:,}/{prior_total:,} ({prior_pass / prior_total:.2%})"
                                reply += "\n\n" + t(
                                    f"One year earlier, age {prior_age} (FY{prior_year}) reached {prior_counts} and fell below the target.",
                                    f"再提早一年、在 {prior_age} 岁（FY{prior_year}）退休时，结果为 {prior_counts}，未达门槛。",
                                )
                            break
                        if best is None or passed > best[2]:
                            best = current
                        previous = current
                    else:
                        age, year, passed, total = best
                        counts = f"{passed:,}/{total:,} ({passed / total:.2%})"
                        reply = t(
                            f"No age from {ages.start} to {ages.stop - 1} reached {threshold} through FY{end}. "
                            f"The highest result was {counts} at age {age} (FY{year}).",
                            f"试过 {ages.start} 至 {ages.stop - 1} 岁，截至 FY{end}，没有任何年龄达到 {threshold}。"
                            f"最高结果为 {age} 岁（FY{year}）的 {counts}。",
                        )
                finally:
                    progress.empty()
                reply += "\n\n" + t(
                    "The search changes retirement age alone and reuses the plan's simulation count and random seed at each age. Actual markets can differ.",
                    "逐年试算只改变退休年龄，其他输入保持一致。每个年龄使用当前方案的模拟次数和相同随机种子。实际市场可能不同。",
                )
            elif kind == "retirement":
                chat.pop("retirement_scan_result", None)
                chat.pop("retirement_scan_market_outcome", None)
                key = f"person{person}_retirement_age"
                start = int(projection["financial_year_end"].iloc[0])
                end = int(projection["financial_year_end"].iloc[-1])
                prior_gap = None
                for age in ages:
                    path = run_deterministic_what_if_cached({**inputs, key: age})
                    gap = first_unfunded_year(path)
                    if gap is None:
                        year = start + age - ages.start
                        chat["retirement_scan_result"] = (person, age, year)
                        reply = t(
                            f"Age {age} (FY{year}) is the earliest tested retirement for Person {person} with no projected household funding gap through FY{end}. "
                            f"I checked ages {ages.start} to {age} in order, keeping Super start ages and other inputs fixed. "
                            "This uses fixed returns. Test the chosen age with Monte Carlo to see how it holds up across markets.",
                            f"人物 {person} 最早通过试算的年龄是 {age} 岁（FY{year}）。到 FY{end} 为止，家庭预测没有资金缺口。"
                            f"我从 {ages.start} 岁开始逐年试算，保留原 Super 起领年龄和其他输入。"
                            "这轮使用固定回报。可把选中的年龄再用蒙特卡洛检验在不同市场下的表现。",
                        )
                        if prior_gap is not None:
                            reply += "\n\n" + t(f"Retiring at age {age - 1} first fell short in FY{prior_gap}.",
                                                 f"若再提早一年、在 {age - 1} 岁退休，首个资金缺口出现在 FY{prior_gap}。")
                        break
                    prior_gap = gap
                else:
                    reply = t(
                        f"Every tested retirement age from {ages.start} to {ages.stop - 1} left a household funding gap by FY{end}. "
                        "This checks the current budget and fixed-return assumptions.",
                        f"从 {ages.start} 到 {ages.stop - 1} 岁逐年试算，每个退休年龄都在 FY{end} 或之前出现了家庭资金缺口。"
                        "这是按当前预算和固定回报得出的。",
                    )
            else:
                base = float(projection.iloc[-1]["total_wealth"])
                base_gap = first_unfunded_year(nominal_projection)
                def gap_label(gap):
                    return f"FY{gap}" if gap is not None else t("none through projection", "预测期内无缺口")
                labels = (t("Retirement change only", "只改退休时间"), t("Spending change only", "只改支出"),
                          t("Both changes together", "两项一起改"))
                single = []
                for changes in components:
                    adjusted = {**inputs, **changes}
                    path = run_deterministic_what_if_cached(adjusted)
                    display = convert_det_df_for_value_mode(path, adjusted, value_mode)
                    single.append((float(display.iloc[-1]["total_wealth"]) - base, first_unfunded_year(path)))
                totals = [*single, (combined["wealth"] - base, combined["adjusted_gap"])]
                lines = [t(f"Each test starts from the same plan. Its first funding gap is {gap_label(base_gap)}.",
                           f"各项试算从同一基准方案开始。基准方案的首个资金缺口：{gap_label(base_gap)}。")]
                for label, (change, gap) in zip(labels, totals):
                    amount = result_chat.render_chat_reference("final_wealth", change, is_cn())
                    lines.append(label + "\n" + t(f"Ending wealth change {amount} · First gap {gap_label(gap)}",
                                                  f"期末财富变化 {amount} · 首个缺口 {gap_label(gap)}"))
                if abs(single[0][0]) != abs(single[1][0]):
                    label = labels[0 if abs(single[0][0]) > abs(single[1][0]) else 1]
                    lines.append(t(f"“{label}” moved ending wealth more in this test.",
                                   f"按期末财富变化看，「{label}」的影响幅度较大。"))
                lines.append(t("The changes can interact. Use the combined result for their joint effect.",
                               "两项改动放在一起可能相互影响。联合影响以组合试算为准。"))
                reply = "\n\n".join(lines)
    except (ArithmeticError, ValueError):
        reply = t("The analysis could not be calculated under these inputs.", "当前输入下无法完成此项试算。")
    chat.pop("analysis_preview")
    append_chat_turn(chat, go, reply, None, None, None)
    st.rerun()


def render_result_chat_body(chat, selected_title, scope, *, projection, nominal_projection, baseline,
                            inputs, percentiles, success_rate, results_stale, what_if=None,
                            nominal_baseline=None, baseline_success_rate=None, baseline_inputs=None, baseline_percentiles=None,
                            simulation_outcomes=None, failure_curve=None, first_market_gaps=None, seed=None):
    questions = {
        "overview": t("Review the household and all three charts", "整体解读家庭财务和三张主图"),
        "cashflow": t("Why did cash flow change?", "现金流为什么变动？"),
        "shortfall": t("When is the first funding shortfall?", "首个资金缺口在哪一年？"),
        "comparison": t("How does this compare with the client base scenario?", "这个情景和客户基础情景差多少？"),
    }
    sources = {
        "overview": t("Sources: Deterministic projection, annual cash flow and Monte Carlo",
                      "来源：确定性预测、年度现金流和蒙特卡洛"),
        "strategy": t("Sources: Deterministic projection, annual cash flow and Monte Carlo",
                      "来源：确定性预测、年度现金流和蒙特卡洛"),
        "cashflow": t("Source: Annual cash-flow detail", "来源：年度现金流明细"),
        "shortfall": t("Source: Unfunded shortfall in the deterministic projection", "来源：确定性预测的未覆盖资金缺口"),
        "comparison": t("Source: Deterministic wealth comparison", "来源：确定性财富比较"),
        "wealth": t("Source: Deterministic total wealth", "来源：确定性预测总财富"),
        "percentiles": t("Source: Monte Carlo percentile paths", "来源：蒙特卡洛百分位路径"),
        "year_summary": t("Sources: Monte Carlo percentile paths and annual cash flow", "来源：蒙特卡洛百分位路径与年度现金流"),
        "plan_comparison": t("Source: Deterministic plan comparison chart", "来源：确定性规划比较图"),
    }
    finish_chat_request(chat, sources)
    api_key, openai_model = result_chat.openai_chat_settings()
    enabled = False
    natural_dialogue = False
    authorized = st.session_state.get("result_chat_ai_session_authorized", False)
    if api_key and authorized and st.session_state.get("result_chat_ai_consent", True):
        mode_label = (t("Natural dialogue", "自然对话") if st.session_state.get("result_chat_dialogue_consent", True)
                      else t("AI explanations", "AI 解读"))
    else:
        mode_label = t("Local", "本地")
    value_label = t("Present value", "现值") if scope[2] == "Present Value" else t("Future value", "终值")
    settings_label = t("Settings", "设置")
    with st.container(key="chat_context", gap="xxsmall"):
        with st.expander(f"{settings_label} · {value_label} · {mode_label}"):
            st.text(t(f"Results: {selected_title}", f"当前结果：{selected_title}"))
            usage_slot = st.empty()
            result_value_caption(scope[2])
            st.caption(t("Chat rounds most dollar amounts to A$1,000. Exact amounts are available on request.",
                         "聊天金额通常取整到千澳元。需要时可以询问确切金额。"))
            if api_key:
                enabled = st.checkbox(t(
                    "Allow sending the relevant figures to OpenAI for an AI explanation",
                    "允许将相关模型数值发送给 OpenAI 生成解读",
                ), value=st.session_state.get("result_chat_ai_consent", True), key="result_chat_allow_ai",
                    on_change=remember_result_chat_consent)
                st.caption(t(
                    "With AI explanations alone, OpenAI receives relevant figures and standard field labels.",
                    "仅开启 AI 解读时，OpenAI 只会收到相关数值和标准字段标签。",
                ))
                if enabled:
                    natural_dialogue = st.checkbox(t(
                        "Allow natural dialogue with OpenAI", "允许与 OpenAI 进行自然对话",
                    ), value=st.session_state.get("result_chat_dialogue_consent", True), key="result_chat_allow_dialogue",
                        on_change=remember_result_dialogue_consent)
                    st.caption(t(
                        "Natural dialogue sends your question, up to three recent turns and relevant figures to OpenAI. Names matching the model's name fields are replaced with person labels. Avoid entering other personal identifiers.",
                        "自然对话会向 OpenAI 发送本次提问、最多三轮近期自然对话及相关模型数值。与姓名栏相符的姓名会替换为人物编号。请避免输入其他个人身份信息。",
                    ))
            else:
                st.caption(t("Local model explanations are available. AI is not configured.",
                             "可使用本地模型解读。AI 服务尚未配置。"))

    if enabled and not authorized and not results_stale:
        st.button(
            t("Enable AI", "启用 AI"), key="result_chat_enable_ai", type="secondary",
            on_click=st.session_state.update, args=({"result_chat_ai_session_authorized": True},),
        )
        st.caption(
            t("Sends this question, up to three recent dialogue turns and relevant result figures to OpenAI.",
              "会向 OpenAI 发送本次提问、最多三轮近期对话及相关结果。")
            if natural_dialogue else
            t("Sends only relevant model figures and standard labels to OpenAI.",
              "只向 OpenAI 发送相关模型数值和标准字段标签。")
        )
    enabled = enabled and authorized
    natural_dialogue = natural_dialogue and authorized
    def available_retry():
        retry = chat.get("retry_request")
        if (retry is not None and enabled and not results_stale and not chat.get("pending_answer")
                and (retry["dialogue"] is not None) == natural_dialogue
                and retry["options"]["value_mode"] == scope[2]
                and st.session_state.get("result_chat_request_count", 0) < result_chat.MAX_AI_REQUESTS):
            return retry
        return None

    if chat.pop("retry_clicked", False) and (retry := available_retry()):
        del chat["retry_request"]
        start_pending_chat_request(chat, api_key, openai_model, retry)
        finish_chat_request(chat, sources, wait=True)

    transcript = st.container(key="chat_thread", height=360, border=False, gap="small", autoscroll=True)
    with transcript:
        if results_stale:
            st.info(t("Run the simulation again to ask about your latest inputs.", "请重新运行模拟，再询问更新后的结果。"))
            return
        question = None
        topic = None
        focused_result = None
        focus = chat.get("focus")
        if focus:
            focus_label, focus_topic, focus_year = focus
            name = t(*focus_label)
            context_label = name if focus_year is None else f"{name} · FY{focus_year}"
            st.caption(t(f"Looking at {context_label}", f"正在看：{context_label}"))
            if st.button(t("Clear focus", "取消当前主题"), key="result_chat_clear_focus", type="tertiary"):
                chat.pop("focus", None)
                st.rerun()
            if focus_topic == "report":
                report_sections = {
                    "overview": t("First page: retirement outlook", "首页 · 退休展望"),
                    "shortfall": t("Funding gaps", "资金缺口"),
                }
                focus_topic = st.selectbox(t("Report topic", "报告主题"), tuple(report_sections),
                                           format_func=report_sections.__getitem__, key="result_chat_report_topic")
                context_label = report_sections[focus_topic]
            if st.button(t("Explain this section", "解读当前内容"), key="result_chat_explain_focus", width="stretch",
                         disabled=bool(chat.get("pending_answer"))):
                question = t(f"Explain {context_label}.", f"请解读{context_label}。")
                topic, focused_result = focus_topic, (focus_topic, focus_year)
        else:
            with st.container(key="chat_prompts", gap="xxsmall"):
                for code, label in questions.items():
                    if st.button(label, key=f"result_chat_{code}", width="stretch", disabled=bool(chat.get("pending_answer"))):
                        question, topic = label, code
    with st.container(key="chat_composer"):
        submitted = st.chat_input(t("Ask a question…", "输入问题或财年"), key="result_chat_input", max_chars=1200,
                                  disabled=bool(chat.get("pending_answer")), on_submit=queue_chat_question, args=(chat,))
        typed = None if chat.get("pending_answer") else chat.get("queued_question") or submitted
    with transcript:
        plain_language = False
        term = None
        percentile_term = None
        percentile_value = None
        percentile_pair = None
        local_year_summary = False
        comparison_start = None
        worked_prompt = typed or ""
        if typed:
            question = typed
            percentile_term = result_chat.percentile_definition(typed)
            topic, year = result_chat.parse_question(typed, focus_topic if focus else chat["topic"])
            if result_chat.asks_about_retirement_market_preparation(typed):
                topic = "strategy"
            plain_language = result_chat.requests_plain_language(typed)
            relative_offset = result_chat.relative_year_offset(typed)
            prior_topic, prior_year = chat["topic"], chat.get("fact_year")
            pair = result_chat.cashflow_year_pair(typed, focus_topic if focus else prior_topic)
            if pair:
                comparison_start, year = pair
                topic, focused_result = "cashflow", ("cashflow", year)
            elif topic in ("percentiles", "year_summary") and year is not None:
                focused_result = (topic, year)
                markers = result_chat.percentile_markers(typed)
                if topic == "percentiles":
                    percentile_pair = result_chat.equal_percentile_question(typed)
                if not re.search(r"\bwhy\b|为什么|为何|原因|怎么变", typed, re.IGNORECASE):
                    local_year_summary = topic == "year_summary"
                    if topic == "percentiles" and len(markers) == 1:
                        percentile_value = next(iter(markers))
            elif topic == "comparison":
                focused_result = (topic, year)
            elif topic == "wealth":
                focused_result = (topic, year)
            elif (relative_offset is not None and year is None and prior_topic and prior_year is not None
                    and topic in (None, prior_topic)):
                topic, year = prior_topic, prior_year + relative_offset
                focused_result = (topic, year)
            elif focus and (topic is None or topic == focus_topic) and result_chat.uses_focused_result(typed):
                topic, year = focus_topic, year if year is not None else focus_year
                focused_result = (topic, year)
            if topic is None:
                term = result_chat.local_term_explanation(typed)
                if plain_language and term is None and chat["topic"]:
                    topic, year = chat["topic"], chat.get("fact_year")
            if result_chat.requests_worked_examples(typed):
                worked_topics = result_chat.worked_example_topics(typed)
                if not worked_topics and not result_chat.SUPER_TAX_QUESTION.search(typed) and chat["turns"]:
                    prior_prompt = chat["turns"][-1][0]
                    if result_chat.worked_example_topics(prior_prompt) or chat["topic"] in ("overview", "strategy", "cashflow", "shortfall"):
                        worked_prompt = prior_prompt + "\n" + typed
                        topic = topic or chat["topic"]
                        year = year or chat.get("fact_year")
                if topic is None and (result_chat.worked_example_topics(worked_prompt) or result_chat.SUPER_TAX_QUESTION.search(worked_prompt)):
                    topic = "strategy"
                if topic in ("cashflow", "shortfall", "strategy", "overview") and focused_result is None:
                    focused_result = (topic, year)
        else:
            year = focused_result[1] if focused_result else None

        if question:
            chat.pop("retry_request", None)
            ui_language = st.session_state.ui_language
            selected_chat_person = chat.get("person")
            pending_answer = None
            worked_examples = ""
            worked_example_facts = {}
            reply = t("Try one of the questions above, or ask about cash flow for a specific financial year.",
                      "请选择上方的问题，或询问某个财年的现金流变化。")
            ai = source = notice = None
            resolved_topic = topic
            out_of_scope = t("I can explain the displayed model results and their terms. Ask about a chart or a financial year.",
                             "我可以解读当前显示的模型结果和相关术语。你可以问我某张图或某个财年的结果。")

            def read_result(required_topic, required_year):
                if required_topic == "plan_comparison":
                    if what_if is None:
                        return None, "no_result"
                    start, end = int(projection["financial_year_end"].iloc[0]), int(projection["financial_year_end"].iloc[-1])
                    year = end if required_year is None else required_year
                    base = projection.loc[projection["financial_year_end"].eq(year), "total_wealth"]
                    adjusted = what_if["det_df"]
                    selected = adjusted.loc[adjusted["financial_year_end"].eq(year), "total_wealth"]
                    if base.empty or selected.empty:
                        return {"start_year": start, "end_year": end}, "outside_projection"
                    base_amount, adjusted_amount = float(base.iloc[0]), float(selected.iloc[0])
                    facts = {"year": year, "base": base_amount, "selected": adjusted_amount,
                             "change": adjusted_amount - base_amount, "wealth_comparison": adjusted_amount - base_amount,
                             "adjustments": [label for label, _, _ in what_if["changes"]]}
                    prior = adjusted.loc[adjusted["financial_year_end"].eq(year - 1), "total_wealth"]
                    if not prior.empty:
                        facts.update(prior_year=year - 1, adjusted_year_change=adjusted_amount - float(prior.iloc[0]))
                    return facts, None
                baseline_breakdown = None
                if required_topic == "comparison" and required_year is not None and baseline is not None and baseline_inputs is not None:
                    baseline_breakdown = build_cashflow_breakdown(
                        baseline, {**baseline_inputs, "ui_language": ui_language},
                    )
                facts, issue = result_chat.result_facts(
                    required_topic, required_year, projection=projection, nominal_projection=nominal_projection,
                    baseline=baseline, inputs=inputs, percentiles=percentiles, success_rate=success_rate,
                    breakdown=build_cashflow_breakdown(projection, {**inputs, "ui_language": ui_language}),
                    comparison_start=comparison_start if required_topic == "cashflow" else None,
                    nominal_baseline=nominal_baseline, baseline_success_rate=baseline_success_rate,
                    baseline_breakdown=baseline_breakdown,
                    baseline_percentiles=baseline_percentiles,
                )
                if facts is not None and issue is None:
                    facts.update(worked_example_facts)
                    if required_topic == "comparison":
                        facts["wealth_comparison"] = facts["change"]
                if facts is not None and required_topic in ("overview", "strategy"):
                    facts.update(result_chat.market_funding_timing(failure_curve, facts["retirement_year"]))
                    requested_person = result_chat.question_person(question, inputs)
                    if requested_person is None and re.search(r"\b(?:he|she|his|her)\b|他|她", question, re.IGNORECASE):
                        requested_person = selected_chat_person
                    if requested_person in (1, 2):
                        facts.update(result_chat.selected_person_overview_facts(projection, inputs, requested_person))
                return facts, issue

            private_request = bool(result_chat.PRIVATE_REQUEST.search(question))
            exact_followup = None
            if typed and not private_request and chat["turns"]:
                position = len(chat["turns"]) - 1
                index, previous_facts = chat.get("last_worked_facts", (-1, {}))
                if index == position:
                    exact_followup = result_chat.exact_worked_followup(question, previous_facts, chat["turns"][position][0], is_cn())
            access_question = question
            scenario_request = None
            scenario_follow_up = None
            tested = chat.get("tested_scenarios", [])
            position = len(chat["turns"]) - 1
            purchase_trials = None
            precise_purchase = False
            purchase_cash_preference = purchase_exact_preference = False
            if typed and not private_request:
                asked_at, pending_years, pending_cash, pending_exact = chat.pop("pending_purchase_dates", (-1, (), False, False))
                purchase_trials = result_chat.select_purchase_trials(question, tested)
                if purchase_trials is None and asked_at == position:
                    purchase_trials = result_chat.select_purchase_trials(question, tested, pending_years)
                    if purchase_trials is not None:
                        purchase_cash_preference, purchase_exact_preference = pending_cash, pending_exact
                last_comparison_at, last_pair = chat.get("last_purchase_pair", (-1, ()))
                precise_purchase = (
                    purchase_trials is None and last_comparison_at == position
                    and result_chat.purchase_precision_followup(question)
                )
                if precise_purchase:
                    purchase_trials = last_pair, (), None
            compare_tests = purchase_trials is not None or bool(typed and not private_request and len(tested) >= 2 and re.search(
                r"两(?:次|个).{0,6}试算|两个(?:时点|时间|财年|日期)|两种(?:时点|时间)|这两个.{0,10}(?:更|哪)|这两种.{0,10}(?:更|哪)|"
                r"对比.{0,4}这两次|\b(?:two|both|last two) (?:tests|what.ifs|trial dates)\b",
                question, re.IGNORECASE,
            ))
            personal_metric = None
            personal_year = year
            explicit_person = None
            inactive_person = False
            retirement_scan = False
            budget_scan = False
            budget_revision = None
            market_scan = False
            scan_target = None
            scan_end_age = None
            scan_stress_test = None
            component_analysis = bool(typed and not private_request and result_chat.asks_for_scenario_components(question))
            simulated_risk = bool(typed and not private_request and simulation_outcomes is not None
                                  and result_chat.asks_about_simulated_risk(question))
            previous_comparison = (
                result_chat.select_tested_scenario(question, chat.get("tested_scenarios", []))
                if not private_request else None
            )
            market_gap_question = typed and not private_request and result_chat.asks_for_simulated_gap_details(question)
            compared_risk = previous_comparison if simulated_risk or market_gap_question else None
            if (simulated_risk or market_gap_question) and compared_risk is None and chat.get("last_scenario_comparison") and not re.search(
                r"原方案|基准|原来|原本|当前方案|本方案|\b(?:base|original|before the change|current plan|displayed plan)\b",
                question, re.IGNORECASE,
            ) and re.search(r"那|调整[后过]|试算|这个|\b(?:adjusted|what about|this|that|those|after)\b",
                            question, re.IGNORECASE):
                compared_risk = chat["last_scenario_comparison"]
            periodic_saving = result_chat.periodic_savings_annual(question) if typed and not private_request else None
            fire_estimate = part_time_budget = working_super = None
            if typed and not private_request:
                working_super = result_chat.local_working_super_answer(
                    question, recent=chat.pop("working_super_topic", False), recent_age=chat.pop("working_super_age", None),
                )
                fire_estimate = result_chat.fire_withdrawal_estimate(question, chat.pop("fire_estimate_basis", None))
                part_time_budget = result_chat.part_time_budget_question(
                    question, chat.pop("part_time_pay", None), awaiting_pay=chat.pop("awaiting_part_time_pay", False),
                )
            if not private_request and typed:
                person = result_chat.question_person(question, inputs)
                explicit_person = person
                inactive_person = inputs.get("household_mode") == "One Person" and person == 2
                market_scan, scan_target = result_chat.retirement_scan_target(question)
                if chat.get("last_market_search_kind") == "budget" and not result_chat.asks_for_retirement_scan(question):
                    budget_revision = result_chat.retirement_budget_revision(question, chat.get("last_retirement_budget_search"))
                    if budget_revision is not None:
                        scan_target = budget_revision[0]
                budget_scan = result_chat.asks_for_retirement_budget(question) or bool(
                    chat.get("pending_retirement_budget") and result_chat.is_bare_retirement_threshold(question)
                ) or budget_revision is not None
                scan_end_age = result_chat.retirement_scan_end_age(question)
                revised = None if budget_scan else result_chat.retirement_scan_revision(question, chat.get("last_retirement_market_search"))
                if revised and person in (None, revised[0]):
                    person, scan_target, scan_end_age = revised
                    explicit_person = person
                    market_scan = True
                else:
                    revised = None
                if scan_target is None and (tested_age := chat.get("retirement_scan_result")) and person in (None, tested_age[0]):
                    if result_chat.asks_to_stress_test_retirement_age(question):
                        scan_stress_test = tested_age
                retirement_scan = not scan_stress_test and (revised is not None or result_chat.asks_for_retirement_scan(question))
                if not (retirement_scan or scan_stress_test or budget_scan) and (pending_scan := chat.get("pending_retirement_scan")):
                    pending_market, pending_target, *pending_bounds = pending_scan
                    pending_end_age = pending_bounds[0] if pending_bounds else None
                    if person is not None and re.fullmatch(r"\s*(?:person\s*[12]|人物\s*[12一二]|[12]|双方|both)[。？.!?\s]*",
                                                          question, re.IGNORECASE):
                        retirement_scan, market_scan, scan_target = True, pending_market, pending_target
                        scan_end_age = pending_end_age
                    elif pending_market and scan_target is not None and result_chat.is_bare_retirement_threshold(question):
                        retirement_scan = True
                        scan_end_age = pending_end_age
                if person is not None and not (inputs.get("household_mode") == "One Person" and person != 1):
                    chat["person"] = person
                    selected_chat_person = person
                personal_metric = result_chat.person_financial_metric(question)
                if not personal_metric and (prior_person := chat.get("personal_result")) and len(question) <= 60:
                    if re.search(r"^(?:那|如果是|what about|how about|and)", question, re.IGNORECASE):
                        if person is not None or (prior_person[0] != "retirement_timing" and
                                                  (relative_offset is not None or year is not None)):
                            personal_metric = prior_person[0]
                            personal_year = year if year is not None else prior_person[1] + (relative_offset or 0)
                if not (retirement_scan or component_analysis or scan_stress_test or budget_scan or compare_tests
                        or periodic_saving or fire_estimate or part_time_budget or working_super):
                    pending_scenario = chat.get("pending_scenario")
                    recent_preview = chat.get("scenario_preview") or chat.get("last_scenario_preview")
                    scenario_request = result_chat.revise_chat_expense(question, recent_preview[1] if recent_preview else None)
                    if scenario_request is None:
                        last_purchase = next((record["preview"][1] for record in reversed(chat.get("tested_scenarios", []))
                                              if record.get("preview") and record["preview"][1][0] == "expense"), None)
                        scenario_request = result_chat.revise_chat_expense(question, last_purchase, explicit_purchase_only=True)
                    if scenario_request is None:
                        scenario_request = result_chat.question_what_if(question, pending_scenario)
                    if (scenario_request and scenario_request[0] in ("expense", "amount")
                            and "fire" in result_chat.retirement_strategy_topics(question)
                            and not re.search(r"一次性|\bone.off\b|\bFY\s*\d{4}", question, re.IGNORECASE)):
                        scenario_request = None
                    if scenario_request is None and pending_scenario and pending_scenario[0] in ("age", "shift", "combined"):
                        if person is not None and len(question) <= 45 and not re.search(r"\?|？", question):
                            scenario_request = pending_scenario
                if not scenario_request and chat.get("education_topic") == "super_access":
                    if result_chat.super_access_follow_up(question):
                        contextual_question = "Super withdrawal " + question
                        access_question = ("DASP" if "dasp" in result_chat.super_access_reference_keys(contextual_question)
                                           else contextual_question)
                if not scenario_request and chat.get("last_scenario_comparison") and re.search(
                    r"^\s*(?:(?:那|所以|这|那么).{0,12}(?:够不够|够花|影响|为什么|什么意思|还够|就够了|够了吗|够了么|稳妥|差多少|缺多少|解决了)|"
                    r"够不够|够了吗|够了么|会影响|为什么|什么意思|差多少|缺多少|"
                    r"(?:so |and )?(?:why|how (?:big|much) (?:was|is) (?:the|that) (?:gap|shortfall)|"
                    r"what does (?:that|this) mean|would (?:that|this) |is (?:that|this|it) enough|does (?:that|this) solve))",
                    question, re.IGNORECASE,
                ) and not re.search(r"\bFY\s*\d{4}|图表|\bchart\b", question, re.IGNORECASE):
                    scenario_follow_up = chat["last_scenario_comparison"]
                if previous_comparison and not (scenario_request or compare_tests or retirement_scan or budget_scan or component_analysis):
                    scenario_follow_up = previous_comparison
            direct_answer = None
            strategy_references = ()
            funding_source = None
            if typed and not private_request:
                prior_liquid = chat.pop("liquid_balance_context", None)
                peak_funding = chat.pop("peak_asset_draw_funding", None)
                pending_shock = chat.pop("dated_liquid_equity_shock", None)
                pending_shock_date = chat.pop("pending_liquid_shock_date", None)
            if typed and not (private_request or inactive_person or scenario_request or compare_tests):
                liquid_query = result_chat.liquid_assets_question(question)
                equity_shock = result_chat.liquid_equity_shock(
                    question, waiting=pending_shock is not None, has_balance=prior_liquid is not None,
                )
                revised_liquid_date = None
                if not (liquid_query or equity_shock) and (prior_liquid or pending_shock_date):
                    revised_liquid_date = result_chat.revise_liquid_balance_timing(
                        question, prior_liquid[0] if prior_liquid and not pending_shock_date else None,
                        allow_bare=pending_shock_date is not None,
                    )
                if revised_liquid_date:
                    if pending_shock_date or pending_shock:
                        equity_shock = ("date", None, None)
                    else:
                        liquid_query = revised_liquid_date
                revalue_last = not liquid_query and not equity_shock and prior_liquid and result_chat.refers_to_last_liquid_amount(question)
                if revalue_last:
                    before_drop = re.search(r"跌前|下跌前|冲击前|原余额|原来的余额|before the (?:fall|drop)|original balance",
                                            question, re.IGNORECASE)
                    if pending_shock and not before_drop:
                        equity_shock = ("revalue", None, None)
                    else:
                        liquid_query = prior_liquid[0]
                purchase_funding_question = result_chat.asks_about_funding_source(question)
                funding_record = previous_comparison or scenario_follow_up
                pending = chat.get("scenario_preview")
                pending_purchase = pending[1] if pending and pending[1][0] == "expense" else None
                if purchase_funding_question and pending_purchase and (year is None or year == pending_purchase[2]):
                    target = pending_purchase[2]
                    direct_answer = t(f"The FY{target} purchase is still a preview. Run that comparison to see where the money would come from.",
                                      f"FY{target} 的支出还在预览。运行这次比较后，就能看出当年要从哪里拿钱。")
                elif purchase_funding_question and funding_record and funding_record.get("purchase_funding"):
                    direct_answer = chat_purchase_funding(funding_record["purchase_funding"])
                elif liquid_query:
                    liquid_mode = prior_liquid[1] if revised_liquid_date else scope[2]
                    if result_chat.asks_for_today_value(question):
                        liquid_mode = "Present Value"
                    elif result_chat.asks_for_future_value(question):
                        liquid_mode = "Future Value"
                    direct_answer, balances, date = chat_liquid_assets_reading(
                        nominal_projection, inputs, liquid_query, liquid_mode,
                    )
                    if balances is not None:
                        chat["liquid_balance_context"] = (date, liquid_mode)
                        funding_source = t("Source: Annual asset and cash balances", "来源：年度资产和现金余额")
                elif equity_shock:
                    kind, percent, weight = equity_shock
                    if kind == "date":
                        if pending_shock_date:
                            drop, weight, mode = pending_shock_date
                        else:
                            old_context, drop, weight = pending_shock
                            mode = old_context[1]
                        context = (revised_liquid_date, mode)
                    elif kind in ("weight", "revalue"):
                        context, drop, weight = pending_shock
                        if kind == "weight":
                            weight = percent
                    else:
                        drop = percent
                        requested_time = result_chat.liquid_balance_timing(question)
                        continuing = pending_shock and result_chat.refers_to_previous_equity_shock(question)
                        inherited_mode = pending_shock[0][1] if continuing else scope[2]
                        context = (requested_time, inherited_mode) if requested_time else prior_liquid
                        context = context or (("opening", None), scope[2])
                        if weight is None and pending_shock and (continuing or pending_shock[0][0] == context[0]):
                            weight = pending_shock[2]
                    query, mode = context
                    if result_chat.asks_for_today_value(question):
                        mode = "Present Value"
                    elif result_chat.asks_for_future_value(question):
                        mode = "Future Value"
                    direct_answer, balances, date = chat_liquid_assets_reading(nominal_projection, inputs, query, mode)
                    if balances is None and (query[0] == "ambiguous" or query[1] is not None):
                        chat["pending_liquid_shock_date"] = (drop, weight, mode)
                    if balances is not None:
                        direct_answer = chat_liquid_equity_reading(balances, drop, weight)
                        chat["liquid_balance_context"] = (date, mode)
                        if 0 <= drop <= 100 and balances[1] >= 0.005:
                            chat["dated_liquid_equity_shock"] = ((date, mode), drop, weight)
                        if 0 <= drop <= 100 and (weight is None or 0 <= weight <= 100):
                            funding_source = t("Source: Model balance at the stated date and assumed share-price change",
                                               "来源：所述时点的模型余额和假设的股价变动")
                elif not (compare_tests or scenario_follow_up or previous_comparison or simulated_risk) and (
                    (peak_need := result_chat.asks_peak_funding_need(question)) or result_chat.asks_peak_asset_draw(question)
                ):
                    peak_mode = "Present Value" if result_chat.asks_for_today_value(question) else scope[2]
                    peak_frame = projection if peak_mode == scope[2] else convert_det_df_for_value_mode(nominal_projection, inputs, peak_mode)
                    direct_answer, trace = chat_peak_asset_draw(peak_frame, inputs, question, peak_mode, funding_need=peak_need)
                    if trace is not None:
                        chat["peak_asset_draw_funding"] = trace
                    funding_source = t("Source: Annual model withdrawals and investment property sales",
                                       "来源：年度提款及投资物业出售明细")
                elif peak_funding and result_chat.refers_to_peak_draw_funding(question) and year is None and not scenario_follow_up:
                    fy, sources = peak_funding
                    funding = chat_funding_sources_text(sources)
                    if funding:
                        direct_answer = t(f"In FY{fy}, the recorded sources are {funding}.", f"FY{fy} 预计用到这些资金：{funding}。")
                    else:
                        direct_answer = t(f"The projection records no asset withdrawals or investment property sales in FY{fy}.",
                                          f"FY{fy} 没有预测中的资产提款或投资物业出售。")
                    if funding and sources["property"] < 0.005:
                        direct_answer += " " + t("The plan shows no investment property sale in that year.",
                                                 "那年没有靠卖投资物业来付账。")
                    chat["peak_asset_draw_funding"] = peak_funding
                    funding_source = t("Source: Annual model withdrawals and investment property sales",
                                       "来源：年度提款及投资物业出售明细")
                elif result_chat.asks_about_home_sale(question):
                    direct_answer = chat_home_sale_reading(projection, nominal_projection)
                elif result_chat.asks_for_cash_runway(question):
                    direct_answer = chat_cash_runway_reading(nominal_projection)
                elif periodic_saving:
                    amount, periods = periodic_saving
                    annual = result_chat.chat_amount(float(amount * periods), is_cn(), exact=True)
                    per = result_chat.chat_amount(float(amount), is_cn(), exact=True)
                    frequency = t("week", "周") if periods == 52 else t("month", "月")
                    direct_answer = t(f"Cutting spending by {per} a {frequency} leaves {annual} over in one year ({periods} payments avoided), before any interest or investment returns.",
                                      f"每{frequency}少花 {per}，一年能留出 {annual}。按一年 {periods} 次算，先不计利息或投资收益。")
                elif result_chat.asks_monthly_budget_change(question):
                    direct_answer = chat_monthly_budget_change(nominal_projection, inputs)
                elif result_chat.asks_monthly_surplus(question):
                    direct_answer = chat_monthly_surplus(nominal_projection, inputs)
                elif result_chat.asks_about_wealth_purchasing_power(question):
                    direct_answer = chat_wealth_purchasing_power(nominal_projection, inputs, scope[2])
                elif fire_estimate and not (retirement_scan or budget_scan):
                    rates, amount, from_capital = fire_estimate
                    if amount is None:
                        amount = chat_retirement_spending_today(nominal_projection, inputs)[0]
                    direct_answer = chat_fire_withdrawal_reading(amount, rates, from_capital)
                    if rates:
                        chat["fire_estimate_basis"] = (amount, from_capital)
                        strategy_references = ("fire", "access")
                elif part_time_budget and not (retirement_scan or budget_scan):
                    kind, annual_pay = part_time_budget
                    direct_answer = chat_part_time_budget_reading(nominal_projection, inputs, kind, annual_pay)
                    if kind == "need_net_pay":
                        chat["awaiting_part_time_pay"] = True
                    elif annual_pay is not None:
                        chat["part_time_pay"] = annual_pay
                elif result_chat.asks_current_plan_fire_check(question) and not (retirement_scan or budget_scan):
                    direct_answer = chat_fire_check(nominal_projection, inputs)
                    chat["fire_estimate_basis"] = (chat_retirement_spending_today(nominal_projection, inputs)[0], False)
                    strategy_references = ("fire", "access")
                elif working_super and not (retirement_scan or budget_scan):
                    direct_answer = t(*working_super[:2])
                    strategy_references = working_super[2]
                    chat["working_super_topic"] = True
                    chat["working_super_age"] = working_super[3]
                elif result_chat.asks_for_bridge_cash(question):
                    direct_answer = chat_bridge_reading(projection, nominal_projection)
                    funding_source = sources["cashflow"]
                elif market_gap_question:
                    if compared_risk is not None and compared_risk.get("adjusted_gap_facts") is None:
                        direct_answer = t(
                            "Run that trial with Monte Carlo to see when its bills first go unpaid and by how much.",
                            "请给刚才的试算加入蒙特卡洛，就能看到最早哪年付不起账单、当年还差多少钱。",
                        )
                        if preview := compared_risk.get("preview"):
                            chat["scenario_preview"] = preview
                    else:
                        facts = compared_risk["adjusted_gap_facts"] if compared_risk is not None else simulated_gap_facts(
                            failure_curve, first_market_gaps, nominal_projection, inputs, scope[2],
                        )
                        direct_answer = chat_simulated_gap_reading(facts)
                        if compared_risk is not None:
                            label = t("Adjusted trial", "调整后试算")
                            if compared_risk["changed"] == ("large_expenses",):
                                purchase_year, cost = dict(compared_risk["identity"])["large_expenses"]
                                amount = result_chat.chat_amount(cost, is_cn(), exact=True)
                                label = t(f"FY{purchase_year} trial · {amount} one-off expense",
                                          f"FY{purchase_year} 试算 · 一次性支出 {amount}")
                            direct_answer = label + "\n\n" + direct_answer
                        funding_source = t("Source: First unpaid bills in the Monte Carlo paths", "来源：蒙特卡洛各次模拟的首笔未付账单")
                elif result_chat.asks_about_plan_bills(question):
                    gap = first_unfunded_year(nominal_projection)
                    direct_answer = t("By this forecast, yes: the plan pays all projected bills.",
                                      "按年度预测，退休开支能付清。") if gap is None else t(
                        f"The plan first leaves some bills unpaid in FY{gap}.", f"这份方案在 FY{gap} 首次出现付不起的账单。")
                    if simulation_outcomes:
                        paid, total = simulation_outcomes[:2]
                        if paid < total:
                            direct_answer += " " + t(
                                f"The main risk is weaker markets: {total - paid} of {total} simulated paths had at least one year with unpaid bills.",
                                f"最该留意的是市场表现较差时：{total} 次模拟中，有 {total - paid} 次至少一年付不起账单。",
                            )
                elif (contribution_amount := result_chat.requested_super_contribution(question)) is not None:
                    worked_examples, worked_example_facts = chat_worked_examples(
                        question, inputs, nominal_projection, projection, scope[2],
                        contribution_person=selected_chat_person,
                    )
                    if worked_example_facts.get("example_super_amount") is None:
                        exact = result_chat.chat_amount(contribution_amount, is_cn(), exact=True)
                        direct_answer = t(f"The model does not show room for that full {exact} deductible contribution in the first year for the requested person or household. A smaller contribution can be tested.",
                                          f"按首年资料，这笔 {exact} 个人可扣税供款超出模型可试算的空间，或该情景没有足够资料。可以再试较小的金额。")
                    else:
                        number = worked_example_facts["example_super_person"]
                        year = worked_example_facts["example_super_year"]
                        contribution = result_chat.chat_amount(worked_example_facts["example_super_amount"], is_cn(), exact=True)
                        impact = []
                        for key, en, zh in (("combined_tax_change", "total tax", "个人税和 Super 税合计"),
                                            ("available_assets_change", "money outside Super", "年底手边可动用的钱")):
                            change = worked_example_facts[f"example_super_{key}"]
                            amount = result_chat.chat_amount(abs(change), is_cn())
                            impact.append(t(f"{en} {'falls' if change < 0 else 'rises'} by {amount}",
                                            f"{zh}{'少' if change < 0 else '多'}{amount}") if abs(change) >= 0.005 else t(
                                f"{en} stays the same", f"{zh}没有变化"))
                        direct_answer = t(
                            f"If Person {number} adds {contribution} in FY{year} and can claim the deduction, {impact[0]} and {impact[1]}.",
                            f"如果人物 {number} 在 FY{year} 多缴 {contribution} 并可申报扣税，{impact[0]}，{impact[1]}。",
                        )
                        if re.search(r"近期|两年|用到|手上|手里|near.term|need .{0,16}(?:soon|cash)", question, re.IGNORECASE):
                            direct_answer += " " + t(
                                "If you may need the cash within two years, decide how much to keep available for those bills before weighing the tax saving.",
                                "如果这两年可能要用这笔钱，先看要留多少才能付近期账单，再决定这笔省税值不值得。",
                            )
            access_answer = result_chat.local_super_access_answer(access_question) if not (
                private_request or inactive_person or scenario_request or direct_answer or compare_tests
            ) else None
            if typed and not (private_request or inactive_person or scenario_request or direct_answer or access_answer
                              or retirement_scan or budget_scan or component_analysis or compare_tests):
                education = result_chat.local_retirement_strategy_answer(
                    question, couple=inputs.get("household_mode") != "One Person",
                )
                if education:
                    direct_answer = t(*education[:2])
                    strategy_references = education[2]
            if typed and not (private_request or inactive_person):
                chat.pop("analysis_preview", None)
                chat.pop("pending_retirement_scan", None)
                chat.pop("pending_retirement_budget", None)
                if not (scenario_follow_up or compared_risk):
                    chat.pop("last_scenario_comparison", None)
                if not scenario_request:
                    chat.pop("pending_scenario", None)
                    if not (scenario_follow_up or compared_risk):
                        chat.pop("last_scenario_preview", None)
                if access_answer:
                    chat["education_topic"] = "super_access"
                else:
                    chat.pop("education_topic", None)
                if not personal_metric or scenario_request:
                    chat.pop("personal_result", None)
            if private_request:
                reply = out_of_scope
            elif inactive_person:
                reply = t("Person 2 is not included in the displayed plan.", "当前显示的是单人方案，没有纳入人物 2。")
                topic = None
                comparison_start = None
            elif direct_answer:
                reply = direct_answer
                if funding_source:
                    source = funding_source
                topic = comparison_start = None
            elif exact_followup and not scenario_request:
                reply = exact_followup
                topic = comparison_start = None
            elif budget_scan:
                chat.pop("scenario_preview", None)
                topic = comparison_start = None
                budget_variant = result_chat.question_what_if(question)
                if budget_variant and budget_variant[0] in ("age", "shift", "combined"):
                    reply = t("This budget search holds retirement ages fixed. Select a plan with the retirement ages you want to test, then ask for a budget search.",
                              "预算搜索会保持退休年龄不变。请先选中采用目标退休年龄的方案，再查询预算上限。")
                elif seed is None:
                    reply = t("Monte Carlo cannot be rerun because this result has no saved random seed.",
                              "这份结果没有保存随机种子，无法重新运行蒙特卡洛。")
                elif household_retirement_offset(inputs) >= inputs["projection_years"]:
                    reply = t("This projection ends before the retirement budget takes effect.",
                              "这次预测在退休预算生效之前就结束了，无法试算退休预算。")
                elif scan_target is None or not 0 < scan_target <= 100:
                    chat["pending_retirement_budget"] = True
                    reply = t("What share of simulations should cover every planned bill? Enter one target above 0% and up to 100%.",
                              "希望多少比例的模拟能付清所有预计开支？请输入一个大于 0%、不超过 100% 的门槛。")
                elif budget_revision is not None and budget_revision[1] is None:
                    reply = t("Use a positive whole-dollar step that produces between 2 and 41 budgets in the tested range.",
                              "请输入正整数澳元步长，并让试算范围内有 2 至 41 个档位。")
                else:
                    if budget_revision is None:
                        grid = result_chat.retirement_budget_grid(inputs["retirement_spending"])
                        budget_revision = (scan_target, grid, grid)
                    chat["analysis_preview"] = ("retirement_budget", budget_revision)
                    reply = t("I can test budgets from highest to lowest and stop at the first that meets the target. Review the range and confirm.",
                              "我可以从最高预算往下逐档试算，找到第一档达到门槛的预算。请核对范围后确认。")
            elif scan_stress_test:
                person, age, year = scan_stress_test
                chat.pop("scenario_preview", None)
                topic = comparison_start = None
                if market_result := chat.get("retirement_scan_market_outcome"):
                    passed, total = market_result
                    rate = f"{passed / total:.2%}"
                    reply = t(
                        f"We already tested age {age} (FY{year}) for Person {person}: {passed:,} of {total:,} runs ({rate}) covered all planned bills. Actual markets can differ.",
                        f"刚才已经模拟过人物 {person} 在 {age} 岁（FY{year}）退休。{total:,} 次中有 {passed:,} 次（{rate}）付清了所有预计开支。实际市场可能不同。",
                    )
                elif age == inputs[f"person{person}_retirement_age"] and simulation_outcomes:
                    passed, total = simulation_outcomes[:2]
                    rate = f"{passed / total:.2%}"
                    reply = t(
                        f"The displayed plan already uses age {age} (FY{year}) for Person {person}. In its existing Monte Carlo results, "
                        f"{passed:,} of {total:,} runs ({rate}) covered all planned bills.",
                        f"当前方案里人物 {person} 本来就是 {age} 岁（FY{year}）退休。已有的蒙特卡洛结果显示，"
                        f"{total:,} 次模拟中有 {passed:,} 次（{rate}）付清了所有预计开支。",
                    )
                else:
                    request = ("age", age, None)
                    changes, problem = result_chat.build_chat_what_if(inputs, request, person)
                    if problem or seed is None:
                        reply = t("A Monte Carlo comparison is unavailable for that age in this plan.",
                                  "当前方案无法对这个年龄进行蒙特卡洛比较。")
                    else:
                        chat["scenario_preview"] = (changes, request)
                        reply = t(
                            f"I'll use the age we found for Person {person}: {age} (FY{year}). Confirm with Run with Monte Carlo below.",
                            f"我会沿用刚才算出的人物 {person} 退休年龄：{age} 岁（FY{year}）。请在下方选择「运行比较并加入蒙特卡洛」。",
                        )
            elif retirement_scan or component_analysis:
                chat.pop("scenario_preview", None)
                topic = comparison_start = None
                if retirement_scan:
                    person = explicit_person if explicit_person is not None else chat.get("person")
                    if person is None and inputs.get("household_mode") == "One Person":
                        person = 1
                    if person not in (1, 2):
                        chat["pending_retirement_scan"] = (market_scan, scan_target, scan_end_age)
                        reply = t("Whose retirement year should I test? Reply Person 1 or Person 2.",
                                  "要逐年试算谁的退休时间？请回复人物 1 或人物 2。")
                    elif not result_chat.retirement_scan_ages(inputs, person, scan_end_age):
                        if scan_end_age is not None:
                            current = int(inputs[f"person{person}_current_age"])
                            last = min(MAX_MODEL_AGE, current + int(inputs["projection_years"]) - 1)
                            reply = t(f"Choose a search ceiling from age {current} to {last} for this projection.",
                                      f"请把年龄上限设在当前预测可覆盖的范围内：{current} 至 {last} 岁。")
                        else:
                            reply = t("There are no ages to test through the planned retirement age in this projection.",
                                      "从当前年龄到方案中的目标退休年龄，这个预测期内没有可试算的年份。")
                    elif market_scan:
                        if seed is None:
                            reply = t("Monte Carlo cannot be rerun because this result has no saved random seed.",
                                      "这份结果没有保存随机种子，无法重新运行蒙特卡洛。")
                        elif scan_target is None or not 0 < scan_target <= 100:
                            chat["pending_retirement_scan"] = (True, None, scan_end_age)
                            reply = t("What percentage of simulated paths should cover every planned bill? Enter a single target above 0% and up to 100%.",
                                      "希望多少比例的模拟路径能付清所有预计开支？请输入一个大于 0%、不超过 100% 的门槛。")
                        else:
                            chat["analysis_preview"] = ("retirement_market", (person, scan_target, scan_end_age))
                            reply = t("I can test retirement ages in order until one reaches that target. Review the range and confirm.",
                                      "我可以从最早的年龄开始逐年试算，找到第一个达到门槛的年龄。请核对范围后确认。")
                    else:
                        chat["analysis_preview"] = ("retirement", (person, scan_end_age))
                        reply = t("I can test each earlier retirement year for a household funding gap. Review the range, then confirm.",
                                  "我可以逐年检查提早退休后家庭是否会出现资金缺口。请核对范围后确认。")
                else:
                    for record in reversed(chat.get("tested_scenarios", [])):
                        if components := result_chat.scenario_component_changes(record["identity"], inputs):
                            chat["analysis_preview"] = ("components", (record, components))
                            break
                    reply = t("I can rerun both changes separately and compare their effects. Confirm below.",
                              "我可以把两项改动拆开试算，再比较各自的影响。请在下方确认。") if chat.get("analysis_preview") else t(
                        "Run a combined retirement and spending scenario first. I can then test each of its changes separately.",
                        "请先运行一组包含退休和支出调整的试算，之后我可以拆开比较每项改动。",
                    )
            elif scenario_request:
                changes, problem = result_chat.build_chat_what_if(
                    inputs, scenario_request, explicit_person if explicit_person is not None else chat.get("person"),
                )
                chat.pop("scenario_preview", None)
                chat.pop("pending_scenario", None)
                if problem in ("person", "year", "spending_stage"):
                    chat["pending_scenario"] = scenario_request
                elif problem == "horizon":
                    if scenario_request[0] == "combined":
                        chat["pending_scenario"] = ("combined", scenario_request[1], ("expense", scenario_request[2][1], None))
                    else:
                        chat["pending_scenario"] = ("expense", scenario_request[1], None)
                if problem:
                    first = inputs["start_financial_year"]
                    last = first + inputs["projection_years"] - 1
                    messages = {
                        "person": ("Whose retirement should I move? Reply Person 1, Person 2, or Both.",
                                   "要调整谁的退休时间？请回复人物 1、人物 2 或双方。"),
                        "year": ("Which financial year should I use? Reply with the year, for example FY2030.",
                                 "这笔支出放在哪个财年？请回复财年，例如 FY2030。"),
                        "spending_stage": ("Is that an annual change before retirement or in retirement?",
                                           "这是要调整退休前的年支出，还是退休后的年支出？"),
                        "annual_amount": ("The resulting annual budget must be at least zero and use a valid AUD amount.",
                                          "调整后的每年支出不能为负数，请填写有效的澳元金额。"),
                        "inactive_spending": ("The displayed projection does not include that spending phase.",
                                              "当前预测期没有覆盖这个支出阶段。"),
                        "amount": ("Enter a positive AUD amount with no more than two decimal places.",
                                   "请输入正数澳元金额，小数最多两位。"),
                        "currency": ("Enter the amount in Australian dollars for this model.",
                                     "请用澳元金额进行试算。"),
                        "multiple_years": ("Choose one financial year for this comparison.",
                                           "请为这次试算指定一个财年。"),
                        "one_change": ("Pick one change to compare at a time.",
                                       "请指定一项调整，先比较它单独带来的影响。"),
                        "horizon": (f"Choose a financial year from FY{first} to FY{last}.",
                                    f"请指定 FY{first} 至 FY{last} 之间的一个财年。"),
                        "inactive": ("This person is outside the current household. Choose an active person.",
                                     "当前家庭情景中没有这位人物。请选择已启用的人物。"),
                        "age": ("For this comparison, choose a retirement age at or above their current age and within the model's allowed range. Keep the actual retirement date for someone already retired.",
                                "请把试算退休年龄设在当前年龄或其后，并符合模型年龄范围。已退休的人物请保留实际退休年龄。"),
                        "unchanged": ("The displayed plan already uses that value.",
                                      "当前方案已经使用这个数值。"),
                    }
                    if problem == "year" and scenario_request[0] == "expense" and result_chat.purchase_delay_phrase(question):
                        price = result_chat.chat_amount(scenario_request[1], is_cn(), exact=True)
                        reply = t(
                            f"If the price stays at {price}, waiting keeps that cash available for longer. Paying it "
                            "around retirement could leave less cash for regular bills or mean selling investments earlier. "
                            "I'd compare what you have left for bills after buying in each year. Which financial year would "
                            "you buy in if you don't wait?",
                            f"先看付完这笔钱后，手里还剩多少可以应付日常账单。如果价格仍是 {price}，晚一点买，"
                            "这笔钱就能在手上多留一段时间。退休前后如果工资减少，早买可能需要提前卖投资来补现金。"
                            "原本打算在哪个财年买？可以从那个财年开始试算。",
                        )
                    else:
                        reply = t(*messages[problem])
                else:
                    chat["scenario_preview"] = (changes, scenario_request)
                    reply = t("I prepared a preview. Review the changes and confirm when you want me to compare the plans.",
                              "我已生成预览。请核对调整内容，确认后我会比较两种方案。")
                topic = None
                comparison_start = None
            elif access_answer:
                en, zh, _ = access_answer
                reply = t(en, zh)
                topic = None
                comparison_start = None
                number = chat.get("person", 1 if inputs.get("household_mode") == "One Person" else None)
                if number in (1, 2) and not (number == 2 and inputs.get("household_mode") == "One Person"):
                    pension_age = inputs.get(f"person{number}_pension_start_age")
                    if pension_age and inputs.get("module_pension_enabled", True) and "access" in access_answer[2]:
                        reply += "\n\n" + t(
                            f"In the displayed plan, Person {number}'s Super pension is set to start at age {pension_age}. This is a model assumption.",
                            f"当前方案把人物 {number} 的 Super 养老金开始年龄设为 {pension_age} 岁。这是模型假设。",
                        )
            elif compare_tests:
                choices, requested_years, issue = purchase_trials if purchase_trials is not None else (tested[-2:], (), None)
                cash_first = precise_purchase or purchase_cash_preference or result_chat.asks_about_funding_source(question) or bool(re.search(
                    r"手边|手头|手里|现金|存款|(?:cash|money) on hand|accessible cash", question, re.IGNORECASE,
                ))
                exact_cash = precise_purchase or purchase_exact_preference or result_chat.requests_exact_chat_amounts(question)
                if requested_years and len(requested_years) != 2:
                    reply = t("Which two financial years would you like to compare?", "你想比较哪两个财年？")
                elif isinstance(issue, dict):
                    chat["pending_purchase_dates"] = (len(chat["turns"]), requested_years, cash_first, exact_cash)
                    amounts = " · ".join(f"FY{year} (" + " / ".join(
                        result_chat.chat_amount(cost, is_cn(), exact=True) for cost in costs
                    ) + ")" for year, costs in issue.items())
                    reply = t(f"I found several purchase amounts for {amounts}. Which purchase amount should I use for both dates?",
                              f"这些财年试过不同金额：{amounts}。两个日期要用同一笔多少金额来比较？")
                elif issue:
                    reply = t("Which single Australian-dollar purchase amount should I use for both dates?",
                              "两个日期要用同一笔多少澳元来比较？")
                elif len(choices) < 2:
                    found_years = {dict(plan["identity"])["large_expenses"][0] for plan in choices}
                    missing = " / ".join(f"FY{year}" for year in requested_years if year not in found_years)
                    if missing and len(choices) == 1 and asked_at == position and pending_years == requested_years:
                        cost = result_chat.chat_amount(dict(choices[0]["identity"])["large_expenses"][1], is_cn(), exact=True)
                        reply = t(f"I still need a confirmed purchase test at {cost} for {missing}.",
                                  f"还缺一笔 {missing} 花 {cost} 的已确认试算。")
                        chat["pending_purchase_dates"] = (len(chat["turns"]), requested_years, cash_first, exact_cash)
                    elif missing:
                        reply = t(f"I don't have a confirmed purchase test for {missing}. Run it first so I can compare the dates.",
                                  f"我还没有 {missing} 的已确认购买试算。先运行这笔试算，就能比较两个日期。")
                    else:
                        reply = t(
                            "I need confirmed purchase tests for two different financial years. Tell me when you would buy and what it would cost.",
                            "需要两个不同财年的已确认购买试算。可以先告诉我计划在哪个财年买、要花多少钱。",
                        )
                else:
                    purchase_keys = [dict(plan["identity"]).get("large_expenses") for plan in choices]
                    if (purchase_trials is not None and all(purchase_keys)
                            and purchase_keys[0][1] == purchase_keys[1][1]):
                        chat["last_purchase_pair"] = (len(chat["turns"]), choices)
                    reply = chat_compare_tested_plans(
                        *choices, cash_first=cash_first, exact_cash=exact_cash, include_purchase_funding=not precise_purchase,
                    )
                topic = None
                comparison_start = None
            elif scenario_follow_up and not simulated_risk:
                base_gap, adjusted_gap = scenario_follow_up["base_gap"], scenario_follow_up["adjusted_gap"]
                if adjusted_gap is None:
                    gap = t("In this test, the adjusted plan covered projected bills through the end of the projection.",
                            "这次试算里，调整后的方案在预测期内能付清预计开支。")
                elif base_gap is None:
                    gap = t(f"The adjusted plan introduces a funding gap in FY{adjusted_gap}. Projected bills exceed available funds in that year.",
                            f"调整后的方案在 FY{adjusted_gap} 首次出现资金缺口，当年的可用资金不足以支付预计开支。")
                elif adjusted_gap < base_gap:
                    gap = t(f"The change brings a funding gap forward to FY{adjusted_gap}. Projected bills exceed available funds in that year.",
                            f"调整后在 FY{adjusted_gap} 就出现资金缺口，当年的可用资金不足以支付预计开支。")
                else:
                    gap = t(f"The adjusted plan still shows a funding gap, first in FY{adjusted_gap}.",
                            f"调整后的方案仍会出现资金缺口，首次出现在 FY{adjusted_gap}。")
                effect = ("An extra bill uses money that could otherwise stay invested."
                          if "large_expenses" in scenario_follow_up["changed"] else
                          "Changing when work stops can change how long wages come in and when savings need to pay the bills.")
                effect_cn = ("这笔额外支出会用掉原本可以继续投资的钱。"
                             if "large_expenses" in scenario_follow_up["changed"] else
                             "退休时间改变后，工资能持续多久、什么时候需要动用储蓄付账，都可能跟着变。")
                if any(key in result_chat.ANNUAL_SPENDING_LABELS for key in scenario_follow_up["changed"]):
                    effect = "This changes the budget each applicable year, so the effect can build up over time."
                    effect_cn = "这项变化会影响该阶段每一年的预算，长期下来影响可能累积。"
                outcome = scenario_follow_up["adjusted_outcomes"]
                if outcome is None:
                    caveat = t(
                        "This was a fixed-return comparison. Monte Carlo can show how the plan holds up in weaker markets.",
                        "这次比较采用固定回报。要看市场表现较差时是否还能应付开支，可以选择「运行比较并加入蒙特卡洛」。",
                    )
                else:
                    paid, count = outcome[:2]
                    rate = result_chat.chat_rate(paid / count)
                    if paid == 0:
                        caveat = t("Every simulation of the adjusted plan had a funding gap at some point.",
                                   "这次调整后的每条市场模拟路径都至少出现过一次资金缺口。")
                    else:
                        caveat = t(f"In the market simulations, {rate} of the adjusted runs covered the projected bills throughout.",
                                   f"市场模拟中，调整后有 {rate} 的路径能一直支付预计开支。")
                reply = gap + "\n\n" + t(effect, effect_cn) + " " + caveat
                if previous_comparison:
                    reply = scenario_follow_up["label"] + "\n\n" + reply
                if scenario_follow_up.get("cashflow") and re.search(
                    r"现金流|少多少|差多少|cash[ -]?flow|how much", question, re.IGNORECASE,
                ):
                    reply += "\n\n" + scenario_follow_up["cashflow"]
                if adjusted_gap is None and (funding := scenario_follow_up.get("funding_at_checkpoint")) and funding[1] < -0.005:
                    at, amount = funding
                    need = result_chat.render_chat_reference("example_budget_cash_change", -amount, is_cn())
                    reply += "\n\n" + t(
                        f"In FY{at}, income still leaves {need} to find from existing assets or property sale proceeds.",
                        f"FY{at} 的收入付完预计开支还差 {need}，这部分仍需要动用资产或依靠物业出售净款。",
                    )
                if scenario_follow_up["gap_details"]:
                    reply += "\n\n" + scenario_follow_up["gap_details"] + " " + t(
                        "Money left at the end of the projection does not pay a bill due in this earlier year.",
                        "预测期末剩的钱无法用来支付这个较早财年的账单。",
                    )
                if scenario_follow_up["cash"]:
                    reply += "\n\n" + scenario_follow_up["cash"]
                topic = None
                comparison_start = None
            elif simulated_risk and compared_risk and compared_risk["adjusted_outcomes"] is None:
                reply = t(
                    "The last comparison used fixed returns. To estimate this adjustment's success rate, run the same change with Monte Carlo.",
                    "上一次试算用了固定回报。要看同一项调整的模拟成功率，需要用「运行比较并加入蒙特卡洛」再试一次。",
                )
                if preview := compared_risk.get("preview") or chat.get("last_scenario_preview"):
                    chat["scenario_preview"] = preview
                topic = None
                comparison_start = None
            elif simulated_risk:
                outcomes = compared_risk["adjusted_outcomes"] if compared_risk else simulation_outcomes
                passed, total, lowest_final, p10_final = outcomes
                rate = result_chat.chat_rate(passed / total)
                lowest = result_chat.render_chat_reference("final_wealth", lowest_final, is_cn())
                p10 = result_chat.render_chat_reference("final_p10", p10_final, is_cn())
                reply = t(
                    f"The simulated success rate of {rate} cannot guarantee the outcome. "
                    f"{passed:,} out of {total:,} simulated runs covered the planned bills every year. "
                    f"{total-passed:,} had at least one year with bills left unpaid.\n\n"
                    f"The lowest ending wealth observed was {lowest}. P10 ending wealth was {p10}, "
                    "a lower-end reference point. An ending balance alone cannot tell you whether a bill went unpaid earlier.",
                    f"模拟成功率 {rate} 无法保证实际结果。{total:,} 次模拟中，有 {passed:,} 次每年都能付清预计开支，"
                    f"有 {total-passed:,} 次至少一年出现资金缺口。\n\n"
                    f"模拟中观察到的最低期末财富是 {lowest}。P10 期末财富是 {p10}，代表较不利情况下的参考水平。"
                    "期末剩多少钱，无法单独说明中途有没有付不起的账单。",
                )
                if compared_risk:
                    reply = t("For the adjusted scenario\n", "以下是调整后情景的模拟结果\n") + reply
                source = t("Source: Monte Carlo simulation outcomes and percentile paths",
                           "来源：蒙特卡洛各次模拟结果及百分位路径")
                topic = None
                comparison_start = None
            elif personal_metric:
                first = int(projection["financial_year_end"].iloc[0])
                last = int(projection["financial_year_end"].iloc[-1])
                personal_year = first if personal_year is None else personal_year
                active = (1,) if inputs.get("household_mode") == "One Person" else (1, 2)
                person = chat.get("person", active[0] if len(active) == 1 else None)
                if person is None and personal_metric == "retirement_timing":
                    person = "both"
                if person is None:
                    reply = t("Whose figures should I use? Ask for Person 1, Person 2 or both.",
                              "你想看谁的数据？可以指定人物 1、人物 2，或两人各自的数据。")
                elif (people := active if person == "both" else (person,)) and any(n not in active for n in people):
                    reply = t("This person is not included in the displayed plan.", "当前显示的方案没有纳入这位人物。")
                elif not first <= personal_year <= last:
                    reply = t(f"Choose a year between FY{first} and FY{last}.", f"请输入 FY{first} 至 FY{last} 之间的财年。")
                elif personal_metric == "retirement_timing":
                    reply = chat_retirement_timing(inputs, people, first, last)
                    source = t("Source: Retirement targets in the displayed plan", "来源：当前方案的退休目标")
                else:
                    row = projection.loc[projection["financial_year_end"].eq(personal_year)].iloc[0]
                    labels = {
                        "employer_super": ("Employer Super contributions", "雇主 Super 供款", ("person{n}_sg_contribution",)),
                        "deductible_super": ("Deductible personal Super contributions", "个人可扣税 Super 供款",
                                             ("person{n}_personal_deductible_contribution",)),
                        "super_balance": ("Year-end Super balance", "年末 Super 总余额",
                                          ("ending_person{n}_accum_super_balance", "ending_person{n}_pension_super_balance")),
                        "gross_salary": ("Employment income before tax", "税前工作收入", ("person{n}_gross_income",)),
                    }
                    en, zh, columns = labels[personal_metric]
                    lines = [f"FY{personal_year} · {t(en, zh)}"]
                    for number in people:
                        keys = tuple(column.format(n=number) for column in columns)
                        if all(key in row for key in keys):
                            value = result_chat.render_chat_reference("final_wealth", float(row[list(keys)].sum()), is_cn())
                            lines.append(t(f"Person {number} · {value}", f"人物 {number} · {value}"))
                    reply = "\n".join(lines) if len(lines) > 1 else t(
                        "This item is unavailable in the displayed projection.", "当前显示的预测没有这项数据。",
                    )
                    source = t("Source: Deterministic projection", "来源：确定性预测")
                chat["personal_result"] = (personal_metric, personal_year)
                topic = None
                comparison_start = None
            elif percentile_term:
                reply = t(*percentile_term)
            elif term:
                reply = t(*term)
            elif plain_language and not topic:
                reply = t("Which result should I explain more simply? You can name a chart or financial year.",
                          "你想让我把哪个结果说得更简单？可以告诉我图表名称或财年。")
            reason = None
            if (comparison_start is not None or (topic in ("percentiles", "year_summary") and year is not None)) and not private_request:
                start, end = int(projection["financial_year_end"].iloc[0]), int(projection["financial_year_end"].iloc[-1])
                if not start <= year <= end or (comparison_start is not None and not start <= comparison_start <= end):
                    reason = "outside_projection"
                    reply = chat_model_reading("cashflow", {"start_year": start, "end_year": end}, reason)
            if topic == "comparison" and year is not None and baseline is not None and not private_request:
                shared = projection["financial_year_end"]
                shared = shared[shared.isin(baseline["financial_year_end"])]
                if shared.empty:
                    reason, reply = "no_shared_years", chat_model_reading("comparison", None, "no_shared_years")
                elif not shared.eq(year).any():
                    reason = "not_shared_year"
                    reply = chat_model_reading("comparison", {"start_year": int(shared.min()), "end_year": int(shared.max())}, reason)
            if (percentile_value or percentile_pair) and not (private_request or inactive_person or scenario_request or retirement_scan or budget_scan
                                                               or scan_stress_test or component_analysis) and reason is None:
                facts, reason = read_result("percentiles", year)
                reply = chat_model_reading("percentiles", facts, reason)
                if reason is None:
                    if percentile_pair:
                        first, second = percentile_pair
                        first_label, second_label = first.upper(), second.upper()
                        first_amount = result_chat.chat_amount(facts[first], is_cn())
                        second_amount = result_chat.chat_amount(facts[second], is_cn())
                        relation = result_chat.percentile_pair_relation(facts[first], facts[second])
                        if relation == "equal":
                            headline = t(f"FY{year} · {first_label} and {second_label} are both {first_amount}.",
                                         f"FY{year} 的 {first_label} 和 {second_label} 都是 {first_amount}。")
                        elif relation == "rounds_same":
                            headline = t(f"FY{year} · {first_label} and {second_label} both display as {first_amount} after rounding. The underlying balances differ.",
                                         f"FY{year} 的 {first_label} 和 {second_label} 取整后都显示为 {first_amount}，原始金额有差别。")
                        else:
                            headline = t(f"FY{year} · {first_label} is {first_amount} and {second_label} is {second_amount}.",
                                         f"FY{year} 的 {first_label} 为 {first_amount}，{second_label} 为 {second_amount}。")
                        reply = headline + "\n\n" + t(
                            "These are two places in the same year's list of simulated wealth outcomes. They can be close even when bills go unpaid or other simulations have very different balances. Look at funding gaps to see whether the plan paid its bills.",
                            "这两个数字是同一年模拟财富从低到高排列后，两个位置对应的金额。即使它们接近，仍可能有账单付不起，也可能有其他模拟结果差得很远。想知道账单能不能付清，请看资金缺口。",
                        )
                    else:
                        amount = result_chat.chat_amount(facts[percentile_value], is_cn())
                        marker = percentile_value.upper()
                        reply = t(f"FY{year} · {marker} is {amount}.", f"FY{year} 的 {marker} 为 {amount}。") + "\n\n"
                        reply += t(*result_chat.percentile_definition(question, marker=percentile_value))
                        if percentile_value != "p10":
                            reply += "\n\n" + t(
                                "This figure describes wealth in that year. Check the funding-gap results to see whether the plan covers bills along the way.",
                                "这个数字反映该财年的模拟财富。想知道一路上能不能付清账单，请另外看资金缺口。",
                            )
                    chat["topic"], chat["fact_year"] = "percentiles", year
                    source = sources["percentiles"]
            if (topic and not private_request and not (percentile_term or percentile_value or percentile_pair) and reason is None
                    and (not natural_dialogue or local_year_summary)):
                facts, reason = read_result(topic, year)
                reply = chat_model_reading(topic, facts, reason)
                if reason is None:
                    chat["topic"] = topic
                    chat["fact_year"] = facts["year"]
                    source = sources[topic]
            if (not (private_request or inactive_person or scenario_request or budget_scan or retirement_scan or access_answer
                     or scan_stress_test or simulated_risk or scenario_follow_up or compare_tests)
                    and reason is None and topic and result_chat.requests_worked_examples(question)):
                try:
                    worked_examples, worked_example_facts = chat_worked_examples(
                        worked_prompt or question, inputs, nominal_projection, projection, scope[2],
                        broad=bool(re.search(r"整体|财务现状|household.{0,16}review|review.{0,16}household",
                                                                   worked_prompt or question, re.IGNORECASE)),
                        requested_year=year,
                    )
                    if not natural_dialogue and facts is not None:
                        facts.update(worked_example_facts)
                except (ArithmeticError, KeyError, ValueError):
                    logging.getLogger("result_chat").warning("Could not calculate the requested worked examples")
            if worked_example_facts:
                chat["last_worked_facts"] = (len(chat["turns"]), worked_example_facts)
            if (enabled and not private_request and not (inactive_person or scenario_request or retirement_scan or budget_scan or scan_stress_test or component_analysis or access_answer or compare_tests or scenario_follow_up or simulated_risk or personal_metric
                                                         or percentile_term or percentile_value or percentile_pair or local_year_summary or exact_followup or direct_answer)
                    and reason is None and (natural_dialogue or topic)):
                count = st.session_state.get("result_chat_request_count", 0)
                if count < result_chat.MAX_AI_REQUESTS:
                    language = "Chinese" if is_cn() else "English"
                    dialogue_question = None
                    if natural_dialogue:
                        if topic:
                            facts, issue = read_result(topic, year)
                            reply = chat_model_reading(topic, facts, issue)
                            if issue is None:
                                source = sources[topic]
                                chat["topic"], chat["fact_year"] = topic, facts["year"]
                        else:
                            reply = ""
                        dialogue_question = result_chat.dialogue_question_without_names(question, inputs)
                        options = dict(
                            question=dialogue_question,
                            language=language, value_mode=scope[2], read_result=read_result,
                            overview=topic == "overview", strategy=topic == "strategy",
                            focused_result=focused_result, selected_person=selected_chat_person,
                        )
                    else:
                        options = dict(
                            topic=topic, facts=facts, language=language, value_mode=scope[2], plain_language=plain_language,
                            chart_review=topic == "overview" and result_chat.requests_chart_review(question),
                            super_tax=bool(result_chat.SUPER_TAX_QUESTION.search(question)),
                            public_references=result_chat.public_reference_keys(question, topic),
                        )
                    request = {"options": options, "index": len(chat["turns"]),
                                      "dialogue": dialogue_question, "topic": topic, "out_of_scope": out_of_scope,
                                      "chinese": is_cn()}
                    if worked_examples:
                        chat.setdefault("worked_examples", {})[request["index"]] = worked_examples
                    append_chat_turn(chat, question, reply, source, ai, notice)
                    start_pending_chat_request(chat, api_key, openai_model, request)
                    pending_answer = chat["pending_answer"]
                    chat.pop("queued_question", None)
                else:
                    notice = t("The session AI limit was reached. Model explanations are still available.",
                               "本次会话已达到 AI 使用上限，仍可查看模型解读。")
                if natural_dialogue and not pending_answer and notice and topic:
                    facts, reason = read_result(topic, year)
                    reply = chat_model_reading(topic, facts, reason)
                    if reason is None:
                        source = sources[topic]
                if not pending_answer and notice and source:
                    notice += " " + t("Showing the model figures.", "以下为模型结果。")
            if not pending_answer and not ai and not private_request and topic in ("overview", "strategy"):
                if result_chat.SUPER_TAX_QUESTION.search(question):
                    reply = t(
                        "Super and tax options to compare\n"
                        "Compare putting part of future pay into Super through payroll with paying from savings "
                        "and claiming a deduction if eligible. Regular employer contributions count toward the "
                        "same cap for each person. For a deductible personal payment, give the fund a notice of "
                        "intent and wait for its acknowledgement before claiming. Paying into Super without a "
                        "deduction uses a separate cap and generally will not lower this year's income tax. "
                        "Test deductible personal payments in the contribution schedule. Ask payroll to estimate "
                        "the effect on take-home pay for salary sacrifice. Compare overall tax and cash available "
                        "before Super withdrawals.",
                        "Super 供款和节税可以怎么比较\n"
                        "可以比较两种做法：让雇主把部分税前工资转入 Super，或用手头的钱供款，符合条件时再申报扣税。"
                        "雇主原有供款也计入同一个上限，夫妻各自计算。个人供款要申报扣除，先向 Super 基金提交扣税意向通知，"
                        "收到确认后再申报。税后供款适用另外的上限，通常不会减少当年的所得税。"
                        "可以在供款计划里测试个人可扣税供款，同时请雇主工资部门估算税前转入 Super 后的到手工资。"
                        "比较两者时，把个人所得税和 Super 税一起看，再检查开始从 Super 提款前还留有多少可动用资金。",
                    ) + "\n\n" + reply
                reply += "\n\n" + t(
                    "Scenarios to test\nWould earlier retirement leave a gap before pension cash starts? "
                    "How would changing the mix of super and accessible assets affect that gap? "
                    "How would a property or debt change, lower recurring spending, or a large purchase in a different year affect retirement? "
                    "Run each alternative and compare funding gaps and Monte Carlo outcomes with the base scenario.",
                    "下一步可测试的情景\n提前退休会不会在养老金开始前出现缺口？Super 和可动用资产的比例变化会怎样影响这段过渡期？"
                    "调整物业、债务或日常开支，或把大额支出改到另一个财年，会怎样影响退休？"
                    "分别运行备选情景，再和基础情景比较资金缺口及蒙特卡洛结果。",
                )
            if ai or access_answer or strategy_references:
                references = []
                keys = strategy_references or (access_answer[2] if access_answer else
                                               result_chat.public_reference_keys(question, resolved_topic))
                for key in keys:
                    en, zh, url, _ = result_chat.PUBLIC_RETIREMENT_REFERENCES[key]
                    references.append(f"[{t(en, zh)}]({url})")
                if references:
                    source = " · ".join(references) if source is None else source + "\n\n" + " · ".join(references)
            if pending_answer:
                # Give immediately finished responses a chance to render without a second run.
                finish_chat_request(chat, sources, wait=True)
                if chat.get("pending_answer"):
                    st.rerun()
            else:
                if worked_examples:
                    chat.setdefault("worked_examples", {})[len(chat["turns"])] = worked_examples
                append_chat_turn(chat, question, reply, source, ai, notice)
                chat.pop("queued_question", None)

        for index, (asked, reply, source, ai, notice) in enumerate(chat["turns"]):
            with st.chat_message("user"):
                st.text(asked)
            with st.chat_message("assistant"):
                if earlier_display := earlier_chat_display(chat, index, scope[2]):
                    st.caption(earlier_display)
                if ai:
                    st.caption(t("AI explanation", "AI 解读"))
                    st.markdown(ai.replace("$", r"\$"))
                if notice:
                    st.caption(notice)
                if not ai and reply and result_chat.SUPER_TAX_QUESTION.search(asked) and not result_chat.PRIVATE_REQUEST.search(asked):
                    label = t("ATO Super contribution rules", "ATO Super 供款规则")
                    st.caption(f"[{label}]({result_chat.CONTRIBUTION_CAPS_SOURCE})")
                examples = chat.get("worked_examples", {}).get(index)
                precise_super_request = result_chat.requested_super_contribution(asked) is not None and not ai
                if reply:
                    if ai or (examples and not precise_super_request):
                        with st.expander(t("Model figures and sources", "查看模型数据和来源")):
                            st.text(reply)
                            if source:
                                st.caption(source)
                    else:
                        st.text(reply)
                if source and not (reply and (ai or examples)):
                    st.caption(source)
                if examples:
                    if not ai and not precise_super_request:
                        first_case = next(line for line in examples.splitlines() if line.startswith("- "))
                        st.markdown(first_case[2:].replace("$", r"\$"))
                    with st.expander(t("View worked examples", "查看试算明细")):
                        st.markdown(examples.replace("$", r"\$"))
        if available_retry():
            st.button(t("Retry explanation", "重试解读"), key="result_chat_retry",
                      on_click=chat.update, args=({"retry_clicked": True},))
    if pending := chat.get("pending_answer"):
        poll_chat_request(pending["future"])
    if usage_rows := chat.get("usage"):
        with usage_slot.container():
            for model, input_tokens, output_tokens, cached, calls in reversed(usage_rows):
                st.caption(t(
                    f"{model} · {input_tokens:,} input / {output_tokens:,} output tokens · {cached:,} cached · {calls} calls",
                    f"{model} · 输入 {input_tokens:,} / 输出 {output_tokens:,} token · 缓存 {cached:,} · 调用 {calls} 次",
                ))
    render_chat_scenario_preview(chat, inputs, projection, nominal_projection, scope[2], seed, success_rate)
    render_chat_analysis_preview(chat, inputs, projection, nominal_projection, scope[2], seed, simulation_outcomes)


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
            if client_base is not None:
                shared_wealth = latest_shared_wealth(display_det_df, client_base["det_df"])
                if shared_wealth is not None:
                    shared_year, named_wealth, client_base_wealth = shared_wealth
                    st.markdown(t("**Compared with the client base scenario**", "**与客户基础情景比较**"))
                    name = inputs["report_title"]
                    named_amount = result_aud(named_wealth, 2)
                    base_amount = result_aud(client_base_wealth, 2)
                    difference = result_change(named_wealth - client_base_wealth)
                    st.text(t(
                        f"FY{shared_year} · {name}: {named_amount}\nClient Base Scenario: {base_amount}\nDifference (named minus client base): {difference}",
                        f"FY{shared_year} · {name}：{named_amount}\n客户基础情景：{base_amount}\n差额（命名情景减客户基础情景）：{difference}",
                    ))
                    st.caption(t(
                        "Year-end wealth at the last financial year both scenarios share, before any adjustments made with this chart’s controls.",
                        "采用两种情景最后一个共同财年的期末财富。此处使用已运行的情景数值，未计入此图的临时调整。",
                    ))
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
            st.session_state.pop("result_chat", None)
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
chat_context = None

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
        "nominal_det_df": selected_result["det_df"],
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
    chat_context = {
        "selected_title": f"{scenario_title} · {selected_scenario}" if len(comparison_results) > 1 else scenario_title,
        "scope": (active_name_display, selected_scenario, value_mode,
                  st.session_state.round_result_amounts, st.session_state.ui_language,
                  results_chat_revision(selected_result["inputs"], active_result_bundle["last_run_random_seed"])),
        "projection": display_det_df,
        "nominal_projection": selected_result["det_df"],
        "baseline": None if client_base is None else client_base["det_df"],
        "nominal_baseline": raw_base_det,
        "baseline_success_rate": None if client_base is None else client_base.get("success_rate"),
        "baseline_inputs": None if client_base is None else client_base["inputs"],
        "baseline_percentiles": None if client_base is None else client_base["percentile_df"],
        "inputs": selected_result["inputs"],
        "percentiles": display_percentile_df,
        "success_rate": selected_result["success_rate"],
        "simulation_outcomes": result_chat.simulated_risk_summary(display_summary_df),
        "failure_curve": selected_result.get("failure_prob_df"),
        "first_market_gaps": selected_result.get("first_market_gaps"),
        "seed": active_result_bundle["last_run_random_seed"],
        "results_stale": results_stale,
    }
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
        chat_context["what_if"] = pdf_what_if
        if pdf_what_if is not None:
            render_chat_focus_button(chat_context["scope"], "ask_plan_chart",
                                     ("the plan comparison", "规划比较图"), "plan_comparison", stale=results_stale)

        percentile_fig = create_percentile_paths_chart(display_percentile_df, selected_result["inputs"], t(f"Monte Carlo Percentile Paths - {selected_scenario}", f"蒙特卡洛百分位路径 - {selected_scenario}"))
        percentile_fig.update_layout(xaxis_title=t("Financial Year", "财政年度"), yaxis_title=t("Total Wealth", "总财富"))
        plot_result_chart(percentile_fig, client_base=client_base, comparison_metric="percentile", years=displayed_years,
                          width="stretch", key=chart_key("percentile", selected_scenario, view_mode, "client"))
        render_chat_focus_button(chat_context["scope"], "ask_monte_carlo_chart",
                                 ("the Monte Carlo chart", "蒙特卡洛图"), "percentiles", stale=results_stale)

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
            round_amounts=st.session_state.round_result_amounts,
        )
        plot_result_chart(
            income_cashflow_fig,
            client_base=client_base, comparison_metric="cashflow", years=displayed_years,
            width="stretch",
            key=chart_key("income_spending_cashflow", selected_scenario, view_mode, "client"),
        )
        render_chat_focus_button(chat_context["scope"], "ask_cashflow_chart",
                                 ("the cash flow chart", "现金流图"), "cashflow", stale=results_stale)

        first_gap_year = first_unfunded_year(selected_result["det_df"])
        first_year = int(displayed_years.iloc[0])
        retirement_year = max(first_year, first_year + household_retirement_offset(cashflow_inputs))
        wages = display_det_df.get("household_gross_income")
        last_pay = wages.loc[wages.gt(0.005)].index if wages is not None else []
        stop_year = int(displayed_years.loc[last_pay[-1]]) + 1 if len(last_pay) else None
        shortcuts = {}
        for year_target, label in (
            (retirement_year, t("Retirement budget starts", "开始采用退休预算")),
            (stop_year, t("Wages stop", "工资停止")),
            (first_gap_year, t("First unpaid bills", "首次付不起账单")),
        ):
            if year_target in displayed_years.values:
                shortcuts.setdefault(year_target, []).append(label)
        detail_year_key = f"cashflow_detail_year_{results_chat_revision(cashflow_inputs, chat_context['seed'])}"
        detail_open_key = "cashflow_open_detail"
        if shortcuts:
            for column, (year_target, labels) in zip(st.columns(len(shortcuts)), shortcuts.items()):
                column.button(
                    f"FY{year_target} · {' / '.join(labels)}",
                    key=f"{detail_year_key}_{year_target}", width="stretch",
                    on_click=st.session_state.update,
                    args=({detail_year_key: year_target, detail_open_key: detail_year_key},),
                )
        with st.expander(t("Check cash-flow detail by year", "按财年核对现金流明细"),
                         expanded=st.session_state.get(detail_open_key) == detail_year_key):
            st.markdown(t("**When does the first funding shortfall occur?**", "**首个资金缺口在哪一年？**"))
            if first_gap_year is None:
                st.write(t(
                    f"No unfunded shortfall is shown from FY{int(displayed_years.iloc[0])} to FY{int(displayed_years.iloc[-1])} in the deterministic projection.",
                    f"确定性预测在 FY{int(displayed_years.iloc[0])} 至 FY{int(displayed_years.iloc[-1])} 期间未显示资金缺口。",
                ))
            else:
                gap_idx = display_det_df.index[displayed_years == first_gap_year][0]
                amount = shortfall_amount(display_det_df.at[gap_idx, "unmet_shortfall"])
                st.text(t(
                    f"FY{first_gap_year}: {amount} remains unfunded after available withdrawals in the deterministic projection.",
                    f"FY{first_gap_year}：确定性预测计入可用提款后，仍有 {amount} 未获资金覆盖。",
                ))
            year = st.selectbox(
                t("Financial year ending", "财年结束年份"),
                display_det_df["financial_year_end"].tolist(),
                format_func=lambda value: f"FY{value}", key=detail_year_key,
            )
            render_chat_focus_button(chat_context["scope"], "ask_cashflow_year",
                                     ("this year's cash flow", "本财年现金流"), "cashflow",
                                     year=int(year), stale=results_stale)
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
            has_shortfall = selected_result["det_df"].at[idx, "unmet_shortfall"] >= 0.005
            table_groups.append('<tbody>' + cashflow_row(
                t("Balance after allocations", "配置后余额"), sum(totals.values()), "cashflow-net cashflow-ending",
            ) + cashflow_row(
                t("Unfunded shortfall (model)", "未获资金覆盖的缺口（模型）"),
                shortfall, "cashflow-shortfall" if has_shortfall else "",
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
            if has_shortfall:
                amount = shortfall_amount(shortfall)
                st.markdown(t(f"The model shows {amount} of cash needs still unfunded after available withdrawals.",
                              f"计入可用提款后，模型仍显示有 {amount} 的资金需求未获覆盖。").replace("$", r"\$"))
            year_position = display_det_df.index.get_loc(idx)
            st.markdown(t("**Why did cash flow change?**", "**现金流为什么变动？**"))
            if year_position > 0:
                previous = display_det_df.index[year_position - 1]
                prior_year = display_det_df.at[previous, "financial_year_end"]
                change, drivers = cashflow_year_change(cashflow_breakdown, idx, previous)
                net_change = result_change(change)
                st.text(t(
                    f"FY{prior_year} → FY{year} · Net cash flow before allocation: {net_change}",
                    f"FY{prior_year} → FY{year} · 配置前净现金流变动：{net_change}",
                ))
                if drivers:
                    st.caption(t("Largest contributors to the change", "对变动影响最大的项目"))
                    st.text("\n".join(f"{label} · {result_change(change)}" for label, change in drivers))
            else:
                st.caption(t("This is the first projected year. Select a later year to compare with the previous year.",
                             "这是预测的第一个财年。选择后续财年即可与上一年比较。"))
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
            render_chat_focus_button(chat_context["scope"], "ask_current_report",
                                     ("this report", "这份报告"), "report", stale=results_stale)
            render_pdf_export_controls(
                selected_result={**pdf_selected_result, "what_if": pdf_what_if, "comparison_key": selected_scenario},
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
render_result_chat(chat_context)
