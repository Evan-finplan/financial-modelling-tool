import copy
import math

import pandas as pd

from model import MAX_MODEL_AGE


RETURN_RATE_GROUPS = (
    ("super_income_return_mean", "super_capital_return_mean"),
    ("non_super_income_return_mean", "non_super_capital_return_mean"),
    ("discretionary_trust_income_return_mean", "discretionary_trust_capital_return_mean"),
)


def round_aud_to_ten_thousand(value):
    """Round to the nearest A$10,000, with ties rounded away from zero."""
    rounded = math.floor(abs(value) / 10_000 + 0.5) * 10_000
    return -rounded if value < 0 else rounded


def adjustable_retirement_ages(inputs):
    people = ("person1",) if inputs.get("household_mode") == "One Person" else ("person1", "person2")
    return {
        person: (int(inputs[f"{person}_current_age"]), int(inputs[f"{person}_retirement_age"]))
        for person in people
        if inputs[f"{person}_retirement_age"] >= inputs[f"{person}_current_age"]
    }


def build_deterministic_what_if_inputs(
    base_inputs,
    *,
    retirement_year_shift=0,
    current_spending=None,
    retirement_spending=None,
    investment_return_delta=0.0,
    inflation_rate=None,
):
    """Return an isolated input set for a fast deterministic sensitivity run."""
    adjusted = copy.deepcopy(base_inputs)
    retirement_year_shift = int(retirement_year_shift)

    for person, (current_age, original_retirement_age) in adjustable_retirement_ages(base_inputs).items():
        retirement_key = f"{person}_retirement_age"
        pension_key = f"{person}_pension_start_age"
        original_pension_age = int(base_inputs[pension_key])
        adjusted_retirement_age = min(MAX_MODEL_AGE, max(current_age, original_retirement_age + retirement_year_shift))
        adjusted[retirement_key] = adjusted_retirement_age

        # Preserve an explicitly separate pension start, but keep linked ages linked.
        if original_pension_age == original_retirement_age:
            adjusted[pension_key] = adjusted_retirement_age

    if current_spending is not None:
        adjusted["annual_living_expenses"] = max(float(current_spending), 0.0)

    if retirement_spending is not None:
        adjusted["retirement_spending"] = max(float(retirement_spending), 0.0)

    if inflation_rate is not None:
        adjusted["inflation_rate"] = max(float(inflation_rate), 0.0)

    # The sensitivity control is expressed as a change in the combined real
    # return after inflation. Keep income yield unchanged and apply the exact
    # nominal adjustment to the capital component so each asset class moves by
    # the requested real-return amount only once.
    real_return_delta = float(investment_return_delta)
    inflation = float(adjusted.get("inflation_rate", 0.0))
    nominal_delta = real_return_delta * (1.0 + inflation)
    if nominal_delta:
        for income_field, capital_field in RETURN_RATE_GROUPS:
            if income_field in adjusted and capital_field in adjusted:
                adjusted[capital_field] = max(
                    float(adjusted[capital_field]) + nominal_delta,
                    math.nextafter(-1.0, 0.0),
                )

    return adjusted


def build_deterministic_what_if_frame(
    baseline_df,
    adjusted_df,
    *,
    baseline_label="Base plan",
    adjusted_label="Adjusted plan",
):
    """Create a tidy two-path frame used by the interactive comparison chart."""
    required = {"financial_year_end", "total_wealth"}
    for label, frame in ((baseline_label, baseline_df), (adjusted_label, adjusted_df)):
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"{label} projection is missing: {', '.join(sorted(missing))}")

    frames = []
    for label, frame in ((baseline_label, baseline_df), (adjusted_label, adjusted_df)):
        path = frame[["financial_year_end", "total_wealth"]].copy()
        path["plan"] = label
        frames.append(path)
    return pd.concat(frames, ignore_index=True)


def household_retirement_offset(inputs):
    """Years from projection start to the configured household retirement trigger."""
    p1_offset = int(inputs["person1_retirement_age"]) - int(inputs["person1_current_age"])
    if str(inputs.get("household_mode", "Two People")) == "One Person":
        offset = p1_offset
    else:
        p2_offset = int(inputs["person2_retirement_age"]) - int(inputs["person2_current_age"])
        if str(inputs.get("retirement_spending_trigger", "Both Retired")) == "Either Retired":
            offset = min(p1_offset, p2_offset)
        else:
            offset = max(p1_offset, p2_offset)
    return offset


def percentile_explanation_points(display_percentiles, inputs):
    """Return actual chart rows for retirement and the end of the projection."""
    end = display_percentiles.iloc[-1]
    start_year = int(inputs.get("start_financial_year", display_percentiles["financial_year_end"].iloc[0]))
    target_year = start_year + household_retirement_offset(inputs)
    matches = display_percentiles.loc[display_percentiles["financial_year_end"] == target_year]
    retirement = None if matches.empty else matches.iloc[0]
    return target_year, retirement, end


def results_match_run(current_scenarios, last_scenarios, random_seed, last_seed):
    """Compare the inputs that actually reach each scenario, ignoring UI language."""
    if last_scenarios is None or random_seed != last_seed:
        return False
    def without_language(scenarios):
        return {
            name: {key: value for key, value in inputs.items() if key != "ui_language"}
            for name, inputs in scenarios.items()
        }
    return without_language(current_scenarios) == without_language(last_scenarios)


def cashflow_change_drivers(breakdown, current_index, previous_index):
    """Rank changes in the plotted components by impact on pre-allocation cash flow."""
    changes = []
    for group in ("employment", "investment", "spending", "tax"):
        for label, amounts in breakdown[group]:
            change = float(amounts.loc[current_index] - amounts.loc[previous_index])
            if abs(change) >= 0.005:
                changes.append((label, change))
    return sorted(changes, key=lambda item: abs(item[1]), reverse=True)


def cashflow_year_change(breakdown, current_index, previous_index):
    """Return the change in plotted net cash flow and its largest components."""
    groups = ("employment", "investment", "spending", "tax")
    net_by_year = [
        sum(sum(amounts.loc[idx] for _, amounts in breakdown[group]) for group in groups)
        for idx in (current_index, previous_index)
    ]
    return net_by_year[0] - net_by_year[1], cashflow_change_drivers(breakdown, current_index, previous_index)[:2]


def first_unfunded_year(det_df):
    """Locate the first shortfall reportable to the cent in dollars of that year."""
    if "unmet_shortfall" not in det_df:
        return None
    years = det_df.loc[det_df["unmet_shortfall"] >= 0.005, "financial_year_end"]
    return None if years.empty else int(years.min())


def latest_shared_wealth(selected_df, baseline_df):
    """Compare year-end wealth at the latest financial year in both paths."""
    selected = selected_df.set_index("financial_year_end")["total_wealth"]
    baseline = baseline_df.set_index("financial_year_end")["total_wealth"]
    shared_years = selected.index.intersection(baseline.index)
    if shared_years.empty:
        return None
    year = int(shared_years.max())
    return year, float(selected.at[year]), float(baseline.at[year])


def summarise_deterministic_what_if(baseline_df, adjusted_df, baseline_inputs, adjusted_inputs):
    """Return the small set of client-facing comparison facts shown above the chart."""
    if baseline_df.empty or adjusted_df.empty:
        raise ValueError("Deterministic comparison requires non-empty projections")

    baseline_year, baseline_point, _ = percentile_explanation_points(baseline_df, baseline_inputs)
    adjusted_year, adjusted_point, _ = percentile_explanation_points(adjusted_df, adjusted_inputs)
    baseline_final = float(baseline_df.iloc[-1]["total_wealth"])
    adjusted_final = float(adjusted_df.iloc[-1]["total_wealth"])
    baseline_retirement = None if baseline_point is None else float(baseline_point["total_wealth"])
    adjusted_retirement = None if adjusted_point is None else float(adjusted_point["total_wealth"])

    return {
        "baseline_final_wealth": baseline_final,
        "adjusted_final_wealth": adjusted_final,
        "final_wealth_delta": adjusted_final - baseline_final,
        "baseline_retirement_wealth": baseline_retirement,
        "adjusted_retirement_wealth": adjusted_retirement,
        "retirement_wealth_delta": adjusted_retirement - baseline_retirement
        if adjusted_retirement is not None and baseline_retirement is not None else None,
        "baseline_retirement_year": baseline_year,
        "adjusted_retirement_year": adjusted_year,
    }
