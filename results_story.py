import copy

import pandas as pd


RETURN_RATE_GROUPS = (
    ("super_income_return_mean", "super_capital_return_mean"),
    ("non_super_income_return_mean", "non_super_capital_return_mean"),
    ("discretionary_trust_income_return_mean", "discretionary_trust_capital_return_mean"),
)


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

    people = ["person1"]
    if str(base_inputs.get("household_mode", "Two People")) != "One Person":
        people.append("person2")

    for person in people:
        retirement_key = f"{person}_retirement_age"
        pension_key = f"{person}_pension_start_age"
        original_retirement_age = int(base_inputs[retirement_key])
        original_pension_age = int(base_inputs[pension_key])
        adjusted_retirement_age = max(original_retirement_age + retirement_year_shift, 18)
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
    for income_field, capital_field in RETURN_RATE_GROUPS:
        if income_field in adjusted and capital_field in adjusted:
            adjusted[capital_field] = max(
                float(adjusted[capital_field]) + nominal_delta,
                -0.99,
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


def household_retirement_row(inputs, row_count):
    """Return the projection row where the configured household spending trigger starts."""
    p1_offset = int(inputs["person1_retirement_age"]) - int(inputs["person1_current_age"])
    if str(inputs.get("household_mode", "Two People")) == "One Person":
        offset = p1_offset
    else:
        p2_offset = int(inputs["person2_retirement_age"]) - int(inputs["person2_current_age"])
        if str(inputs.get("retirement_spending_trigger", "Both Retired")) == "Either Retired":
            offset = min(p1_offset, p2_offset)
        else:
            offset = max(p1_offset, p2_offset)
    return min(max(offset, 0), max(int(row_count) - 1, 0))


def summarise_deterministic_what_if(baseline_df, adjusted_df, baseline_inputs, adjusted_inputs):
    """Return the small set of client-facing comparison facts shown above the chart."""
    if baseline_df.empty or adjusted_df.empty:
        raise ValueError("Deterministic comparison requires non-empty projections")

    baseline_retirement_row = household_retirement_row(baseline_inputs, len(baseline_df))
    adjusted_retirement_row = household_retirement_row(adjusted_inputs, len(adjusted_df))
    baseline_final = float(baseline_df.iloc[-1]["total_wealth"])
    adjusted_final = float(adjusted_df.iloc[-1]["total_wealth"])
    baseline_retirement = float(baseline_df.iloc[baseline_retirement_row]["total_wealth"])
    adjusted_retirement = float(adjusted_df.iloc[adjusted_retirement_row]["total_wealth"])

    return {
        "baseline_final_wealth": baseline_final,
        "adjusted_final_wealth": adjusted_final,
        "final_wealth_delta": adjusted_final - baseline_final,
        "baseline_retirement_wealth": baseline_retirement,
        "adjusted_retirement_wealth": adjusted_retirement,
        "retirement_wealth_delta": adjusted_retirement - baseline_retirement,
        "baseline_retirement_year": int(baseline_df.iloc[baseline_retirement_row]["financial_year_end"]),
        "adjusted_retirement_year": int(adjusted_df.iloc[adjusted_retirement_row]["financial_year_end"]),
    }
