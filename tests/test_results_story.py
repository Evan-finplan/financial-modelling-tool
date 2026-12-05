import unittest

import pandas as pd

from results_story import (
    build_deterministic_what_if_frame,
    build_deterministic_what_if_inputs,
    cashflow_change_drivers,
    first_unfunded_year,
    latest_shared_wealth,
    percentile_explanation_points,
    results_match_run,
    summarise_deterministic_what_if,
)


class ResultsStoryTests(unittest.TestCase):
    def test_retirement_card_never_substitutes_projection_boundary(self):
        inputs = dict(self.inputs, household_mode="One Person", start_financial_year=2027)
        frame = pd.DataFrame({"financial_year_end": range(2027, 2032), "total_wealth": range(100, 105)})
        for age, expected_year in ((28, 2059), (70, 2017)):
            with self.subTest(age=age):
                case = dict(inputs, person1_current_age=age)
                summary = summarise_deterministic_what_if(frame, frame, case, case)
                self.assertEqual(summary["adjusted_retirement_year"], expected_year)
                self.assertIsNone(summary["adjusted_retirement_wealth"])
                self.assertIsNone(summary["retirement_wealth_delta"])

    def test_freshness_tracks_seed_and_effective_scenarios_but_not_language(self):
        original = {"Base Case": {"ui_language": "English", "person1_annual_income": 246_000}}
        translated = {"Base Case": {"ui_language": "中文", "person1_annual_income": 246_000}}
        edited = {"Base Case": {"ui_language": "中文", "person1_annual_income": 250_000}}
        self.assertTrue(results_match_run(translated, original, 42, 42))
        self.assertFalse(results_match_run(edited, original, 42, 42))
        self.assertFalse(results_match_run(translated, original, 43, 42))
        self.assertFalse(results_match_run({**translated, "Optimistic": {}}, original, 42, 42))

    def test_percentile_explanation_does_not_substitute_end_for_retirement(self):
        inputs = dict(self.inputs, start_financial_year=2027)
        points = pd.DataFrame({
            "financial_year_end": [2027, 2037, 2040],
            "p10": [10, 20, 30], "p50": [15, 25, 35], "p90": [20, 30, 40],
        })
        target, retirement, end = percentile_explanation_points(points, inputs)
        self.assertEqual(target, 2037)
        self.assertEqual(retirement["p50"], 25)
        self.assertEqual(end["p50"], 35)
        _, retirement, _ = percentile_explanation_points(points.iloc[:1], inputs)
        self.assertIsNone(retirement)

    def test_cashflow_drivers_rank_signed_effects_and_skip_allocations(self):
        breakdown = {
            "employment": [("Wages", pd.Series([100, 0]))],
            "investment": [("Drawdown", pd.Series([0, 40]))],
            "spending": [("Spending", pd.Series([-50, -60]))],
            "tax": [("Tax", pd.Series([-10, -10]))],
            "allocation": [("Investing", pd.Series([-500, 0]))],
        }
        self.assertEqual(
            cashflow_change_drivers(breakdown, 1, 0),
            [("Wages", -100), ("Drawdown", 40), ("Spending", -10)],
        )

    def test_first_unfunded_year_ignores_residuals_below_display_precision(self):
        projection = pd.DataFrame({
            "financial_year_end": [2027, 2028, 2029, 2030],
            "unmet_shortfall": [0.0, 0.004, 0.005, 50_000.0],
        })
        self.assertIsNone(first_unfunded_year(projection.iloc[:2]))
        self.assertEqual(first_unfunded_year(projection), 2029)

    def test_latest_shared_wealth_uses_the_same_year_for_both_paths(self):
        selected = pd.DataFrame({"financial_year_end": [2028, 2029, 2030], "total_wealth": [100, 110, 130]})
        baseline = pd.DataFrame({"financial_year_end": [2027, 2028, 2029], "total_wealth": [90, 95, 105]})
        self.assertEqual(latest_shared_wealth(selected, baseline), (2029, 110, 105))
        self.assertIsNone(latest_shared_wealth(selected.iloc[[-1]], baseline))

    def setUp(self):
        self.inputs = {
            "household_mode": "Two People",
            "retirement_spending_trigger": "Both Retired",
            "person1_current_age": 55,
            "person1_retirement_age": 60,
            "person1_pension_start_age": 60,
            "person2_current_age": 52,
            "person2_retirement_age": 62,
            "person2_pension_start_age": 65,
            "retirement_spending": 120000.0,
            "annual_living_expenses": 90000.0,
            "inflation_rate": 0.025,
            "super_income_return_mean": 0.03,
            "super_capital_return_mean": 0.04,
            "non_super_income_return_mean": 0.02,
            "non_super_capital_return_mean": 0.05,
            "discretionary_trust_income_return_mean": 0.02,
            "discretionary_trust_capital_return_mean": 0.05,
        }

    def test_what_if_inputs_preserve_base_and_follow_only_linked_pension_age(self):
        adjusted = build_deterministic_what_if_inputs(
            self.inputs,
            retirement_year_shift=-3,
            current_spending=85000,
            retirement_spending=100000,
            investment_return_delta=-0.01,
            inflation_rate=0.03,
        )
        self.assertEqual(self.inputs["person1_retirement_age"], 60)
        self.assertEqual(adjusted["person1_retirement_age"], 57)
        self.assertEqual(adjusted["person1_pension_start_age"], 57)
        self.assertEqual(adjusted["person2_retirement_age"], 59)
        self.assertEqual(adjusted["person2_pension_start_age"], 65)
        self.assertEqual(adjusted["retirement_spending"], 100000)
        self.assertEqual(adjusted["annual_living_expenses"], 85000)
        self.assertAlmostEqual(adjusted["super_capital_return_mean"], 0.0297)
        self.assertAlmostEqual(adjusted["inflation_rate"], 0.03)

    def test_what_if_preserves_extreme_baseline_and_past_retirement(self):
        self.inputs.update(
            person1_current_age=72, person1_retirement_age=65, person1_pension_start_age=65,
            person2_current_age=98, person2_retirement_age=99, person2_pension_start_age=99,
            non_super_capital_return_mean=-0.995,
        )
        self.assertEqual(build_deterministic_what_if_inputs(self.inputs), self.inputs)
        later = build_deterministic_what_if_inputs(self.inputs, retirement_year_shift=3)
        earlier = build_deterministic_what_if_inputs(self.inputs, retirement_year_shift=-3)
        for scenario in (later, earlier):
            self.assertEqual(scenario["person1_retirement_age"], 65)
            self.assertEqual(scenario["person1_pension_start_age"], 65)
        self.assertEqual((later["person2_retirement_age"], later["person2_pension_start_age"]), (100, 100))
        self.assertEqual((earlier["person2_retirement_age"], earlier["person2_pension_start_age"]), (98, 98))
        lower_return = build_deterministic_what_if_inputs(self.inputs, investment_return_delta=-0.02)
        self.assertGreater(lower_return["non_super_capital_return_mean"], -1)
        self.assertLess(lower_return["non_super_capital_return_mean"], -0.995)

    def test_comparison_summary_uses_household_retirement_timing(self):
        years = list(range(2027, 2042))
        baseline_df = pd.DataFrame({"financial_year_end": years, "total_wealth": [100 + n * 10 for n in range(15)]})
        adjusted_inputs = build_deterministic_what_if_inputs(self.inputs, retirement_year_shift=-3)
        adjusted_df = pd.DataFrame({"financial_year_end": years, "total_wealth": [100 + n * 12 for n in range(15)]})
        summary = summarise_deterministic_what_if(
            baseline_df,
            adjusted_df,
            self.inputs,
            adjusted_inputs,
        )
        self.assertEqual(summary["baseline_retirement_year"], 2037)
        self.assertEqual(summary["adjusted_retirement_year"], 2034)
        self.assertEqual(summary["final_wealth_delta"], 28.0)

    def test_comparison_frame_is_tidy_and_labelled(self):
        baseline_df = pd.DataFrame({"financial_year_end": [2027], "total_wealth": [100]})
        adjusted_df = pd.DataFrame({"financial_year_end": [2027], "total_wealth": [120]})
        comparison = build_deterministic_what_if_frame(
            baseline_df,
            adjusted_df,
            baseline_label="Base",
            adjusted_label="Adjusted",
        )
        self.assertEqual(comparison["plan"].tolist(), ["Base", "Adjusted"])


if __name__ == "__main__":
    unittest.main()
