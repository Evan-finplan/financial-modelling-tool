import unittest

import pandas as pd

from results_story import (
    build_deterministic_what_if_frame,
    build_deterministic_what_if_inputs,
    summarise_deterministic_what_if,
)


class ResultsStoryTests(unittest.TestCase):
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
