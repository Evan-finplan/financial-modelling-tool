import unittest

import pandas as pd

from charts import (
    VIVID_COLOURWAY,
    create_cashflow_chart,
    create_deterministic_what_if_chart,
    create_income_spending_cashflow_chart,
    create_percentile_paths_chart,
)


class ChartTests(unittest.TestCase):
    def setUp(self):
        self.inputs = {
            "ui_language": "🇬🇧 English",
            "start_financial_year": 2027,
            "household_mode": "One Person",
            "person1_name": "Alex",
            "person1_current_age": 60,
            "person1_retirement_age": 65,
            "person1_pension_start_age": 65,
        }

    def test_long_milestone_names_fit_at_projection_edges(self):
        name = "Alex " + "LongClientName" * 10
        self.inputs.update(person1_name=name, person1_retirement_age=60, person1_pension_start_age=61)
        percentile_df = pd.DataFrame({
            "financial_year_end": [2027, 2028],
            "p10": [80, 70], "p50": [100, 105], "p90": [120, 140],
        })
        fig = create_percentile_paths_chart(percentile_df, self.inputs, "Paths")
        start, end = fig.layout.annotations
        self.assertEqual((start.xanchor, end.xanchor), ("left", "right"))
        self.assertIn("…", start.text)
        self.assertIn(name, start.hovertext)
        self.assertGreaterEqual(abs(end.yshift - start.yshift), 18)
        self.assertEqual(list(fig.layout.xaxis.tickvals), [2027, 2028])

        single = create_percentile_paths_chart(percentile_df.iloc[:1], self.inputs, "Single year")
        self.assertEqual(list(single.layout.xaxis.ticktext), ["2027"])
        self.assertEqual([trace.name for trace in single.data], ["P10", "P90", "P50 median"])
        self.assertTrue(all(trace.mode == "markers" for trace in single.data))

    def test_identical_names_still_show_each_persons_same_year_milestones(self):
        self.inputs.update(
            household_mode="Two People", person1_retirement_age=60, person1_pension_start_age=60,
            person2_name="Alex", person2_current_age=66,
            person2_retirement_age=66, person2_pension_start_age=66,
        )
        frame = pd.DataFrame({"financial_year_end": [2027], "p10": [0], "p50": [0], "p90": [0]})
        fig = create_percentile_paths_chart(frame, self.inputs, "Paths")
        self.assertEqual(len(fig.layout.shapes), 1)
        self.assertEqual({a.text for a in fig.layout.annotations}, {
            "P1 · Alex Retirement", "P1 · Alex Pension Start",
            "P2 · Alex Retirement", "P2 · Alex Pension Start",
        })

    def test_percentile_paths_use_a_range_band_and_strong_median(self):
        percentile_df = pd.DataFrame({
            "financial_year_end": [2027, 2028],
            "p10": [80, 70],
            "p50": [100, 105],
            "p90": [120, 140],
        })
        fig = create_percentile_paths_chart(percentile_df, self.inputs, "Paths")
        self.assertEqual([trace.name for trace in fig.data], ["P10", "P10-P90 range", "P50 median"])
        self.assertEqual(fig.data[1].fill, "tonexty")
        self.assertEqual(fig.data[2].line.color, "#007F86")
        self.assertGreaterEqual(len(VIVID_COLOURWAY), 10)
        self.assertEqual(fig.layout.legend.x, 0.5)
        self.assertEqual(fig.layout.legend.xanchor, "center")
        self.assertEqual(fig.layout.legend.y, -0.42)
        self.assertEqual(fig.layout.font.size, 14)
        self.assertEqual(fig.layout.title.font.size, 21)

    def test_cashflow_chart_stacks_inflows_outflows_and_adds_net_line(self):
        det_df = pd.DataFrame({
            "financial_year_end": [2027, 2028],
            "household_net_income": [100.0, 80.0],
            "total_minimum_pension_drawdown": [20.0, 30.0],
            "non_super_withdrawal": [10.0, 5.0],
            "total_extra_super_withdrawal": [5.0, 0.0],
            "spending": [80.0, 90.0],
            "total_cash_contributions": [15.0, 5.0],
            "non_super_tax_paid": [3.0, 2.0],
            "total_super_withdrawal_cgt_tax": [2.0, 1.0],
        })
        fig = create_cashflow_chart(det_df, self.inputs, "Cash Flow")

        bar_traces = [trace for trace in fig.data if trace.type == "bar"]
        net_trace = next(trace for trace in fig.data if trace.type == "scatter")
        self.assertTrue(any(float(value) > 0 for trace in bar_traces for value in trace.y))
        self.assertTrue(any(float(value) < 0 for trace in bar_traces for value in trace.y))
        self.assertEqual(list(net_trace.y), [35.0, 17.0])
        self.assertEqual(fig.layout.barmode, "relative")

    def test_deterministic_what_if_chart_combines_asset_bars_and_two_paths(self):
        comparison_df = pd.DataFrame({
            "financial_year_end": [2027, 2028, 2027, 2028],
            "total_wealth": [100.0, 110.0, 100.0, 125.0],
            "plan": ["Base plan", "Base plan", "Adjusted plan", "Adjusted plan"],
        })
        composition_df = pd.DataFrame({
            "financial_year_end": [2027, 2028],
            "ending_total_super_balance": [60.0, 70.0],
            "ending_non_super_balance": [20.0, 25.0],
            "ending_cash_reserve_balance": [5.0, 5.0],
            "main_residence_net_equity": [15.0, 20.0],
        })
        fig = create_deterministic_what_if_chart(
            comparison_df,
            self.inputs,
            "Comparison",
            composition_df=composition_df,
        )
        line_traces = [trace for trace in fig.data if trace.type == "scatter"]
        bar_traces = [trace for trace in fig.data if trace.type == "bar"]
        self.assertGreaterEqual(len(bar_traces), 3)
        self.assertIn("Home equity", [trace.name for trace in bar_traces])
        self.assertNotIn("Property equity", [trace.name for trace in bar_traces])
        self.assertEqual([trace.name for trace in line_traces], ["Base plan", "Adjusted plan"])
        self.assertEqual(line_traces[0].line.dash, "dash")
        self.assertEqual(fig.layout.barmode, "relative")
        self.assertEqual(fig.layout.legend.x, 0.5)
        self.assertEqual(fig.layout.legend.xanchor, "center")
        self.assertLess(fig.layout.legend.y, 0)
        self.assertTrue(all(annotation.borderwidth == 0 for annotation in fig.layout.annotations))

        composition_df["residential_property_net_equity"] = [30.0, 35.0]
        combined = create_deterministic_what_if_chart(comparison_df, self.inputs, "Comparison", composition_df)
        property_trace = next(trace for trace in combined.data if trace.name == "Property equity")
        self.assertEqual(list(property_trace.y), [45.0, 55.0])

        composition_df["main_residence_net_equity"] = 0.0
        investment_only = create_deterministic_what_if_chart(comparison_df, self.inputs, "Comparison", composition_df)
        property_trace = next(trace for trace in investment_only.data if trace.name == "Investment property equity")
        self.assertEqual(list(property_trace.y), [30.0, 35.0])

    def test_income_spending_cashflow_chart_separates_sources_spending_tax_and_preallocation_net(self):
        det_df = pd.DataFrame({
            "financial_year_end": [2027, 2028],
            "household_gross_income": [100.0, 80.0],
            "household_net_income": [80.0, 65.0],
            "person1_gross_income": [100.0, 80.0],
            "person1_salary_tax_total": [20.0, 15.0],
            "non_super_income_earnings": [10.0, 5.0],
            "non_super_tax_paid": [2.0, 1.0],
            "main_residence_scheduled_loan_payment": [8.0, 3.0],
            "main_residence_extra_principal_repayment": [9.0, 0.0],
            "total_minimum_pension_drawdown": [10.0, 20.0],
            "spending": [70.0, 90.0],
            "unmet_shortfall": [0.0, 8.0],
            "total_personal_tax": [20.0, 15.0],
            "total_cash_contributions": [30.0, 25.0],
            "surplus_cash_to_non_super": [10.0, 5.0],
        })
        same_year_inputs = {**self.inputs, "person1_retirement_age": 61, "person1_pension_start_age": 61}
        fig = create_income_spending_cashflow_chart(det_df, same_year_inputs, "Annual Flow")
        self.assertEqual(
            [trace.name for trace in fig.data],
            [
                "Employment income",
                "Investment income & withdrawals",
                "Spending",
                "Taxation",
                "Net cash flow before allocation",
            ],
        )
        self.assertEqual([trace.type for trace in fig.data], ["bar", "bar", "bar", "bar", "scatter"])
        self.assertEqual(list(fig.data[0].y), [100.0, 80.0])
        self.assertEqual(list(fig.data[1].y), [10.0, 20.0])
        self.assertEqual(list(fig.data[2].y), [-78.0, -93.0])
        self.assertEqual(list(fig.data[3].y), [-20.0, -15.0])
        self.assertEqual(list(fig.data[4].y), [12.0, -8.0])
        self.assertIn("Needed from assets or other funding: $0", fig.data[0].text[0])
        self.assertIn("Needed from assets or other funding: $28", fig.data[0].text[1])
        self.assertNotIn("Bills still unpaid", fig.data[0].text[0])
        self.assertIn("Bills still unpaid: $8", fig.data[0].text[1])
        self.assertEqual(fig.layout.barmode, "relative")
        self.assertEqual(fig.layout.legend.x, 0.5)
        self.assertEqual(fig.layout.legend.xanchor, "center")
        self.assertEqual(fig.layout.legend.y, -0.42)
        self.assertEqual(fig.layout.margin.b, 165)
        self.assertTrue(all(annotation.font.size == 11 for annotation in fig.layout.annotations))
        self.assertEqual([annotation.yshift for annotation in fig.layout.annotations], [12, 30])

    def test_milestones_in_adjacent_years_have_separate_rows(self):
        couple = {
            **self.inputs,
            "household_mode": "Two People",
            "person1_retirement_age": 62,
            "person1_pension_start_age": 63,
            "person2_current_age": 58,
            "person2_retirement_age": 61,
            "person2_pension_start_age": 62,
        }
        paths = pd.DataFrame({
            "financial_year_end": [2029, 2030, 2031],
            "p10": [80, 70, 70], "p50": [100, 105, 110], "p90": [120, 140, 150],
        })
        fig = create_percentile_paths_chart(paths, couple, "Adjacent milestones")
        self.assertEqual([annotation.yshift for annotation in fig.layout.annotations], [12, 30, 48, 66])
        self.assertEqual(len(fig.layout.shapes), 3)

    def test_milestones_do_not_extend_projection_beyond_data(self):
        inputs = {
            **self.inputs,
            "person1_retirement_age": 59,
            "person1_pension_start_age": 62,
            "household_mode": "Two People",
            "person2_current_age": 40,
            "person2_retirement_age": 65,
            "person2_pension_start_age": 67,
        }
        paths = pd.DataFrame({
            "financial_year_end": [2027, 2028, 2029],
            "p10": [80, 70, 70], "p50": [100, 105, 110], "p90": [120, 140, 150],
        })
        fig = create_percentile_paths_chart(paths, inputs, "Short projection")
        self.assertEqual([(label.x, label.text) for label in fig.layout.annotations],
                         [(2029, "Alex Pension Start")])
        self.assertEqual([shape.x0 for shape in fig.layout.shapes], [2029])


if __name__ == "__main__":
    unittest.main()
