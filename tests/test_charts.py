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
        self.assertEqual([trace.name for trace in line_traces], ["Base plan", "Adjusted plan"])
        self.assertEqual(line_traces[0].line.dash, "dash")
        self.assertEqual(fig.layout.barmode, "relative")
        self.assertEqual(fig.layout.legend.x, 0.5)
        self.assertEqual(fig.layout.legend.xanchor, "center")
        self.assertLess(fig.layout.legend.y, 0)
        self.assertTrue(all(annotation.borderwidth == 0 for annotation in fig.layout.annotations))

    def test_income_spending_cashflow_chart_separates_sources_spending_tax_and_preallocation_net(self):
        det_df = pd.DataFrame({
            "financial_year_end": [2027, 2028],
            "household_gross_income": [100.0, 80.0],
            "non_super_income_earnings": [10.0, 5.0],
            "total_minimum_pension_drawdown": [10.0, 20.0],
            "spending": [70.0, 90.0],
            "total_personal_tax": [20.0, 15.0],
            "total_cash_contributions": [30.0, 25.0],
            "surplus_cash_to_non_super": [10.0, 5.0],
        })
        fig = create_income_spending_cashflow_chart(det_df, self.inputs, "Annual Flow")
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
        self.assertEqual(list(fig.data[1].y), [20.0, 25.0])
        self.assertEqual(list(fig.data[2].y), [-70.0, -90.0])
        self.assertEqual(list(fig.data[3].y), [-20.0, -15.0])
        self.assertEqual(list(fig.data[4].y), [30.0, 0.0])
        self.assertEqual(fig.layout.barmode, "relative")
        self.assertEqual(fig.layout.legend.x, 0.5)
        self.assertEqual(fig.layout.legend.xanchor, "center")
        self.assertEqual(fig.layout.legend.y, -0.42)
        self.assertEqual(fig.layout.margin.b, 165)
        self.assertTrue(all(annotation.font.size == 11 for annotation in fig.layout.annotations))
        annotation_positions = sorted(
            (float(annotation.y) for annotation in fig.layout.annotations),
            reverse=True,
        )
        self.assertGreaterEqual(annotation_positions[0] - annotation_positions[1], 0.10)


if __name__ == "__main__":
    unittest.main()
