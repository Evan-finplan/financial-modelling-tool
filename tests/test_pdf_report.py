import unittest
from unittest.mock import patch

import pandas as pd

import pdf_report
from pdf_report import PDF_CHART_KEYS, build_key_milestones, build_pdf_report_bytes


class PdfReportTests(unittest.TestCase):
    def setUp(self):
        self.inputs = {
            "ui_language": "🇬🇧 English",
            "report_title": "Test Projection",
            "household_mode": "One Person",
            "person1_name": "Alex",
            "person1_current_age": 60,
            "person1_retirement_age": 62,
            "person1_pension_start_age": 63,
        }
        self.det_df = pd.DataFrame({
            "financial_year_end": [2027, 2028, 2029, 2030],
            "total_wealth": [1_000_000, 1_050_000, 990_000, 920_000],
            "person1_net_income": [90_000, 90_000, 20_000, 10_000],
            "person1_min_pension_drawdown": [0, 0, 35_000, 38_000],
            "spending": [80_000, 82_000, 84_000, 86_000],
            "total_tax_paid": [25_000, 26_000, 8_000, 6_000],
            "person1_income_tax": [20_000, 21_000, 5_000, 3_000],
            "person1_medicare_levy": [2_000, 2_100, 500, 300],
            "person1_total_super_earnings_tax": [3_000, 2_900, 2_500, 2_700],
            "unmet_shortfall": [0, 0, 0, 5_000],
        })
        self.summary_df = pd.DataFrame({
            "simulation_id": range(10),
            "success": [True] * 8 + [False] * 2,
            "final_wealth": [400_000, 500_000, 600_000, 700_000, 800_000, 900_000, 1_000_000, 1_100_000, 1_200_000, 1_300_000],
        })
        self.percentile_df = pd.DataFrame({
            "financial_year_end": [2027, 2028, 2029, 2030],
            "p10": [900_000, 850_000, 750_000, 650_000],
            "p50": [1_000_000, 1_020_000, 980_000, 920_000],
            "p90": [1_100_000, 1_200_000, 1_250_000, 1_300_000],
        })
        self.failure_df = pd.DataFrame({
            "financial_year_end": [2027, 2028, 2029, 2030],
            "failure_probability": [0.0, 0.0, 0.1, 0.2],
        })
        self.result = {
            "inputs": self.inputs,
            "det_df": self.det_df,
            "summary_df": self.summary_df,
            "percentile_df": self.percentile_df,
            "failure_prob_df": self.failure_df,
            "success_rate": 0.8,
        }

    def test_key_milestones_include_retirement_pension_and_shortfall(self):
        milestones = build_key_milestones(self.det_df, self.inputs)
        events = {item["event"] for item in milestones}
        self.assertIn("Alex retires", events)
        self.assertIn("Alex pension starts", events)
        self.assertIn("First deterministic shortfall", events)

    def test_cover_compares_only_results_with_the_same_years(self):
        alternate = self.det_df.assign(total_wealth=self.det_df["total_wealth"] - 50_000)
        different_years = alternate.iloc[1:].assign(total_wealth=0)
        result = pdf_report.client_cover_readings(
            self.result, {"Base Case": self.result, "Alternate": {"det_df": alternate},
                          "Different years": {"det_df": different_years}}, "Base Case", False,
        )
        self.assertIn("FY2030", result[0][1])
        self.assertIn("$5,000", result[0][1])
        self.assertIn("Alternate", result[2][1])
        self.assertIn("$50,000 less", result[2][1])

    def test_pdf_report_builds_with_every_selectable_chart(self):
        pdf_bytes = build_pdf_report_bytes(
            selected_result=self.result,
            comparison_results={"Base Case": self.result},
            selected_scenario="Base Case",
            selected_chart_keys=PDF_CHART_KEYS,
            input_warnings=["Review input assumption"],
            output_warnings=["Review output risk"],
        )
        self.assertTrue(pdf_bytes.startswith(b"%PDF"))
        self.assertGreater(len(pdf_bytes), 10_000)

    def test_named_report_adds_one_baseline_for_each_chart_in_both_languages(self):
        baseline = {**self.result, "det_df": self.det_df.iloc[1:].copy()}
        result = {
            **self.result, "client_base": baseline,
            "inputs": {**self.inputs, "large_expenses": [{"financial_year": 2028, "amount": 12345.67, "note": "Car <gift>"}]},
        }
        for chinese, label in ((False, "Client Base Scenario"), (True, "客户基础情景")):
            for key in PDF_CHART_KEYS:
                with self.subTest(chinese=chinese, chart=key):
                    _, drawing, _ = pdf_report._chart_flowable(
                        key, result, {"Named": result}, "Named", "Future Value", "Helvetica", chinese,
                    )
                    self.assertEqual(sum(getattr(item, "text", "") == label for item in drawing.contents), 1)
            pdf = build_pdf_report_bytes(
                selected_result=result, comparison_results={"Named": result},
                selected_scenario="Named", selected_chart_keys=PDF_CHART_KEYS,
                report_language="中文" if chinese else "English",
            )
            self.assertTrue(pdf.startswith(b"%PDF"))

    def test_pdf_report_supports_chinese_text(self):
        result_with_old_english_language = {**self.result, "inputs": {**self.inputs, "ui_language": "🇬🇧 English", "report_title": "退休财务预测"}}
        with patch("pdf_report._styles", wraps=pdf_report._styles) as style_spy:
            pdf_bytes = build_pdf_report_bytes(
                selected_result=result_with_old_english_language,
                comparison_results={"Base Case": result_with_old_english_language},
                selected_scenario="Base Case",
                selected_chart_keys=["wealth_projection"],
                input_warnings=["Non-super cost base is lower than market value, so future withdrawals may crystallise capital gains."],
                report_language="🇨🇳 中文",
            )
            style_spy.assert_called_once_with(True)
        self.assertTrue(pdf_bytes.startswith(b"%PDF"))
        self.assertGreater(len(pdf_bytes), 5_000)

    def test_flat_wealth_outlook_uses_neutral_language_in_both_reports(self):
        for final_wealth, expected_phrases in (
            (1_000_000, ("is $1.00m in both", "的总财富均为 $1.00m")),
            (1_000_100, ("rounds to $1.00m in both", "按报告精度取整后")),
        ):
            det_df = self.det_df.copy()
            det_df.loc[det_df.index[-1], "total_wealth"] = final_wealth
            result = {**self.result, "det_df": det_df}
            for language, expected in zip(("English", "中文"), expected_phrases):
                with self.subTest(final_wealth=final_wealth, language=language):
                    with patch("pdf_report._pdf_text", wraps=pdf_report._pdf_text) as rendered_text:
                        build_pdf_report_bytes(
                            selected_result=result,
                            comparison_results={"Base Case": result},
                            selected_scenario="Base Case",
                            selected_chart_keys=[],
                            report_language=language,
                        )
                    self.assertTrue(any(expected in call.args[0] for call in rendered_text.call_args_list))

    def test_bilingual_snapshot_uses_one_reference_and_keeps_finished_files(self):
        options = dict(
            selected_result=self.result,
            comparison_results={"Base Case": self.result},
            selected_scenario="Base Case",
            selected_chart_keys=["wealth_projection", "percentile_paths", "income_spending"],
            value_mode="Present Value",
        )
        with patch("pdf_report.build_pdf_report_bytes", wraps=build_pdf_report_bytes) as render:
            snapshot = pdf_report.build_bilingual_report_snapshot(**options)
        self.assertEqual(render.call_count, 2)
        for call in render.call_args_list:
            self.assertEqual(call.kwargs["report_reference"], snapshot["reference"])
            self.assertEqual(call.kwargs["generated_at"], snapshot["generated_at"])
            self.assertEqual(call.kwargs["value_mode"], "Present Value")
        frozen_files = snapshot["files"].copy()
        self.result["det_df"].loc[0, "total_wealth"] = 0
        self.assertEqual(snapshot["files"], frozen_files)
        self.assertTrue(all(data.startswith(b"%PDF") for data in frozen_files.values()))

    def test_adjusted_chart_annotation_uses_same_values_in_both_languages(self):
        result = {**self.result, "what_if": {"summary": {
            "baseline_final_wealth": 920_000, "adjusted_final_wealth": 900_000, "final_wealth_delta": -20_000,
        }}}
        for cn in (False, True):
            explanation = pdf_report._chart_explanation("wealth_projection", result, cn)
            for expected in ("FY2030", "$920,000", "$900,000", "$20,000"):
                self.assertIn(expected, explanation)

    def test_written_readings_use_nominal_gap_date_and_shared_financial_year(self):
        det_df = self.det_df.assign(
            one_off_spending=[0, 100_000.25, 0, 0],
            unmet_shortfall=[0, 0.004, 0, 5_000],
        )
        result = {
            **self.result,
            "det_df": det_df,
            "nominal_det_df": det_df.assign(unmet_shortfall=[0, 0.005, 0, 5_000]),
            "client_base": {"det_df": self.det_df.iloc[:3].assign(total_wealth=[1_000_000, 1_060_000, 1_000_000])},
        }
        for language, gap_amount, driver in (
            ("English", "less than $0.01", "Large one-off expenses"),
            ("中文", "不到 0.01 澳元", "一次性大额支出"),
        ):
            with self.subTest(language=language), patch("pdf_report._pdf_text", wraps=pdf_report._pdf_text) as rendered:
                build_pdf_report_bytes(
                    selected_result=result, comparison_results={"Named": result},
                    selected_scenario="Named", selected_chart_keys=[],
                    value_mode="Present Value", report_language=language,
                )
                paragraphs = [call.args[0] for call in rendered.call_args_list if isinstance(call.args[0], str)]
                self.assertTrue(any("FY2028" in line and gap_amount in line for line in paragraphs))
                self.assertTrue(any("FY2027" in line and "FY2028" in line and driver in line and
                                    "-$100,000.25" in line for line in paragraphs))
                self.assertTrue(any("FY2029" in line and "$990,000.00" in line and
                                    "$1,000,000.00" in line and "-$10,000.00" in line for line in paragraphs))
        milestones = build_key_milestones(det_df, self.inputs, nominal_det_df=result["nominal_det_df"])
        self.assertEqual(next(item["year"] for item in milestones if item["event"] == "First deterministic shortfall"), 2028)

    def test_written_readings_handle_one_year_and_nonoverlapping_baseline(self):
        result = {**self.result, "det_df": self.det_df.iloc[:1], "client_base": {"det_df": self.det_df.iloc[1:]}}
        readings = dict(pdf_report._client_result_readings(result, False))
        self.assertIn("FY2027 to FY2027", readings["First funding shortfall"])
        self.assertIn("no prior year", readings["Why cash flow changed"])
        self.assertIn("no financial years in common", readings["Compared with the client base scenario"])
        result.pop("client_base")
        self.assertNotIn("Compared with the client base scenario", dict(pdf_report._client_result_readings(result, False)))

    def test_technical_appendix_report_includes_strategy_support_sections(self):
        strategy_result = {
            **self.result,
            "inputs": {
                **self.inputs,
                "withdrawal_order": ["cash", "pension", "non_super", "property"],
                "cash_reserve_floor": 10_000,
                "non_super_estate_reserve": 100_000,
                "property_estate_reserve": 0,
            },
            "success_rate": 0.9,
            "p10_final_wealth": 200_000,
        }
        pdf_bytes = build_pdf_report_bytes(
            selected_result=self.result,
            comparison_results={"Base Case": self.result, "Strategy A": strategy_result},
            selected_scenario="Base Case",
            selected_chart_keys=[],
            report_detail="Technical Appendix",
            adviser_notes="Compare tax and estate outcomes before implementation.",
        )
        self.assertTrue(pdf_bytes.startswith(b"%PDF"))
        self.assertGreater(len(pdf_bytes), 10_000)

    def test_english_report_body_uses_12_point_arial_family(self):
        font_name, styles = pdf_report._styles(False)
        self.assertEqual(styles["body"].fontSize, 12)
        self.assertIn(font_name, {"ArialReport", "Helvetica"})

    def test_cover_uses_household_names_in_report_language(self):
        two_people = {
            **self.inputs,
            "household_mode": "Two People",
            "person2_name": "Taylor",
        }
        self.assertEqual(pdf_report._household_display_name(two_people, False), "Alex & Taylor")
        self.assertEqual(pdf_report._household_display_name(two_people, True), "Alex、Taylor")

    def test_warning_text_is_localised_for_chinese_report(self):
        translated = pdf_report._localise_warning(
            "The deterministic projection realises capital gains on non-super withdrawals in at least one year.",
            True,
        )
        self.assertIn("确定性预测", translated)
        self.assertNotIn("deterministic projection", translated)

    def test_chinese_pdf_wraps_latin_runs_with_compact_font(self):
        marked_up = pdf_report._pdf_text("报告包含 Client Summary、Pension、CGT 及 FY2027。", True)
        self.assertIn('<font name="Helvetica">Client Summary</font>', marked_up)
        self.assertIn('<font name="Helvetica">Pension</font>', marked_up)
        self.assertIn('<font name="Helvetica">CGT ', marked_up)
        self.assertIn('<font name="Helvetica">FY2027</font>', marked_up)

    def test_report_detail_label_is_localised_on_chinese_cover(self):
        self.assertEqual(pdf_report._report_detail_label("Client Summary", True), "客户摘要")
        self.assertEqual(pdf_report._report_detail_label("Technical Appendix", True), "技术附录")


if __name__ == "__main__":
    unittest.main()
