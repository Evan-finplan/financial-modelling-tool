import base64
import io
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import streamlit as st
from streamlit.testing.v1 import AppTest


APP = Path(__file__).resolve().parents[1] / "app.py"


class AppRegressionTests(unittest.TestCase):
    def test_client_file_rebuilds_current_base_and_named_runs_in_a_fresh_session(self):
        app = AppTest.from_file(str(APP), default_timeout=60)
        app.session_state["projection_years"] = 3
        app.session_state["random_seed"] = 71
        app.run()
        next(item for item in app.radio if item.label == "Simulation Depth").set_value("Fast").run()

        def click(target, label):
            next(item for item in target.button if item.label == label).click().run()
            self.assertFalse(target.exception)

        click(app, "Run Simulation")
        baseline = app.session_state["comparison_results"]["Base Case"]["det_df"].copy()
        app.session_state["report_title"] = "First plan"
        app.session_state["random_seed"] = 85
        app.session_state["large_expenses"] = [{"financial_year": 2028, "amount": 45210.55, "note": "购车"}]
        app.run()
        click(app, "Run Simulation")
        first_plan = app.session_state["comparison_results"]["Base Case"]["summary_df"].copy()
        app.text_input(key="save_result_name_input").set_value("Saved first plan")
        click(app, "Save Current Results")

        app.session_state["report_title"] = "Second plan"
        app.session_state["random_seed"] = 94
        app.session_state["large_expenses"] = [{"financial_year": 2029, "amount": 21000.25, "note": "Gift"}]
        app.run()
        click(app, "Run Simulation")
        second_plan = app.session_state["comparison_results"]["Base Case"]["summary_df"].copy()
        next(item for item in app.radio if item.label == "View Mode").set_value("Client View").run()
        with patch("streamlit.download_button", wraps=st.download_button) as download:
            app.run()
            archive = next(call.kwargs["data"] for call in download.call_args_list
                           if call.kwargs.get("file_name") == "retirement_client.json")

        restored = AppTest.from_file(str(APP), default_timeout=60).run()
        def restore(data):
            restored.get("file_uploader")[1].set_value(("client.json", data, "application/json")).run()
            click(restored, "Restore Client File")

        restore(archive)
        self.assertFalse(restored.error)
        self.assertEqual(restored.session_state["report_title"], "Second plan")
        self.assertEqual(restored.session_state["large_expenses"][0]["note"], "Gift")
        self.assertEqual(restored.session_state["view_mode"], "Client View")
        self.assertEqual(restored.session_state["last_run_random_seed"], 94)
        self.assertFalse(any("Inputs have changed" in item.value for item in restored.warning))
        base_bundle = restored.session_state["client_base_result_bundle"]
        self.assertEqual(base_bundle["last_run_random_seed"], 71)
        pd.testing.assert_frame_equal(base_bundle["comparison_results"]["Base Case"]["det_df"], baseline)
        snapshot = restored.session_state["saved_result_sets"]["Saved first plan"]
        self.assertEqual(snapshot["last_run_random_seed"], 85)
        pd.testing.assert_frame_equal(snapshot["comparison_results"]["Base Case"]["summary_df"], first_plan)
        pd.testing.assert_frame_equal(restored.session_state["comparison_results"]["Base Case"]["summary_df"], second_plan)

        current = restored.session_state["comparison_results"]
        corrupt_archive = json.loads(archive)
        corrupt_archive["runs"]["Current Results"]["scenarios"]["Base Case"]["projection_years"] = 10_000
        restore(json.dumps(corrupt_archive).encode())
        self.assertTrue(any("could not be restored" in item.value for item in restored.error))
        self.assertIs(restored.session_state["comparison_results"], current)

    def test_retirement_inputs_reject_conflicts_but_accept_retired_client(self):
        app = AppTest.from_file(str(APP), default_timeout=30).run()

        def apply():
            return next(item for item in app.button if item.label == "Apply Inputs").click().run()

        app.number_input(key="person1_current_age_input").set_value(17.0)
        apply()
        self.assertTrue(any("Current Age: Enter a whole number" in item.value for item in app.error))
        self.assertEqual(app.session_state["person1_current_age"], 45)
        app.number_input(key="person1_current_age_input").set_value(45.0)
        app.text_input(key="person1_annual_income_input").set_value("-250")
        apply()
        self.assertTrue(any("Annual Income must be zero or greater" in item.value for item in app.error))
        self.assertEqual(app.session_state["person1_annual_income"], 120_000)
        next(item for item in app.button if item.label.startswith("**Step 2")).click().run()
        retirement_age = lambda: app.number_input(key="person1_retirement_age_plan_input")
        for age in (15.0, 62.5, 101.0, -1.0):
            with self.subTest(age=age):
                retirement_age().set_value(age)
                apply()
                self.assertTrue(any("Target Retirement Age: Enter a whole number" in item.value for item in app.error))
                self.assertEqual(app.session_state["person1_retirement_age"], 60)
        retirement_age().set_value(40.0)
        apply()
        self.assertTrue(any("current age 45" in item.value for item in app.error))
        self.assertEqual(app.session_state["person1_retirement_age"], 60)

        next(item for item in app.button if item.label.startswith("**Step 1")).click().run()
        app.text_input(key="person1_annual_income_input").set_value("0")
        apply()
        next(item for item in app.button if item.label.startswith("**Step 2")).click().run()
        retirement_age().set_value(40.0)
        apply()
        self.assertFalse(app.error)
        self.assertEqual(app.session_state["person1_retirement_age"], 40)
        self.assertEqual(app.session_state["person1_annual_income"], 0)

    def test_workbook_validates_all_sheets_before_applying_and_projects_contributions(self):
        app = AppTest.from_file(str(APP), default_timeout=30).run()

        def apply_workbook(fields, schedule, presets=None, expenses=None):
            workbook = io.BytesIO()
            with pd.ExcelWriter(workbook, engine="openpyxl") as writer:
                pd.DataFrame(fields, columns=["input_name", "input_value"]).to_excel(
                    writer, sheet_name="inputs", index=False,
                )
                pd.DataFrame(schedule, columns=["financial_year", "person", "contribution_type", "amount"]).to_excel(
                    writer, sheet_name="contribution_schedule", index=False,
                )
                if presets is not None:
                    presets.to_excel(writer, sheet_name="preset_assumptions", index=False)
                if expenses is not None:
                    pd.DataFrame(expenses, columns=["financial_year", "amount", "note"]).to_excel(
                        writer, sheet_name="large_expenses", index=False,
                    )
            app.get("file_uploader")[0].set_value((
                "boundary.xlsx", workbook.getvalue(),
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )).run()
            next(item for item in app.button if item.label == "Apply Uploaded Input").click().run()
            self.assertFalse(app.exception)

        fields = [("person1_annual_income", 250_000), ("projection_years", 3), ("number_of_simulations", 4)]
        for year, amount in ((2028, "NaN"), (2028, -42), (2028.5, 42), (2028, None)):
            with self.subTest(year=year, amount=amount):
                apply_workbook(fields, [(year, "Person 1", "non_concessional", amount)])
                self.assertTrue(any("contribution_schedule, row 2" in item.value for item in app.error))
                self.assertEqual(app.session_state["person1_annual_income"], 120_000)
        apply_workbook(fields, [], pd.DataFrame({"preset": ["Invalid"], "inflation_rate": ["bad"]}))
        self.assertTrue(any("preset_assumptions" in item.value for item in app.error))
        self.assertEqual(app.session_state["person1_annual_income"], 120_000)
        apply_workbook(fields, [], expenses=[("FY2028", -10, "Invalid")])
        self.assertTrue(any("large_expenses, Excel row 2" in item.value for item in app.error))
        self.assertEqual(app.session_state["person1_annual_income"], 120_000)
        apply_workbook(fields, [], expenses=[("FY2028", 0.001, "Below one cent")])
        self.assertTrue(any("at most two decimal places" in item.value for item in app.error))
        self.assertEqual(app.session_state["person1_annual_income"], 120_000)
        apply_workbook(fields + [("person1_annual_income", 1)], [])
        self.assertTrue(any("appears more than once" in item.value for item in app.error))
        self.assertEqual(app.session_state["person1_annual_income"], 120_000)
        apply_workbook(fields + [("person1_current_age", 72), ("person1_retirement_age", 65)], [])
        self.assertTrue(any("current age 72" in item.value for item in app.error))
        self.assertEqual(app.session_state["person1_annual_income"], 120_000)

        apply_workbook(fields, [
            ("2028FY", "Person 1", "non_concessional", 2000.25),
            ("2028.0", "Person 1", "non_concessional", 1500.50),
        ], expenses=[("FY2028", 1250.25, "Gift")])
        self.assertFalse(app.error)
        next(item for item in app.button if item.label == "Run Simulation").click().run()
        result = next(iter(app.session_state["comparison_results"].values()))
        self.assertEqual(result["inputs"]["person1_annual_income"], 250_000)
        self.assertEqual(result["det_df"]["person1_non_concessional_contribution"].tolist(), [0, 3500.75, 0])
        self.assertEqual(result["det_df"]["one_off_spending"].tolist(), [0, 1250.25, 0])
        self.assertEqual(result["inputs"]["large_expenses"][0]["note"], "Gift")

    def test_oversized_amount_does_not_publish_a_failed_projection(self):
        app = AppTest.from_file(str(APP), default_timeout=30)
        app.session_state["projection_years"] = 5
        app.run()
        next(item for item in app.radio if item.label == "Simulation Depth").set_value("Fast").run()
        run = lambda: next(item for item in app.button if item.label == "Run Simulation").click().run()
        run()
        self.assertFalse(app.exception)
        prior = app.session_state["comparison_results"]
        app.text_input(key="person1_annual_income_input").set_value("1e308")
        next(item for item in app.button if item.label == "Apply Inputs").click().run()
        with np.errstate(over="ignore", invalid="ignore"):
            run()
        self.assertFalse(app.exception)
        self.assertTrue(any("exceed the supported calculation range" in item.value for item in app.error))
        self.assertIs(app.session_state["comparison_results"], prior)
        self.assertTrue(any("Step 1" in item.label for item in app.button))

    def test_present_value_comparison_discounts_each_scenario_and_home_equity(self):
        app = AppTest.from_file(str(APP), default_timeout=30)
        app.session_state["projection_years"] = 5
        app.run()
        for label, value in (
            ("Simulation Depth", "Fast"),
            ("Scenario Mode", "Compare Standard Presets"),
            ("Value Display", "Present Value"),
        ):
            next(item for item in app.radio if item.label == label).set_value(value).run()
        next(item for item in app.button if item.label == "Run Simulation").click().run()
        self.assertFalse(app.exception)
        results = app.session_state["comparison_results"]
        comparison = next(table.value for table in app.dataframe if "median_final_wealth_label" in table.value.columns)
        for name, result in results.items():
            factor = (1 + result["inputs"]["inflation_rate"]) ** 4
            expected = result["summary_df"]["final_wealth"].median() / factor
            self.assertEqual(comparison.loc[comparison["scenario"] == name, "median_final_wealth_label"].item(), f"${expected:,.0f}")

        next(item for item in app.radio if item.label == "View Mode").set_value("Client View").run()
        self.assertFalse(app.exception)
        chart = json.loads(app.get("plotly_chart")[0].proto.spec)
        home = next(trace["y"] for trace in chart["data"] if trace["name"] == "Home equity")
        values = np.frombuffer(base64.b64decode(home["bdata"]), dtype=home["dtype"]) if isinstance(home, dict) else home
        selected = results[app.selectbox(key="selected_scenario_results").value]
        factor = (1 + selected["inputs"]["inflation_rate"]) ** 4
        self.assertAlmostEqual(values[-1], selected["det_df"]["main_residence_net_equity"].iloc[-1] / factor)

    def test_excel_import_updates_language_and_model_inputs(self):
        app = AppTest.from_file(str(APP), default_timeout=30).run()

        def upload(fields, apply_label):
            workbook = io.BytesIO()
            pd.DataFrame(fields, columns=["input_name", "input_value"]).to_excel(
                workbook, sheet_name="inputs", index=False,
            )
            app.get("file_uploader")[0].set_value((
                "inputs.xlsx",
                workbook.getvalue(),
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )).run()
            next(item for item in app.button if item.label == apply_label).click().run()
            self.assertFalse(app.exception)

        upload([("ui_language", "🇬🇧 English"), ("person1_annual_income", 245_678),
                ("module_second_person_enabled", False), ("projection_years", 5)], "Apply Uploaded Input")
        self.assertFalse(app.error)
        self.assertEqual(app.radio(key="ui_language").value, "🇬🇧 English")
        self.assertEqual(app.session_state["person1_annual_income"], 245_678)
        self.assertEqual(next(item.value for item in app.text_input if item.label == "Annual Income"), "$245,678")
        self.assertEqual(app.session_state["household_mode"], "One Person")

        upload([("person1_annual_income", 287_654.25)], "Apply Uploaded Input")
        self.assertFalse(app.error)
        self.assertEqual(next(item.value for item in app.text_input if item.label == "Annual Income"), "$287,654.25")
        self.assertEqual(app.session_state["person1_annual_income"], 287_654.25)

        upload([("person1_current_age", 27), ("person1_retirement_age", 15),
                ("projection_years", 1_000_000), ("person1_annual_income", 1)], "Apply Uploaded Input")
        self.assertTrue(any("person1_retirement_age" in item.value and "projection_years" in item.value for item in app.error))
        self.assertEqual(app.session_state["person1_annual_income"], 287_654.25)

        upload([("person1_pension_start_age", 62.5), ("person1_annual_income", 1)], "Apply Uploaded Input")
        self.assertTrue(any("person1_pension_start_age" in item.value for item in app.error))
        self.assertEqual(app.session_state["person1_annual_income"], 287_654.25)

        upload([("ui_language", "Invalid"), ("person1_annual_income", 1)], "Apply Uploaded Input")
        self.assertTrue(any("ui_language" in item.value for item in app.error))
        self.assertEqual(app.radio(key="ui_language").value, "🇬🇧 English")
        self.assertEqual(app.session_state["person1_annual_income"], 287_654.25)

        upload([("random_seed", -1), ("person1_annual_income", 1)], "Apply Uploaded Input")
        self.assertTrue(any("random_seed" in item.value for item in app.error))
        self.assertEqual(app.session_state["person1_annual_income"], 287_654.25)

        upload([("ui_language", "🇬🇧 English"), ("person1_annual_income", 320_045),
                ("assumption_preset", "Conservative"), ("number_of_simulations", 350),
                ("random_seed", 0)], "Apply Uploaded Input")
        self.assertFalse(app.error)
        next(item for item in app.button if item.label == "Run Simulation").click().run()
        result = app.session_state["comparison_results"]["Conservative"]
        self.assertEqual(result["inputs"]["person1_annual_income"], 320_045)
        self.assertEqual(len(result["summary_df"]), 350)
        self.assertEqual(app.session_state["last_run_random_seed"], 0)

        upload([("ui_language", "🇨🇳 中文"), ("person1_annual_income", 372_321.75)], "Apply Uploaded Input")
        self.assertFalse(app.error)
        self.assertEqual(app.radio(key="ui_language").value, "🇨🇳 中文")
        self.assertTrue(any("上传输入已应用成功" in item.value for item in app.success))
        self.assertEqual(next(item.value for item in app.text_input if item.label == "年收入"), "$372,321.75")
        self.assertIsNone(app.session_state["comparison_results"])

    def test_comparison_handles_zero_spending_and_excludes_impossible_sensitivity_steps(self):
        app = AppTest.from_file(str(APP), default_timeout=30)
        for key, value in {
            "projection_years": 2,
            "assumption_preset": "Custom",
            "annual_living_expenses": 0.0,
            "retirement_spending": 0.0,
            "person1_current_age": 72,
            "person1_retirement_age": 65,
            "person1_annual_income": 0.0,
            "person2_current_age": 98,
            "person2_retirement_age": 100,
            "non_super_capital_return_mean": -0.995,
        }.items():
            app.session_state[key] = value
        app.run()
        for label, choice in (("Simulation Depth", "Fast"), ("View Mode", "Client View")):
            next(item for item in app.radio if item.label == label).set_value(choice).run()
        next(item for item in app.button if item.label == "Run Simulation").click().run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertTrue(any("same final wealth" in item.value for item in app.markdown))
        self.assertTrue(any("Retirement timing can move" in item.value for item in app.caption))
        sliders = {item.label: item for item in app.select_slider}
        self.assertTrue(sliders["Annual current spending"].proto.disabled)
        self.assertTrue(sliders["Annual retirement spending"].proto.disabled)
        self.assertEqual(sliders["Net return after inflation change"].options, ["+0.0%", "+1.0%", "+2.0%"])

    def test_amount_display_toggle_preserves_simulation_and_chart_coordinates(self):
        app = AppTest.from_file(str(APP), default_timeout=30)
        app.session_state["projection_years"] = 5
        app.session_state["person1_annual_income"] = 123_456.0
        app.run()
        next(item for item in app.radio if item.label == "View Mode").set_value("Client View").run()
        next(item for item in app.radio if item.label == "Simulation Depth").set_value("Fast").run()
        next(item for item in app.button if item.label == "Run Simulation").click().run()
        self.assertFalse(app.exception)

        def traces():
            return [json.loads(chart.proto.spec)["data"] for chart in app.get("plotly_chart")]

        precise_traces = traces()
        saved_results = app.session_state["comparison_results"]
        precise_results = saved_results["Base Case"]["det_df"].copy()
        precise_text = next(item.value for item in app.markdown if "FY2027 cash inflows" in item.value)
        def cashflow_table():
            return next(item.value for item in app.markdown if 'class="cashflow-detail"' in item.value)

        precise_table = cashflow_table()
        self.assertEqual(precise_table.count('class="cashflow-subtotal"'), 5)
        self.assertLess(precise_table.index("Person 1 gross pay"), precise_table.index("Subtotal"))
        self.assertLess(precise_table.index("Net cash flow before allocation"), precise_table.index("Allocations and extra repayments"))
        self.assertLess(precise_table.index("Balance after allocations"), precise_table.index("Account activity (excluded)"))
        self.assertIn('class="cashflow-amount">$183,456.00</td>', precise_table)
        app.toggle(key="round_result_amounts").set_value(True).run()
        self.assertFalse(app.exception)
        self.assertIs(app.session_state["comparison_results"], saved_results)
        pd.testing.assert_frame_equal(app.session_state["comparison_results"]["Base Case"]["det_df"], precise_results)
        self.assertFalse(any("Inputs have changed" in item.value for item in app.warning))
        for precise_chart, rounded_chart in zip(precise_traces, traces(), strict=True):
            for precise, rounded in zip(precise_chart, rounded_chart, strict=True):
                self.assertEqual(precise["x"], rounded["x"])
                self.assertEqual(precise["y"], rounded["y"])
                self.assertTrue(all(int(label.replace("$", "").replace(",", "")) % 10_000 == 0
                                    for label in rounded["customdata"]))
        rounded_text = next(item.value for item in app.markdown if "FY2027 cash inflows" in item.value)
        self.assertIn(r"\$183,456.00", precise_text)
        self.assertIn(r"\$180,000", rounded_text)
        self.assertIn('class="cashflow-amount">$180,000</td>', cashflow_table())
        app.toggle(key="round_result_amounts").set_value(False).run()
        self.assertFalse(app.exception)
        self.assertEqual(traces(), precise_traces)
        self.assertTrue(any(item.value == precise_text for item in app.markdown))

    def test_clear_resets_saved_results_upload_and_sidebar_controls(self):
        app = AppTest.from_file(str(APP), default_timeout=30)
        app.session_state["projection_years"] = 5
        app.run()

        def click(label):
            next(item for item in app.button if item.label == label).click().run()
            self.assertFalse(app.exception)

        next(item for item in app.radio if item.label == "Simulation Depth").set_value("Fast").run()
        app.text_input(key="person1_annual_income_input").set_value("$286,451.75")
        click("Apply Inputs")
        click("Run Simulation")
        app.text_input(key="save_result_name_input").set_value("Before clear")
        click("Save Current Results")
        app.toggle(key="round_result_amounts").set_value(True).run()
        app.get("file_uploader")[0].set_value(("scratch.xlsx", b"test", "application/octet-stream")).run()
        click("Clear This Session")
        self.assertFalse(app.toggle(key="round_result_amounts").value)
        self.assertEqual(app.selectbox(key="active_result_set_name_selector").value, "Current Results")
        self.assertEqual(app.selectbox(key="active_result_set_name_selector").options, ["Current Results"])
        self.assertFalse(app.get("file_uploader")[0].value)
        self.assertEqual(next(item.value for item in app.text_input if item.label == "Save Current Results As"), "")
        self.assertEqual(next(item.value for item in app.text_input if item.label == "Annual Income"), "$120,000")
        self.assertIsNone(app.session_state["comparison_results"])

        workbook = io.BytesIO()
        pd.DataFrame([("person1_annual_income", 240_500.25)], columns=["input_name", "input_value"]).to_excel(
            workbook, sheet_name="inputs", index=False,
        )
        app.get("file_uploader")[0].set_value(("after-clear.xlsx", workbook.getvalue(),
                                              "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")).run()
        click("Apply Uploaded Input")
        self.assertFalse(app.error)
        self.assertEqual(app.session_state["person1_annual_income"], 240_500.25)

    def test_invalid_currency_preserves_previous_value_and_blocks_run(self):
        app = AppTest.from_file(str(APP), default_timeout=30)
        app.session_state["projection_years"] = 5
        app.run()
        previous = app.session_state["person1_annual_income"]
        for invalid_value in ("not a number", "NaN", "inf", "1e309", "-", "$120,000$195,000", "$12,34"):
            with self.subTest(value=invalid_value):
                app.text_input(key="person1_annual_income_input").set_value(invalid_value)
                next(item for item in app.button if item.label == "Apply Inputs").click().run()
                self.assertFalse(app.exception)
                self.assertEqual(app.session_state["person1_annual_income"], previous)
                self.assertTrue(any("Annual Income: Enter a valid number" in item.value for item in app.error))
        next(item for item in app.button if item.label == "Run Simulation").click().run()
        self.assertFalse(app.exception)
        self.assertIsNone(app.session_state["comparison_results"])
        self.assertTrue(any("Correct the highlighted inputs" in item.value for item in app.error))

        app.text_input(key="person1_annual_income_input").set_value("$248,000")
        next(item for item in app.button if item.label == "Apply Inputs").click().run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertEqual(app.session_state["person1_annual_income"], 248_000.0)

    def test_snapshot_selection_follows_save_rerun_rename_and_delete(self):
        app = AppTest.from_file(str(APP), default_timeout=30)
        app.session_state["projection_years"] = 5
        app.run()
        next(item for item in app.radio if item.label == "Simulation Depth").set_value("Fast").run()

        def click(label):
            next(item for item in app.button if item.label == label).click().run()
            self.assertFalse(app.exception)

        def assert_selected(name):
            self.assertEqual(app.selectbox(key="active_result_set_name_selector").value, name)
            self.assertEqual(app.session_state["active_result_set_name"], name)

        click("Run Simulation")
        previous = app.session_state["person1_annual_income"]
        app.text_input(key="save_result_name_input").set_value("Baseline snapshot")
        click("Save Current Results")
        assert_selected("Baseline snapshot")

        app.text_input(key="person1_annual_income_input").set_value("NaN")
        click("Apply Inputs")
        click("Run Simulation")
        assert_selected("Baseline snapshot")
        self.assertEqual(
            app.session_state["comparison_results"]["Base Case"]["inputs"]["person1_annual_income"],
            previous,
        )

        app.text_input(key="person1_annual_income_input").set_value("$248,000")
        click("Apply Inputs")
        assert_selected("Baseline snapshot")
        click("Run Simulation")
        assert_selected("Current Results")
        self.assertEqual(app.session_state["comparison_results"]["Base Case"]["inputs"]["person1_annual_income"], 248_000.0)
        click("Save Current Results")
        self.assertTrue(any("That result name already exists" in item.value for item in app.error))
        assert_selected("Current Results")
        saved = app.session_state["saved_result_sets"]["Baseline snapshot"]
        self.assertEqual(saved["comparison_results"]["Base Case"]["inputs"]["person1_annual_income"], previous)

        app.selectbox(key="active_result_set_name_selector").select("Baseline snapshot").run()
        assert_selected("Baseline snapshot")
        app.text_input(key="rename_result_name_input").set_value("Renamed snapshot")
        click("Rename Saved Result")
        assert_selected("Renamed snapshot")
        click("Delete Selected Saved Result")
        assert_selected("Current Results")
        self.assertEqual(app.selectbox(key="active_result_set_name_selector").options, ["Current Results", "Client Base Scenario"])

    def test_named_expense_scenario_compares_with_latest_successful_client_baseline(self):
        app = AppTest.from_file(str(APP), default_timeout=60)
        app.session_state["projection_years"] = 3
        app.run()
        for label, value in (("Simulation Depth", "Fast"), ("View Mode", "Client View")):
            next(item for item in app.radio if item.label == label).set_value(value).run()

        def click(label):
            next(item for item in app.button if item.label == label).click().run()
            self.assertFalse(app.exception)

        def baseline():
            return app.session_state["client_base_result_bundle"]["comparison_results"]["Base Case"]["det_df"]

        def overlays():
            return [
                [trace for trace in json.loads(chart.proto.spec)["data"] if trace.get("name") == "Client Base Scenario"]
                for chart in app.get("plotly_chart")
            ]

        click("Run Simulation")
        original = baseline().copy()
        self.assertTrue(all(not traces for traces in overlays()))
        app.button(key="input_stage_scenario").click().run()
        app.radio(key="scenario_identity").set_value("named").run()
        click("Apply Inputs")
        self.assertTrue(any("Enter a name" in err.value for err in app.error))
        app.text_input(key="report_title_input").set_value("House and family support")
        click("Apply Inputs")

        app.button(key="input_stage_your_plan").click().run()
        next(item for item in app.selectbox if item.label == "Detail area").set_value("large_expenses").run()

        def apply_expense_grid(*, added=(), edited=None, deleted=()):
            version = app.session_state["large_expense_editor_version"]
            app.session_state[f"large_expenses_editor_{version}"] = {
                "added_rows": list(added), "edited_rows": edited or {}, "deleted_rows": list(deleted),
            }
            click("Apply Inputs")

        house = {"financial_year": 2028, "amount": 10_000_000.25, "note": "House"}
        gift = {"financial_year": 2028, "amount": 250.25, "note": "Gift"}
        apply_expense_grid(added=[house, {**gift, "financial_year": 2028.5, "amount": -100}])
        self.assertTrue(any("Row 2" in item.value for item in app.error))
        self.assertFalse(app.session_state["large_expenses"])
        apply_expense_grid(added=[house, gift])
        self.assertEqual(app.session_state["large_expenses"], [house, gift])
        receipt = next(item.value for item in app.markdown if 'class="expense-receipt"' in item.value)
        self.assertIn("Saved expenses: 2 · with notes: 2", receipt)
        self.assertIn("FY2028 · 2 items</dt><dd>$10,000,250.50", receipt)
        click("Run Simulation")
        named = app.session_state["comparison_results"]["Base Case"]
        self.assertEqual(named["inputs"]["report_title"], "House and family support")
        self.assertEqual(named["det_df"]["one_off_spending"].tolist(), [0, 10_000_250.50, 0])
        self.assertEqual(named["det_df"]["recurring_spending"].tolist(), original["recurring_spending"].tolist())
        self.assertGreater(named["det_df"]["unmet_shortfall"].iloc[1], 0)
        self.assertEqual(named["failure_prob_df"]["failure_probability"].iloc[1], 1)
        pd.testing.assert_frame_equal(original, baseline())
        self.assertEqual([len(traces) for traces in overlays()], [1, 1, 1])

        app.button(key="input_stage_scenario").click().run()
        app.radio(key="scenario_identity").set_value("base").run()
        click("Apply Inputs")
        click("Run Simulation")
        pd.testing.assert_frame_equal(named["det_df"], baseline())
        self.assertTrue(all(not traces for traces in overlays()))

        app.radio(key="scenario_identity").set_value("named").run()
        app.text_input(key="report_title_input").set_value("Non-overlapping years")
        click("Apply Inputs")
        app.session_state["start_financial_year"] = 2090
        click("Run Simulation")
        self.assertTrue(any("no financial years in common" in item.value for item in app.info))
        self.assertTrue(all(not traces for traces in overlays()))
        self.assertEqual(baseline()["financial_year_end"].tolist(), [2027, 2028, 2029])

        app.button(key="input_stage_your_plan").click().run()
        next(item for item in app.selectbox if item.label == "Detail area").set_value("large_expenses").run()
        apply_expense_grid(edited={1: {"amount": 500.75, "note": "Updated gift"}}, deleted=[0])
        self.assertEqual(app.session_state["large_expenses"], [{**gift, "amount": 500.75, "note": "Updated gift"}])
        click("Apply Inputs")
        self.assertEqual(len(app.session_state["large_expenses"]), 1)

    def test_expense_grid_bulk_edit_rejects_bad_rows_and_preserves_the_last_run(self):
        app = AppTest.from_file(str(APP), default_timeout=60)
        app.session_state["projection_years"] = 3
        app.run()
        next(item for item in app.radio if item.label == "Simulation Depth").set_value("Fast").run()
        app.button(key="input_stage_your_plan").click().run()
        next(item for item in app.selectbox if item.label == "Detail area").set_value("large_expenses").run()

        def click(label):
            next(item for item in app.button if item.label == label).click().run()
            self.assertFalse(app.exception)

        def draft(**edits):
            version = app.session_state["large_expense_editor_version"]
            app.session_state[f"large_expenses_editor_{version}"] = {
                "added_rows": [], "edited_rows": {}, "deleted_rows": [], **edits,
            }

        rows = [
            {"financial_year": 2028, "amount": 0.01, "note": f"Cent {index}"}
            for index in range(50)
        ]
        rows += [
            {"financial_year": 2029, "amount": 25_000.50, "note": "家庭支出" * 40},
            {"financial_year": 2030, "amount": 100_000_000, "note": "Outside projection"},
        ]
        draft(added_rows=rows)
        click("Apply Inputs")
        receipt = next(item.value for item in app.markdown if 'class="expense-receipt"' in item.value)
        self.assertIn("Saved expenses: 52 · with notes: 52", receipt)
        self.assertIn("FY2028 · 50 items</dt><dd>$0.50", receipt)
        self.assertIn("FY2030 · 1 item · Outside projection", receipt)
        click("Run Simulation")
        result = app.session_state["comparison_results"]
        actual = result["Base Case"]["det_df"]["one_off_spending"].tolist()
        self.assertEqual(actual, [0, 0.50, 25_000.50])
        self.assertIn("FY2030", " ".join(app.session_state["input_warnings_by_scenario"]["Base Case"]))

        for bad_amount in (0, -1, 0.001, 1.001, float("inf")):
            with self.subTest(amount=bad_amount):
                draft(edited_rows={0: {"amount": bad_amount}})
                click("Apply Inputs")
                self.assertTrue(any("Row 1" in item.value for item in app.error))
                self.assertTrue(any("Previously saved expenses: 52" in item.value for item in app.markdown))
                self.assertEqual(app.session_state["large_expenses"], rows)
                click("Run Simulation")
                self.assertTrue(any("Correct the highlighted inputs" in item.value for item in app.error))
                self.assertIs(app.session_state["comparison_results"], result)

        draft(added_rows=[
            {"financial_year": 2028, "amount": 1e308},
            {"financial_year": 2028, "amount": 1e308},
        ])
        click("Apply Inputs")
        self.assertTrue(any("Row 54" in item.value for item in app.error))
        self.assertEqual(app.session_state["large_expenses"], rows)

        draft(deleted_rows=list(range(len(rows))))
        click("Apply Inputs")
        click("Apply Inputs")
        click("Run Simulation")
        self.assertEqual(app.session_state["large_expenses"], [])
        self.assertTrue(any("No one-off expenses are saved." in item.value for item in app.caption))
        self.assertEqual(app.session_state["comparison_results"]["Base Case"]["det_df"]["one_off_spending"].tolist(), [0, 0, 0])

    def test_temporary_single_person_scope_preserves_second_person_inputs(self):
        app = AppTest.from_file(str(APP)).run()
        self.assertFalse(app.exception)
        app.session_state["person2_annual_income"] = 76_000.0
        app.session_state["person2_accum_super_balance"] = 310_000.0
        app.session_state["contribution_events_df"] = pd.DataFrame([{
            "financial_year": 2028, "person": "Person 2", "contribution_type": "non_concessional",
            "amount": 6_000.0,
        }])
        for enabled in (False, True, False, True):
            app.checkbox(key="module_second_person_enabled").set_value(enabled).run()
            self.assertFalse(app.exception)
            self.assertEqual(app.session_state["household_mode"], "Two People" if enabled else "One Person")
            self.assertEqual(app.session_state["person2_annual_income"], 76_000.0)
            self.assertEqual(app.session_state["person2_accum_super_balance"], 310_000.0)
            self.assertEqual(app.session_state["contribution_events_df"]["amount"].tolist(), [6_000.0])

    def test_stale_results_block_new_pdfs_and_clear_after_rerun(self):
        app = AppTest.from_file(str(APP), default_timeout=30)
        app.session_state["projection_years"] = 5
        app.run()
        next(item for item in app.radio if item.label == "View Mode").set_value("Client View").run()
        next(item for item in app.radio if item.label == "Simulation Depth").set_value("Fast").run()

        def run_simulation():
            next(item for item in app.button if item.label == "Run Simulation").click().run()
            self.assertFalse(app.exception)

        run_simulation()
        self.assertTrue(any("The base and adjusted plans have the same final wealth." in item.value for item in app.markdown))
        self.assertFalse(any("$+0" in item.value for item in app.markdown))
        self.assertFalse(any("Inputs have changed" in item.value for item in app.warning))
        self.assertTrue(any(
            'class="det-comparison-card__reference">Outside the projection (FY2042)' in item.value
            for item in app.markdown
        ))
        previous = app.session_state["comparison_results"]["Base Case"]["inputs"]["person1_annual_income"]
        next(item for item in app.text_input if item.label == "Annual Income").set_value(str(previous + 5_000))
        next(item for item in app.button if item.label == "Apply Inputs").click().run()
        self.assertTrue(any("Inputs have changed" in item.value for item in app.warning))
        self.assertFalse(any(item.label == "Prepare English and Chinese PDFs" for item in app.button))
        self.assertEqual(app.session_state["comparison_results"]["Base Case"]["inputs"]["person1_annual_income"], previous)
        run_simulation()
        self.assertFalse(any("Inputs have changed" in item.value for item in app.warning))
        self.assertTrue(any(item.label == "Prepare English and Chinese PDFs" for item in app.button))
        self.assertEqual(app.session_state["comparison_results"]["Base Case"]["inputs"]["person1_annual_income"], previous + 5_000)

        next(item for item in app.radio if item.label == "Language").set_value("🇨🇳 中文").run()
        self.assertFalse(app.exception)
        comparison_chart = json.loads(app.get("plotly_chart")[0].proto.spec)
        self.assertIn("自住房净值", [trace["name"] for trace in comparison_chart["data"]])
        self.assertTrue(any("基准方案与调整方案的期末财富相同。" in item.value for item in app.markdown))
