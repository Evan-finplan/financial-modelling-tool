# Results Experience and AI Roadmap

This document describes the client-facing results in the current release, the items an adviser should review, and the planned AI features.

## Current results experience

- Step 2 includes an editable table for one-off after-tax expenses. Add, edit or remove rows and use **Apply Inputs** to save the table. Each row has a financial year, the nominal amount in that year and an optional note. Multiple expenses in one year add together. The schedule uses the household cash-flow solver, so it can cause asset withdrawals or a funding shortfall. Expenses outside the projection remain in the schedule and generate a warning. The schedule is available in the input workbook and output Excel and PDF reports.
- Step 3 contains scenario naming, the contribution schedule and the CGT reform settings. A successful Client Base Scenario run replaces the baseline for this session. A named run leaves that baseline available from the result selector. The named result's charts use a dashed reference for the key measure, such as total wealth, median Monte Carlo wealth or net cash flow before allocation. Time series align by financial year. Horizon totals use comparable periods, and selecting the client baseline hides the reference.

- Temporarily switching to one person preserves the second member's entered figures and contribution schedule for when two-person mode is restored.
- Current results remain visible after inputs change, with a rerun notice. New PDFs from those results are blocked until a successful rerun. Previously prepared reports and deliberately selected saved results retain their own data.
- The comparison card displays the actual retirement trigger year. It omits retirement wealth when that year falls outside the projection.

The client view prioritises three projection views:

1. **Deterministic plan comparison**
   - Compares the saved base plan with an adjusted deterministic path.
   - Uses discrete points for retirement timing, current spending, retirement spending and net-after-inflation return changes.
   - Does not mutate the saved base inputs.
   - Shows adjusted final wealth, base final wealth and wealth at adjusted retirement in aligned comparison cards.
   - For a named scenario, **Explain the plan comparison** shows both scenarios' year-end wealth and the signed difference at their last shared financial year. The comparison uses the saved scenario results before chart sensitivity adjustments.

2. **Monte Carlo percentile paths**
   - Shows the P50 median path and the P10–P90 range.
   - Uses the same retirement and pension-start milestones as the deterministic chart.
   - The percentile range communicates outcome uncertainty; it is not a guarantee or forecast interval.

3. **Income, spending and net cash flow**
   - Employment income is shown as positive gross employment cash flow.
   - Investment cash inflows include trust income, positive net rent, pension and other asset withdrawals, and net property sale proceeds where applicable. Non-Super earnings retained in the investment account are shown separately in the annual detail.
   - Spending includes living expenses, rental deficits and scheduled debt costs used by the cash solver. Rental interest is already included in net rent. Extra principal repayments from surplus appear under allocations.
   - Household cash taxes include employment tax and Medicare, Division 293, CGT top-ups, and applicable property and trust tax adjustments. Taxes booked inside Non-Super or Super accounts are outside this household cash-flow subtotal.
   - Expand **Check cash-flow detail by year** to review the components and trace the chart's pre-allocation balance to the post-allocation balance and modelled unfunded shortfall. The detail follows the selected present-value or future-value mode.
   - The same panel identifies the first deterministic funding gap after available withdrawals, if it reaches a cent when rounded in dollars of that year. Pick a later year to see how much pre-allocation cash flow changed and which two cash-flow items contributed most.

## Local regression checks

- Excel input workbooks apply language and simulation depth before the sidebar renders, and refresh form controls so earlier widget values cannot overwrite imported data. A model-level import test checked 34 workbook fields, a contribution schedule, a nine-year forecast and 350 simulations. The browser verified saving and reopening a snapshot after a second run with different income.
- The November 29 browser check completed the upload-to-results workflow with the Chinese test workbook. The upload applied 34 fields and selected Chinese and 350 simulations. FY2027 cash inflows were A$454,435.62 on the saved snapshot and A$485,547.12 after increasing one salary and rerunning. Reopening the snapshot restored A$454,435.62. The cash-flow chart can extend its axis to show milestones outside the forecast, leaving blank space beyond the last projected year.
- The sidebar can show selected result amounts to the nearest A$10,000. The setting affects on-screen summaries, chart tooltips, and cash-flow details. Calculations, chart coordinates, and PDF and Excel export formatting retain their original precision. Displayed components are rounded individually, so they may differ from the rounded total.
- Invalid amounts and percentages show a field-level message and retain the previous valid value. Correct the highlighted input before running a new projection.
- A successful simulation selects Current Results. Saving and renaming select the saved snapshot immediately, and deleting it returns to Current Results.
- The November 27, 2026 run passed all 80 automated tests. In a separate browser session, a synthetic household's FY2027 cash inflows changed from $308,000 to $328,000 after a rerun. Reopening the saved snapshot still showed $308,000. Invalid input was checked in both English and Chinese.

### November 28, 2026 end-to-end test

- All 80 automated tests passed. Browser checks covered early retirement with zero opening pension, a couple with a 13-year age gap and an investment property loan, saved snapshots, and the 0.0% and 100.0% Monte Carlo cases. Each extreme used 300 simulations.
- The single client's wages stopped in FY2030. Non-super withdrawals contributed to funding through FY2032, and about $1.16 million transferred to pension in FY2033.
- Turning off the investment property reduced FY2027 spending and scheduled debt payments from $119,000 to $90,000. Investment-property cash flow, loan balance and equity were zero across the projection. The remaining “Property equity” series represented the main residence. The new reports excluded the investment-property module and loan.
- English and Chinese PDF pairs agreed on the report reference, value basis and extracted monetary figures. A saved snapshot and the latest run retained their own salary assumptions when generating present-value reports. The future-value report used the indexed salary for the retirement-year comparison.
- Follow-up fixes: the PDF distinguishes unchanged wealth from totals that round to the same amount. The deterministic comparison states when final wealth is equal and hides zero-difference arrows. The legend identifies home equity or investment property equity when only one is present, and follows the selected interface language for existing results.

### Follow-up stability test

The full suite passed all 81 tests. Five additional synthetic cases each ran 300 simulations through the Streamlit app and generated matching English and Chinese PDFs. The test compared the report reference, value basis, and extracted monetary figures.

| Case | Result checked |
| --- | --- |
| Young high earner with a mortgage offset | The $640,000 home loan fell to $623,000 in the first year, and wages stopped at the modelled retirement age. |
| Near-retirement couple with substantial Super, a trust, and investment debt | The later pension transfer and modelled trust minimum tax appeared in the projection. |
| Already retired single client with an existing pension | First-year minimum drawdown was $62,500, with no new transfer into pension. |
| Investment property with a rental loss and no main residence | The model carried a $22,720 rental loss into its loss pool in the first year. |
| No assets or debt and a spending shortfall | All 300 simulations recorded a shortfall. The bilingual reports showed $0 wealth in the first and last projection years. |

Browser checks confirmed that a higher retirement-spending assumption still shows a negative wealth difference, resetting restores the equal-wealth wording, the home and rental-property labels switch with the asset mix, and changing the interface language translates the comparison without a new simulation.

### A$10,000 display and chart layout regression

Five additional synthetic cases each ran 300 simulations with the rounded display enabled and disabled. The cases covered A$4,999 and A$5,000 funding gaps, a high-wealth trust household displayed in present value, a household with rental property and multiple debts, and a five-year forecast ending before retirement. The switch preserved the model results, success rates, chart coordinates, and saved snapshot data. Both PDF languages were generated for each case.

Desktop browser screenshots verified the English and Chinese layouts, negative cash-flow labels, and rounded annual cash-flow tables. Adjacent retirement and pension years initially produced overlapping labels on the three primary charts. The labels now use separate rows. In the reproduced browser case they have 6 pixels between rows and 27 pixels between the title and the first row. The full suite passed all 83 tests.

### November 29, 2026 stability checks

- Five-year projections keep retirement and pension markers within the plotted years. An in-range FY2030 marker remains visible, and all three primary charts end at the last projected year.
- Saving a new run under an existing snapshot name shows a warning and preserves the original. The browser confirmed the old snapshot retained A$255,000 of first-year cash inflows after another run. Malformed numeric text such as `$120,000$195,000` is rejected while the last valid input is retained.
- In present-value mode, the scenario comparison uses each scenario's inflation assumption. The deterministic asset breakdown also discounts home and investment property equity so that the bars and wealth paths use the same basis.
- Workbook imports reject negative or fractional random seeds. Seed zero produces reproducible results. Disabled upload buttons remain readable, and the four input stage cards share the same height within each row.
- Clear This Session resets the input widgets, uploader, result selector, saved snapshots and rounding toggle while retaining the interface language. In the browser, the cleared session accepted a new A$244,100.50 salary and produced A$304,100.50 of first-year household cash inflows.

### Invalid input and extreme-value tests

- Checked numeric boundaries in the browser, Excel import and model validation. Age 27 with retirement age 15 is rejected. Age 72 with actual retirement age 65 still runs. Excel reports fractional ages and out-of-range horizons without applying the other cells from that attempt.
- The interactive forecast accepts 1 to 120 years. A million-year request is rejected before model allocation. Both allowed endpoints were exercised with synthetic inputs, including a deliberately unrealistic final age for the long-horizon software test.
- Tested non-finite income and contributions, negative spending, a return of -100%, a cost base above the balance, and a home loan repayment below interest. All triggered validation. Also ran zero assets and A$2 million spending, and A$10 million earnings with A$50 million invested.
- A 1e308 salary previously generated non-finite tax and cash-flow values. New runs stop before replacing any existing results if projection data overflows. Browser screenshots confirmed that the error appears directly below the four input cards, those cards retain their regular height, and changing the amount back allows simulation and bilingual report export.
- The sidebar marks out-of-range and fractional ages, negative monetary inputs, and conflicts between past retirement and current employment income in red. Rejected values leave the previous accepted input in use. A client who has already retired can enter their actual retirement age with zero employment income.
- Workbook import checks duplicate input keys and validates optional contribution and preset worksheets before applying any changes. Contribution errors identify the worksheet row. The FY2028 regression confirmed that two contributions entered as `2028FY` and `2028.0` were both applied, totalling A$3,500.75 in the projection.
- All three main charts shorten long milestone names and align edge labels inward. The full name is available on hover. The browser reproduced clipping with a synthetic 170-character name and verified that labels fit after the fix.
- The browser exercised the one-year forecast with a 72-year-old client who retired at 65. Short charts now label only actual projected years, and single-year paths use visible points.

### Follow-up sensitivity and layout checks

- Tested a synthetic A$2 billion salary. Three-year delayed retirement produced an A$86.06 billion adjusted final wealth and an A$13.26 billion difference. With the sidebar open, the 1,280-pixel browser showed three equal-height cards in one row. At 1,050 pixels the cards stacked, and at both sizes the full amounts remained visible.
- The base deterministic comparison preserves a −99.5% capital return exactly. The sensitivity controls omit changes that would take capital returns to −100% or below, or move a planned retirement past the model's age limits. Past retirement dates are held fixed, and zero spending displays a disabled adjustment when there are no other percentage-based values.
- Two client records sharing a display name keep both sets of milestones, including when the four events fall in one year.

### One-off expense table stress checks

- A single submission added 52 rows. Fifty one-cent expenses totalled A$0.50 in FY2028, the next year used only its scheduled expense, and an out-of-projection row produced a warning. Deleting every row and applying twice left no scheduled expenses.
- Zero, negative, sub-cent and non-finite amounts, and a same-year sum that overflowed, were rejected. A rejected grid retained the last accepted inputs and blocked a fresh run until the table was corrected and applied.
- Browser checks covered correcting an invalid row, a A$123,456,789.99 expense, a long Chinese note and results at 1,050 pixels. The cash-flow table displayed the full amount and corresponding funding shortfall. All 98 automated tests passed.
- After applying the expense table, the sidebar shows the accepted row count, note count and exact total for each financial year. The receipt identifies out-of-projection years and keeps showing the last accepted values if an edit fails validation. Use Tab to commit the final cell before applying. The bilingual PDF labels scheduled amounts as dollars of the year paid.
- The input workbook restores one scenario's editable inputs. **Client File** exports the current inputs, latest run, client baseline and named saved result sets to one JSON file. Restore rebuilds results with the current model using each saved run's own assumptions and random seed. It replaces the active session after validation. Download prepared PDFs separately. The JSON file can contain client names and financial assumptions and should be stored securely.
- The release regression verified that restoring a browser-downloaded archive in a fresh test session reproduced deterministic results and 300 Monte Carlo paths. It also checked that malformed archives leave the current results in place.

## Adviser review checklist

Before using the output with a client, confirm:

- household names, ages, retirement ages and pension-start ages;
- opening balances and matching cost bases;
- employment income and its retirement-year cessation;
- current and retirement spending assumptions;
- property, trust, debt and optional-module scope;
- investment-return, inflation and volatility assumptions;
- tax, Division 293, trust and CGT warnings;
- the source of material investment withdrawals or asset-sale proceeds;
- whether scheduled debt payments reconcile to the intended cash-flow interpretation;
- deterministic and Monte Carlo results are shown in the intended present-value or future-value mode;
- all client-facing explanations remain modelling information rather than personal financial advice.

## Results chat and AI roadmap

### Stage 1 — Structured explanations

The client results page includes on-demand English and Chinese explanations for the deterministic comparison, Monte Carlo percentiles, and annual cash-flow drivers. These explanations use the displayed projection values and work without an external AI service.

- Explain movements already calculated by the model.
- Summarise major retirement milestones, cash-flow changes and risk factors.
- Cite the model fields used for each statement.
- Offer plain-English and Chinese explanations without changing any calculation.

### Stage 2 — Result-aware chatbot

The chat preselects AI explanations and natural dialogue in Settings. Users explicitly activate sharing with **Enable AI** in the chat window. Natural dialogue sends the current question, up to three recent turns and relevant calculated facts. Users can restrict the sharing to standard labels and model figures by turning off natural dialogue. The assistant can read only results through a fixed lookup and has no access to files, source code, secrets or model-editing tools. Strategy answers propose household-specific comparisons and distinguish them from scenarios that have already been run. The app inserts verified amounts and displays the sources directly. Changing results, language or value display clears the conversation. If OpenAI is disabled, unavailable or the session limit is reached, supported questions still receive a local model answer.

- Answer questions about the currently displayed result set.
- Open the chat from any of the three main client charts or a selected cash-flow year. The current PDF export panel offers one report chat entry with a choice of retirement outlook or funding gaps.
- For relevant questions, include curated Australian education from MoneySmart, ATO, AustralianSuper and Services Australia. The chat links to the original pages and separates public guidance from model results.
- Compare two named financial years in the cash-flow projection, including non-adjacent years. The chat answers stand-alone percentile definitions and reports dates outside the projection locally.
- Compare the active named plan with the client baseline on first funding gaps and ending wealth. For a shared financial year, compare net cash flow, funding gaps and simulated wealth percentiles. Simulation success rates are compared when the projection years match. Single-year questions can show median simulated wealth alongside annual cash flow. Matching displayed percentiles are explained using the model's underlying balances.
- Explain the difference between year-end wealth and available cash using the projected home equity, cash, investment and Super balances, alongside any bills the model could not fund.
- Compare the base plan with deterministic alternatives and saved scenarios.
- Explain why a chart changed after an input changed.
- Refuse to invent missing assumptions or calculate outside the modelling engine.
- Keep clear boundaries between education, modelling assistance and regulated personal advice.

### Stage 3 — Explain the existing client report

The PDF export can prepare English and Chinese copies together with a shared report reference, a summary of the selected assumptions and value basis, and model-based readings. The written outlook includes the first deterministic funding gap, a year-over-year cash-flow change with its largest drivers, and a named-scenario wealth comparison when the client baseline is available. The cash-flow example uses the first funding-gap year if it has a prior projected year, otherwise the retirement spending transition or the last projected year. The written outlook is included even when no charts are selected. Prepared files retain the results shown at export and remain available in the current session. Download both files for durable retention.

- Explain the current report's outlook and funding-gap sections using calculated results.
- Defer interpretation of historical PDFs. Their numbers and assumptions are snapshots of earlier runs.
- Defer AI drafting of full bilingual reports while the report explanation workflow is evaluated.

### Stage 4 — Educational and advertising-content drafts

- Draft educational articles, social posts, campaign concepts or advertising copy based on approved topics and product positioning.
- Avoid inserting client data into marketing content.
- Require adviser and compliance review before anything is published or sent externally.
- Keep performance claims, projections and disclaimers traceable to approved source material.

## AI design guardrails

- The Python model is the sole source of calculations; AI explains outputs but does not replace the engine.
- Only the minimum required result fields should be sent to an external AI service.
- Personally identifiable and financial data require explicit handling rules and appropriate consent.
- API keys must remain server-side and must never be stored in exported workbooks, browser state or client-visible code.
- Generated explanations, reports and advertising drafts require human review.
- AI output must clearly disclose uncertainty and the modelling-only nature of the tool.
- Prompt and response logging, retention and deletion controls must be defined before production use.

## Suggested implementation order

1. Define a structured, redacted result-summary payload.
2. Add deterministic, testable explanation templates without an external API.
3. Add an optional external AI explanation service behind a feature flag.
4. Evaluate explanation accuracy, privacy leakage and advice-boundary compliance.
5. Add the result-aware chatbot.
6. Verify chart and report explanations in client workflows.
7. Add separately governed educational and advertising-content workflows.

## Client interface scope

Keep the three main charts in Client View and the detailed charts in Adviser View. The chat explains possible model changes. Clients and advisers apply those changes through the input controls.

Clients can also preview and confirm isolated comparisons for a different retirement age or a one-off expense. The chat uses the selected scenario's exact inputs, keeps the original editable inputs and results, and offers an optional market comparison using the same Monte Carlo seed. The chat's settings show provider-reported token counts by question for local evaluation.

The chat also answers common questions about Australian Super access in English and Chinese. It links directly to ATO guidance on ordinary access, limited early-release grounds and the Departing Australia superannuation payment (DASP). These standalone questions use published rules and can be answered with AI off. A projected withdrawal year reflects the model and does not determine a client's legal eligibility.
