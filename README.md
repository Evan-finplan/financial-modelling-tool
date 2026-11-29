# Retirement Modelling Suite (Australia)

A bilingual Australian retirement modelling tool for advisers and clients. Build a household plan, compare it with alternative scenarios and explain the results through interactive charts, annual cash-flow detail and downloadable reports.

---

## 🌐 Live App

[Open the retirement modelling tool](https://financial-modelling-tool-4ea8y7mxom9xjgbpfzzbyd.streamlit.app/)

## Build and compare a plan

1. **Current Position** — Enter household details, income, opening balances, property and debt.
2. **Your Plan** — Set retirement timing and spending. Add any one-off after-tax expenses by Australian financial year, with an optional note for each expense.
3. **Scenario** — Select **Client Base Scenario** or give an alternative its own name. Review contribution schedules and CGT reform settings here.
4. **Model Settings** — Review projection assumptions and returns. Then run the simulation from the sidebar.

Each successful **Client Base Scenario** run updates the session baseline. Named scenarios preserve it and show a dashed baseline reference on the projection charts. Save individual runs as named result snapshots to revisit them during the session.

---

## 🚀 Key Features

- Deterministic projection modelling
- Monte Carlo simulation
- Dual-person modelling (Person 1 / Person 2)
- Super accumulation → pension phase
- Transfer Balance Cap (TBC) enforcement
- CGT modelling (super and non-super assets)
- Adviser View / Client View
- Excel export (inputs, assumptions, debug tables)
- Client Module controls to hide non-applicable people, super accumulation, non-super investments, residential property, discretionary trust, cash-surplus strategy and investment-debt sections while retaining saved inputs and excluding inactive modules from calculations and reports. Pension phase is always active: a zero opening pension balance represents a client who has not commenced pension yet, while future accumulation-to-pension transfer still occurs at the selected pension start age.
- One-click PDF report export with selectable charts, future outlook, milestone commentary, and chart explanations
- Strategy comparison for Base Case and Strategy A/B/C, including after-tax cashflow, retirement wealth, final wealth, failure probability, cumulative tax, advantage timing, break-even year and key risks
- Configurable asset drawdown order across cash, non-super investments, pension, accumulation super and residential property equity, with estate reserve floors
- A permanent Property page for the main residence and its principal-and-interest home loan, plus an optional residential-investment-property pool with its own principal-and-interest loan
- A separate Investment Debt module for other deductible and non-deductible investment debts, explicitly excluding the main-residence and residential-investment-property loans
- A separate Cash Surplus Strategy module for directing surplus to cash reserves, offsets, debt repayment or non-super investment, with side-by-side strategy comparison
- A separate discretionary-trust investment pool with balance, cost base, income/capital return assumptions and excluded income entered as a percentage of modelled trust income
- Three PDF detail levels: Client Summary, Advice Support Report and Technical Appendix
- Editable assumption presets
- Bilingual interface (English / 中文)

---

## 🧠 Modelling Scope

- Australian personal income tax
- Medicare levy
- Superannuation contributions & earnings tax
- Pension phase tax treatment
- Capital gains tax (average cost method)
- 2026 Budget CGT transition split, CPI-indexed cost base, capital-loss ledger, and 30% minimum-tax estimate
- Division 293 tax estimate for high-income clients
- 2026-27 SG maximum earnings base and indexed super caps
- Residential investment property cashflow and legislated negative-gearing loss quarantine
- Principal-and-interest home and residential-investment-property loans, plus other deductible and non-deductible investment debts, linked offsets, cash-surplus allocation and repayment-strategy comparison
- Discretionary trust 30% minimum-tax policy scenario (exposure draft; not enacted)
- Retirement income sustainability

---

## 🖥️ Run Locally

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Save, restore and export

- **Client File** downloads the current editable inputs, latest run, client baseline and saved snapshots in one JSON file. Restoring it replaces the active session and rebuilds results using the saved assumptions and random seed for each run with the current model. Save prepared PDFs separately.
- **Excel input workbook** transfers the editable inputs for one scenario. Excel uploads are limited to 10 MB. Macros, external links, oversized worksheets and unusually large compressed workbooks are rejected before parsing.
- **PDF reports** can be prepared in English and Chinese together. Both versions share a report reference and use the selected scenario and value basis.
- **Display precision** can be switched to the nearest A$10,000. Model calculations, chart coordinates and report exports retain their original precision.

## 🔒 Session privacy

- The app does not use a customer database to retain saved snapshots across browser sessions. **Clear This Session** removes inputs, uploads and saved results from the active session.
- A Client File can contain names and financial assumptions. It is an unencrypted JSON file. Store and share it as you would any other client record. Client File uploads are limited to 15 MB.
- Production error details are hidden from public users, while cross-site request protections remain enabled.
- Do not add secrets to the repository. Store future credentials in `.streamlit/secrets.toml` locally or in Streamlit Community Cloud secrets settings.

## Automated tests

Run the policy and projection regression suite with:

```text
python -m unittest discover -s tests -v
```

The 2026-27 policy scope, exclusions, and modelling assumptions are documented in `BUDGET_2026_NOTES.md`.

## Results experience

1. **Interactive deterministic comparison:** compare the current base plan with an adjusted deterministic path using discrete household retirement-timing, current-spending, retirement-spending and net-after-inflation return points. The base inputs are not mutated, linked pension-start ages remain linked, and separately configured pension-start ages remain independent. Equal-height comparison cards place the change prominently on the right, while the chart legend is centred below the plot.
2. **Four-part planning workspace:** Current Position, Your Plan, Scenario and Model Settings cards open focused content near the top of the sidebar. Person inputs are grouped into aligned name/age, balance/cost-base and income/cap rows.
3. **Three primary projection views:** Deterministic, Monte Carlo, and Income / Spending / Net Cash Flow remain in the main client results area. The cash-flow view separates employment income, investment income and withdrawals, spending, and taxation. Its net line is calculated before savings and investment allocations, so it represents the amount available for allocation rather than being forced close to zero. Lifecycle labels use lightweight borderless styling consistently across the main charts.
4. **Bilingual explanations:** expand the chart explanations and annual cash-flow details to see how the results were calculated. The explanations use model output directly.

## AI roadmap

Planned capabilities include a result-aware chatbox, on-demand explanations of individual fields and reports, adviser-editable English and Chinese report drafts, and optional educational or advertising-content drafts. The Python model remains the source for calculations. AI-assisted features will require privacy controls and human review before client-facing use.

See [RESULTS_AND_AI_ROADMAP.md](RESULTS_AND_AI_ROADMAP.md) for chart definitions, review checks and the staged AI roadmap.

---

## 🌏 Language Support

Use the sidebar to switch between:

- 🇬🇧 English  
- 🇨🇳 中文  

---

## ⚠️ Disclaimer

This tool is for modelling and educational purposes only.  
It does not constitute financial advice.

---

## 👤 Author

- Margaret (Yunfei) Chen
- Jinglei Zhang  
