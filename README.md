# Retirement Modelling Suite (Australia)

A bilingual Australian retirement modelling tool for advisers and clients. Build a household plan, compare it with alternative scenarios and explain the results through interactive charts, annual cash-flow detail and downloadable reports.

---

## 🌐 Live App

[Open the retirement modelling tool](https://financial-modelling-tool-4ea8y7mxom9xjgbpfzzbyd.streamlit.app/)

## Latest release · 6 December 2026

- The results chat explains retirement cash flow in English or Chinese, including when household wages end, when the projection first draws on Super, and which funds cover bills in between.
- Compare retirement ages, one-off purchases and changes to annual spending in the chat. Monte Carlo follow-ups report the timing and typical size of the first unpaid bill for the selected trial.
- Download the chat transcript or export matching English and Chinese PDFs. The chat can answer from the calculated results locally. Natural dialogue requires an OpenAI key on the host and explicit activation in the chat.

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

Use **Open chat** in the lower-right corner after running the model. The floating window can expand, shrink, and minimise while keeping the conversation for the current results. It covers the first projected funding shortfall, year-over-year cash flow, and the difference from the client base scenario. Select a suggested question or enter a financial year for cash-flow detail. Each amount comes from the displayed projection and uses its current value and rounding settings.

**Review the household and all three charts** combines opening balances, annual cash flow, deterministic wealth and Monte Carlo results. To test an alternative in the chat, ask, for example, “What if Person 2 retires two years earlier?” or “What if we spend A$100,000 in FY2030?” The chat asks for any missing person or year. After reviewing the preview, click **Run comparison** to compare end-of-projection wealth and the first funding gap. **Run with Monte Carlo** also compares the share of runs without a funding gap using the same simulation count and random seed. These comparisons use a copy of the displayed plan and leave the original inputs and saved results intact.

The chat keeps track of the selected person and can answer follow-ups about Super access and selected person-level projection figures. Visit the linked ATO guidance to check the public rules. The modelled pension start age is an assumption. After testing a one-off expense, you can ask “Move it to FY2032” and confirm a new comparison. When the adjusted plan leaves bills unpaid, the chat shows the amount in the first affected year separately from end-of-projection wealth.

Use the download icon in the chat header to save the current conversation as a UTF-8 text file. The export includes the scenario, value basis, questions, replies and available source labels. It may contain client information typed into the chat.

The panel works with local model explanations by default. For a local OpenAI trial, create a project API key and add it to the Git-ignored `.streamlit/secrets.toml` as shown below. Alternatively, supply the server environment variable `OPENAI_API_KEY`. The optional `OPENAI_MODEL` environment variable overrides the configured model, which defaults to `gpt-6.1-terra`.

```toml
[openai]
api_key = ""
model = "gpt-6.1-terra"
```

Run `python -m result_chat` from the project directory to verify the key, model access and response format with one synthetic request. Restart Streamlit after creating the secrets file, then run a synthetic scenario. AI explanations and natural dialogue are preselected in the chat settings. Click **Enable AI** in the chat window to start sharing. Basic explanations send only the relevant numerical facts and standard labels. Natural dialogue sends the current question, up to three recent natural dialogue turns and a relevant calculated result. It can discuss which household-specific scenarios to test, with verified values inserted by the app. Switching result sets clears the chat context. Turning off natural dialogue discards the history eligible for transmission. The assistant has no access to project files, raw inputs, secrets or model-editing tools. Free text can contain sensitive information. Requests use `store: false`. Review [provider data retention](https://developers.openai.com/api/docs/guides/your-data) before a real-client trial.

If an AI request fails, Streamlit logs the failure category. Questions that match an available result still show the model figures. A funding-gap lookup distinguishes a covered year, a fully covered deterministic projection and an actual shortfall.

Chat settings show the latest ten AI questions' combined input, output and cached-input token counts, plus the model name and number of API calls reporting usage. The usage list contains counts only and clears when the chat changes result sets. Scenario calculations and standard rules explained locally do not use API tokens.

Retirement-age previews keep the modelled Super pension start ages. Before a question is sent to OpenAI, names that match the plan's name fields are replaced with person labels. The locally visible transcript keeps the original wording.

Changing the interface language, chart rounding, or present/future value display keeps the transcript for the current result. Earlier replies keep their original wording. The chat and export mark replies written under a different value display. New calculations use the current display, and switching to a different result starts a new conversation.

For a purchase near retirement, the chat can discuss keeping the money available and ask which financial year to use for the first comparison. After testing the same purchase in two years, ask which leaves more money on hand. The chat compares both balances at the end of the later purchase year, then explains how each purchase was funded in its own year. You can ask for the exact difference as an immediate follow-up or name both financial years after discussing other changes. If a year has several tested amounts, reply with the amount to use for both years. A year without a confirmed purchase test at that amount needs its own run.

Questions about how your household could prepare for a weak market at retirement use the current projection when AI is enabled. General questions about why early losses matter can still show an educational worked example.

To test a recurring budget, ask “What if we spend A$20,000 less each year in retirement?” The chat distinguishes a change by an amount from a new annual total, and asks whether to use the pre-retirement or retirement budget when it is unclear.

The preview can combine one retirement adjustment with one spending adjustment. For example, “如果人物 2 提早两年退休，而且退休后每年少花两万澳元呢？” lists both changes before confirmation. Standard written Chinese amounts such as “五十万澳元” also work.

After running a combined change, ask “Which change had a bigger impact?” and confirm the two separate tests. To explore timing, ask “What is the earliest Person 2 can retire without a funding gap?” The model searches from the current age through the planned age or projection end, using fixed returns. Then ask “Would that age work in Monte Carlo?” to preview a market comparison for the age the search found.

Ask “What is the earliest Person 2 can retire if at least 95% of simulated paths cover all planned bills?” for a market search. Each tested age uses the same number of simulations and random seed as the displayed plan. The first qualifying age is based on exact success counts, and the result identifies the previous age's result when one was tested. No qualifying age means none of the ages within the displayed search range met the target.

After running a market search, ask “Change the target to 99%” or “Extend the search to age 65.” The preview carries forward the other conditions from the last executed search. A proposed change takes effect only when confirmed.

Ask “What is the most I can spend in retirement while at least 95% of simulations cover all planned bills?” The preview shows the range and increment for 21 trial budgets in starting-year dollars. Confirmation runs budgets from highest to lowest, using the displayed plan's seed and simulation count. The answer reports the highest qualifying tested budget and identifies when it is the upper end of the tested range.

The planner-style discussion separates the budget switch, the end of household wages, and the first modelled Super withdrawal. An extra Super withdrawal can occur before regular pension payments, and one member can draw on Super while the other still earns wages. When asked how the household pays bills after wages end, the chat uses the recorded cash movements and identifies any unpaid bills in the years discussed. A new model run with different inputs or a different seed starts a fresh discussion for that result. Refer back to a previously tested purchase by its financial year to revisit its cash-flow impact. A retirement-date comparison shows cash flow from the first affected year so a delayed retirement includes the additional wages. When both scenarios have Monte Carlo results, the chat compares the share of paths that cover projected bills. The session allows up to 32 AI questions. Calculations and local explanations remain available after that limit.

The chat answers combined chart questions with a single reading. Model evidence and worked examples are expandable. The annual cash-flow tooltip shows the amount needed from assets or other funding separately from bills still unpaid. The financial-year shortcuts open the detailed table at retirement, the end of wages, or the first funding gap. The client PDF cover highlights bill coverage, the years that need funding and the largest tested change in ending wealth.

Questions about living costs after wages stop use the projected withdrawal sources and years covered. A fresh simulation keeps one first unpaid-bill year and amount per failed path. The chat reports how many paths ran short, how many first ran short by the midpoint year, and the median first unpaid amount using the selected dollar basis. Ask about an adjusted trial after running it with Monte Carlo to get that trial's figures. A requested deductible Super contribution is modelled at the stated amount within the modelled standard cap. Retirement trials show the year with the largest unpaid bills or, if bills are covered, the largest increase in asset funding relative to the original plan.

After a purchase trial, a relative timing follow-up can reuse its amount and financial year. Funding questions compare actual modeled withdrawals with the original plan. If the customer cares most about cash on hand, the chat compares the withdrawals and accessible assets in the purchase years. Property-sale answers separate modeled investment-property proceeds from the value of the main home. Cash-runway questions estimate how many months opening cash can cover regular first-year living costs, without counting investment sales or Super. The chat can also read cash and non-Super balances at the start, the first year without wages or a named financial year. A simple share-price fall uses the stated or just-discussed balance date and purchasing-power basis. It applies to the stated share of non-Super investments and leaves cash unchanged. Follow-up questions can revise the price fall or share allocation. A purchasing-power follow-up applies to the post-fall balance unless it explicitly asks for the pre-fall balance. If the financial year is ambiguous or outside the forecast, the chat keeps the shock assumptions while the user specifies another year. After a result, a short date follow-up can reuse the same assumptions at another financial year or switch between its opening and ending balances. The user can also switch the same calculation between nominal and today's dollars. Retirement-relative balance requests are tied to the actual financial year in the projection before handling relative date follow-ups. The estimate holds other investments fixed, excludes trading costs and tax, and does not rerun the projection. The chat identifies the year with the largest recorded draw and can answer what funded that year. It distinguishes actual asset drawdowns and property-sale proceeds from bills that remain unpaid. It can separately find the year with the largest gap between ordinary income and planned bills before funding from assets, including in today's dollars when requested. Everyday budget questions can show the first-year monthly surplus, compare living costs before and after the retirement budget starts in today's dollars, or annualise a weekly or monthly saving. A recurring spending what-if is previewed as a change to the annual budget and still needs confirmation. The chat can also show projected end wealth in both future dollars and today's purchasing power.

The chat includes reviewed retirement education from Moneysmart, the ATO, Services Australia, AustralianSuper, ASFA, the ABS, and retirement withdrawal research. Everyday questions can explain FIRE and the 25-times shortcut, why a market fall matters more when withdrawing, cash buckets, spending guardrails, regular Super income, lifetime annuities, longevity, and options when selling a home. The source links accompany the answers. The ASFA examples identify the June 2026 quarter and household type. The FIRE estimate uses the selected plan’s regular retirement budget in today's dollars and assumes investments cover it all. These educational examples do not run or change a household scenario. Customers can also choose their own first-year withdrawal rate, compare up to three rates, and ask a short rate follow-up using the same spending or starting investment balance. With an explicit starting balance, the chat can show the first-year withdrawal and its monthly equivalent. A part-time budget illustration compares regular retirement living costs with the take-home pay the customer supplies and can compare with stopping work altogether. It excludes investment growth, other income, loan payments and one-off costs. Questions about drawing Super while working explain the ATO transition-to-retirement rules, with simple follow-ups for a different age and full-financial-year examples based on the entered TTR balance or payment target.

Questions remain in the conversation while the AI response runs in the background, including when the chat window is resized or minimised. If OpenAI times out or returns an unusable answer, **Retry explanation** runs the original lookup again and updates the same reply. The retry is available in the AI mode and value display used to ask the question, subject to the session limit. A request for specific dollar examples can compare household cash flow, salary, recurring spending, one-off purchases, retirement timing, Super contributions, loan interest, rental or trust income, and lower investment growth where those inputs apply. Comparisons use the displayed plan as their starting point. They distinguish cash before asset withdrawals or property sales from bills left unpaid, and they show the effect on year-end accessible assets and final wealth. These worked examples use fixed returns. Use the scenario preview to confirm a custom amount and optionally rerun Monte Carlo. The Super tax example assumes deduction eligibility.

After a retirement budget search, ask “Use steps of A$1,000” to refine the range between the best qualifying budget and the next budget above it when available. Ask “Change the target to 99%” to search the original range using the new threshold. Both changes require preview and confirmation.

After confirming two different adjustments against the same plan, ask “Compare the last two tests.” The answer compares ending wealth and the first funding gap. It also includes the simulated success rates if both tests included Monte Carlo.

The chat explains results in everyday language and uses verified amounts from the selected scenario. For annual cash flow it separates wages, rental and trust income, withdrawals by account group, property sales, spending and tax. This lets it explain how a year with no cash left over can still rely on withdrawals to pay the bills.

For Super and tax questions, the chat can compare salary sacrifice, eligible deductible personal contributions and after-tax contributions using the modelled position of each household member. Published caps are labelled by financial year. Chat answers and their expandable evidence usually show approximate amounts to the nearest A$1,000. Statutory caps and amounts in a scenario confirmation retain their exact values. After a worked example, ask for its exact difference to retrieve the number already calculated. The model and report display settings are independent.

Planned capabilities include explanations of individual fields and reports, adviser-editable English and Chinese report drafts, and optional educational or advertising-content drafts. The Python model remains the calculation source.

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
