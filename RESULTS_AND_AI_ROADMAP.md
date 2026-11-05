# Results Experience and AI Roadmap

This document describes the client-facing results experience on `codex/results-story-v1`, the items an adviser should review, and the intended direction for future AI features.

## Current results experience

The client view prioritises three projection views:

1. **Deterministic plan comparison**
   - Compares the saved base plan with an adjusted deterministic path.
   - Uses discrete points for retirement timing, current spending, retirement spending and net-after-inflation return changes.
   - Does not mutate the saved base inputs.
   - Shows adjusted final wealth, base final wealth and wealth at adjusted retirement in aligned comparison cards.

2. **Monte Carlo percentile paths**
   - Shows the P50 median path and the P10–P90 range.
   - Uses the same retirement and pension-start milestones as the deterministic chart.
   - The percentile range communicates outcome uncertainty; it is not a guarantee or forecast interval.

3. **Income, spending and net cash flow**
   - Employment income is shown as positive gross employment cash flow.
   - Investment income and withdrawals include non-super income, trust income, positive investment-property cash flow, pension withdrawals, non-super withdrawals, cash-reserve withdrawals, extra super withdrawals and property sale proceeds when applicable.
   - Spending includes living expenses, selected debt costs and negative investment-property cash flow.
   - Taxation includes personal tax, applicable Division 293 and trust minimum tax, non-super disposal tax and super-withdrawal CGT. Super contribution tax and super earnings tax remain inside the super account and are not presented as household cash outflow in this chart.
   - Net cash flow is calculated before savings and investment allocations. Transfers to super, non-super investments, cash reserves and offsets therefore do not force the line back toward zero.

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

## Future AI capabilities

AI features are intentionally deferred until the results data contract, privacy controls and advice boundaries are stable.

### Stage 1 — Structured explanations

- Explain movements already calculated by the model.
- Summarise major retirement milestones, cash-flow changes and risk factors.
- Cite the model fields used for each statement.
- Offer plain-English and Chinese explanations without changing any calculation.

### Stage 2 — Result-aware chatbot

- Answer questions about the currently displayed result set.
- Compare the base plan with deterministic alternatives and saved scenarios.
- Explain why a chart changed after an input changed.
- Refuse to invent missing assumptions or calculate outside the modelling engine.
- Keep clear boundaries between education, modelling assistance and regulated personal advice.

### Stage 3 — Client report generation

- Draft a client-friendly result narrative from approved model outputs.
- Produce executive summaries, key assumptions, risks and next-review questions.
- Preserve adviser-editable wording and require approval before export or sharing.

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
6. Add report generation.
7. Add separately governed educational and advertising-content workflows.
