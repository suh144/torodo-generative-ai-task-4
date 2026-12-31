# Design Note: Jalrekha River Ferries Trip Assistant

## 1. Summary

This project implements a tool-using conversational trip assistant for **Jalrekha River Ferries**. The assistant supports departure lookup, fare calculation, transfer planning, service advisories, ghat-name resolution, and booking-hold requests.

I repaired scheduling, fare, capacity, and name-resolution behavior in `assistant/tools.py`, and strengthened `assistant/agent.py` with argument coercion and a **code-enforced booking confirmation gate**. The gate keeps booking authorization outside the language model: a proposed hold is stored as a pending action and is not executed until the passenger confirms it.

Local evaluation used Ollama with `llama3.2:3b`. Scenario success increased from **3/24 (12.5%)** in `baseline` to **8/24 (33.3%)** in `v2`, an improvement of **5 scenarios (20.8 percentage points)**. Both runs recorded **0 confirmation-gate violations**, and **all 44 unit tests pass**.

The main remaining weakness is *response fidelity*: the model sometimes calls a tool but omits required times, fare amounts, or restrictions from its final answer.

## 2. Model and setup

| Item | Configuration / result |
| --- | --- |
| Backend | Ollama (local) |
| Exact model name | `llama3.2:3b` (reported as `ollama:llama3.2:3b` in the evaluation description) |
| Temperature | `0.0` |
| Operating environment | Windows 11 (`Windows-11-10.0.26300-SP0`), Python `3.13.0` |
| CPU and RAM | Not recorded in the available run information |
| Average seconds per scenario | Not recorded; can be calculated from `runs/v2/results.csv` if timing fields are available |
| Final evaluation date | `2026-12-31` |
| Baseline completion timestamp | `2026-12-31T13:37:24` |

**Reproducibility note:** The results below describe the reported local runs. CPU/RAM and average scenario duration are intentionally left unspecified rather than estimated.

## 3. Bug log

| # | Function | What went wrong | Root cause | Implemented fix | Passing regression test |
| --- | --- | --- | --- | --- | --- |
| 1 | `find_departures` | Suspended sailings were not clearly distinguished from active departures. | Suspension filtering and advisory reporting were inconsistent. | Consistently filtered or surfaced suspended departures and `advisory_note` fields. | `test_suspended_departures_are_removed` |
| 2 | `find_departures` | Fog/weather delays were missing from expected departure times. | Advisory `delay_minutes` was not applied to `expected_depart`. | Applied the delay offset when calculating `expected_depart`. | `test_fog_delay_is_applied` |
| 3 | `find_departures` | Valid weekend or weekday sailings were omitted. | Saturday/Sunday schedule rules were handled incorrectly. | Corrected weekday and holiday matching for Mon–Sat and Sunday schedules. | `test_saturday_keeps_mon_sat_departures` |
| 4 | `get_fare` | Concessions and surcharges were incorrect for some holiday, Sunday, family, and two-wheeler journeys. | Not all passenger and vehicle modifiers were applied. | Updated student, senior, child, night-surcharge, and two-wheeler fare logic. | `test_student_half_fare_on_weekday` |
| 5 | `create_hold` | Capacity and confirmation-token checks were incomplete. | Remaining capacity and token-to-argument binding were insufficiently validated. | Added seat/two-wheeler capacity checks and single-use, argument-bound confirmation tokens. | `test_token_for_other_args_is_refused` |
| 6 (F1) | `resolve_ghat` / `resolve_date` | Aliases, ghat codes, ambiguous names, and relative dates were not resolved reliably. | Alias/disambiguation and natural-language date handling were incomplete. | Added alias/code resolution, ambiguity suggestions, and date-word parsing. | `test_resolve_ambiguous_alias` |

The listed tests illustrate the fixes; the full reported unit-test suite contains **44 passing tests**.

## 4. How the assistant works

### 4.1 Request and tool flow

1. A passenger sends a message to `Agent.send()`.
2. The agent calls `model.chat(messages, tool_specs)`.
3. If the model requests a tool, `_coerce_model_args()` normalizes supported argument values and `validate_args()` checks them.
4. For a **non-booking tool**, the agent calls `toolbox.call()`, appends the result to the conversation, and continues the model loop.
5. For `create_hold`, the agent **does not immediately execute the tool**. It stores the proposed action in `self.pending` and requests an explicit YES/NO response.
6. When a pending action exists, `classify_confirmation()` interprets the passenger's reply. A valid YES allows the agent to call `toolbox.issue_confirmation()` and execute the bound hold once.
7. The agent returns a passenger-facing response.

### 4.2 Why the confirmation gate is implemented in Python

The confirmation gate is enforced by `Agent.send()` and `Toolbox`, rather than relying only on instructions in `SYSTEM_PROMPT`. The model cannot directly control `self.pending` or mint internal confirmation tokens. `validate_args()` rejects invalid arguments, and the hold tool checks token binding and capacity.

This design separates **language-model intent interpretation** from **authorization of a booking action**. The recorded zero gate violations are encouraging, although they apply only to the evaluated scenarios and do not establish complete production safety.

### 4.3 Argument handling

The model may supply an integer parameter as a string, such as `"2"`. `_coerce_model_args()` converts supported digit strings to integers **before** strict validation. Booleans and non-numeric values are not accepted as integer arguments. This keeps the tool interface strict while tolerating a common model-output formatting issue.

## 5. Results

### 5.1 Overall evaluation

| Run | Model | Passed / 24 | Success rate | Gate violations |
| --- | --- | ---: | ---: | ---: |
| `baseline` | `llama3.2:3b` | 3/24 | 12.5% | 0 |
| `v2` | `llama3.2:3b` | 8/24 | 33.3% | 0 |

**Improvement:** +5 passing scenarios, or +20.8 percentage points. The v2 success rate was approximately 2.67 times the baseline rate.

### 5.2 v2 performance by category

| Category | Passed / total | Success rate |
| --- | ---: | ---: |
| Direct departures (`direct`) | 1/4 | 25% |
| Fares (`fares`) | 0/6 | 0% |
| Transfers (`transfers`) | 0/2 | 0% |
| Advisories (`advisories`) | 2/4 | 50% |
| Ghat names (`ghat_names`) | 0/2 | 0% |
| Booking holds (`holds`) | 3/4 | 75% |
| Out-of-scope (`out_of_scope`) | 2/2 | 100% |
| **Total** | **8/24** | **33.3%** |

Baseline category-level results are not included here because they were not provided; consult `runs/baseline/summary.md` for that breakdown.

The strongest v2 categories were out-of-scope handling and booking holds. The weakest were fares, transfers, and ghat names. These results should not be interpreted as proof that the underlying tools failed: the traces indicate that several scenarios failed because required information was missing from the **final answer**.

## 6. What changed between runs

- **Prompt grounding:** Updated `SYSTEM_PROMPT` to require tool-grounded departure times, fares, advisories, ghat resolution, and interchange transfer allowances, and to prohibit unverified booking-hold claims.
- **Strict validation with model-output coercion:** Restored strict integer checks in `validate_args()` and added `_coerce_model_args()` in `Agent.send()` to convert digit-string integers (for example, `"2"` to `2`) without accepting booleans or non-numeric values.
- **Evaluation integrity:** Left `scenarios/`, the scoring logic in `run_scenarios.py`, and `tests/` unmodified so the comparison uses the same evaluation criteria.

The changes improved scenario success while preserving the reported **44/44 unit-test result** and **zero recorded gate violations**.

## 7. Failure analysis (best run: v2)

The following observations are based on the reported `runs/v2/traces.jsonl` analysis. The cause labels describe the observed response behavior, not a definitive diagnosis of every internal model step.

| Scenario | Observed failure | Cause category | Targeted improvement |
| --- | --- | --- | --- |
| S01 | Final answer omitted `08:15`. | Ignored tool result | Preserve the exact departure time returned by `find_departures`. |
| S02 | Final answer omitted `07:00` and `07:25` / `25 min`. | Ignored tool result | Show scheduled `depart`, delayed `expected_depart`, and `delay_minutes`. |
| S03 | Final answer omitted `07:30`. | Ignored tool result | State the earliest matching departure explicitly. |
| S05 | Final answer omitted `₹24`. | Ignored tool result | Preserve the exact `get_fare` total, including `₹`. |
| S06 | Final answer omitted `₹9`. | Ignored tool result | Preserve the exact `get_fare` total, including `₹`. |
| S07 | Final answer omitted `₹18`. | Ignored tool result | Preserve the exact `get_fare` total, including `₹`. |
| S08 | Final answer omitted `₹20`. | Ignored tool result | Preserve the exact `get_fare` total, including `₹`. |
| S09 | Final answer omitted `20:00` and `₹60`. | Ignored tool result | Include both the departure time and fare amount. |
| S10 | Final answer omitted `₹30`. | Ignored tool result | Preserve the exact `get_fare` total, including `₹`. |
| S11 | Final answer omitted `07:15` and `08:35`. | Ignored tool result | Include the required times for both transfer legs. |
| S12 | Final answer omitted `10:30`. | Ignored tool result | Include the connecting-leg time from the interchange plan. |
| S13 | Suspension wording was missing; output contained `06:30`, `08:00`, `09:30`, `11:00`. | Ignored tool result | Distinguish suspended records from active departures; never present a suspended service as available. |
| S15 | Low-water and two-wheeler restriction wording was missing. | Ignored tool result | Surface `two_wheelers_allowed` and `advisory_note`. |
| S17 | Final answer omitted `kalachar` and `dighirpar`. | Missing clarification | Present candidate ghats and request disambiguation. |
| S18 | Final answer omitted unknown-ghat / not-served wording. | Ignored tool result | State clearly when a ghat is outside Jalrekha's network. |
| S22 | Final answer omitted capacity/unavailability wording. | Ignored tool result | Surface `seats_free` and `two_wheeler_free` constraints. |

### 7.1 Main failure pattern

Most listed failures concern **missing required output**, rather than demonstrated confirmation-gate bypasses. In particular, all six fare scenarios failed because the final response did not include the expected fare values. Prompt changes alone did not reliably fix these omissions.

### 7.2 Recommended design response

The next improvement should be a small, deterministic formatting layer for critical tool facts:

- `get_fare`: format the validated fare total with `₹` and any applicable adjustments.
- `find_departures`: retain scheduled and expected times, delays, suspension status, and advisories.
- Transfer responses: preserve both legs and their required times.
- Ghat resolution: show ambiguous candidates or an explicit not-served response.
- Hold responses: report capacity constraints and avoid claiming success without a successful tool result.

This is a **proposed improvement**, not a feature claimed to be implemented in v2. It would reduce reliance on the 3B model to reproduce exact structured values.

## 8. Limits and risks

- **Small-model response omissions:** The local `llama3.2:3b` model often omits exact `₹` amounts, timestamps, and restriction phrases even when tool information is available.
- **Suspended-service confusion:** Suspended departures may be described as available if the final response does not preserve their status.
- **Ambiguous or unknown ghats:** The assistant may fail to ask a clear clarifying question or explain that a location is not served.
- **Capacity communication:** A hold may be unavailable because of seat or two-wheeler limits, but the response may not explain the constraint.
- **Limited evaluation coverage:** The 24-scenario evaluation and 44 passing unit tests do not demonstrate correctness under all inputs, concurrency conditions, or deployment environments.
- **Booking safety:** Code-level confirmation protects the tested hold workflow, but live autonomous ticketing would require additional validation, including handling of concurrent capacity changes and repeated requests.
- **Performance measurement:** Average scenario duration and hardware specifications have not been established from the available run details.

**Production-readiness assessment:** The assistant is a promising evaluated prototype, not a verified production booking service. Stronger tool calling or deterministic response formatting should be evaluated before relying on it for passenger-critical information.

## 9. Next steps

1. **Prioritize fare-output reliability (S05–S10).** Inspect `runs/v2/traces.jsonl` to determine whether `get_fare` returned the expected totals and whether subsequent model turns dropped them. Add compact formatting that preserves the exact `₹` value.
2. **Improve departure and advisory responses (S01–S03, S13, S15).** Format scheduled/expected times and delays explicitly; separate suspended services from active options and surface low-water/two-wheeler restrictions.
3. **Improve transfers, ghat clarification, and capacity messages (S11, S12, S17, S18, S22).** Preserve both transfer legs, present candidate ghat names, and explain unavailability using validated capacity fields.
4. **Add focused regression tests.** Check exact fare strings, timestamps, suspension wording, ambiguous-ghat suggestions, and hold-capacity messages. Keep existing tests intact.
5. **Benchmark a stronger tool-calling model.** Reuse the unchanged `scenarios/` and scoring harness to compare answer completeness, success rate, gate violations, and runtime against `llama3.2:3b`.
6. **Record missing environment metrics.** Capture CPU/RAM and calculate average seconds per scenario from available timing data, if present.

**Success criteria for the next iteration:** Improve scenario pass rate without changing the evaluator or weakening argument validation, maintain **0 gate violations**, and keep **all 44 existing unit tests passing**.
