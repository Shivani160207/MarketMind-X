# MarketMind X decision agent

This package provides read-only access to the December 2026 kickoff data,
evidence-backed analytics and optimization, and deterministic end-to-end output
generation. `main.py` remains the organizer-provided starter and is unchanged.

## Setup and checks

Use Python 3.13 and install the declared dependency:

```powershell
python -m pip install -r code/requirements.txt
python -m unittest discover -s code/tests -v
```

The data foundation uses `DatabaseManager` for cached read-only SQLite
connections, `load_requests` for validated Pandas input, `CampaignBriefLoader`
for campaign brief lookup, and `EvidenceRepository` for source-tracked records.
Historical report methods require an `as_of` date. Scope validation and
`validate_allocation` enforce case matching and known scope/ad spending and
capacity limits.

`analytics.py` calculates CTR as clicks/impressions, conversion rate as
qualifying outcomes/clicks, CPC as spend/click, cost per qualifying outcome as
spend/confirmed outcomes, and CPM as spend/impressions times 1,000. It selects
the latest visible snapshot per delivery/event/stage or delivery/metric so
replacement snapshots are not double-counted. Funnel-stage events remain
separate from requested qualifying outcomes. `analyze_objective` supports cost
per outcome, confirmed outcome count, and net value. Net value uses the supplied
contribution value, observed delivery spend, and known per-outcome incentive
cost. A blank incentive field stays unknown and is never treated as zero; an
explicit contribution that already includes incentives avoids double-counting.
Revenue and gross product value do not qualify as contribution. Net value stays
unavailable when its meaning, costs, or settled outcomes are unsupported.
Secondary rates are pooled from counts, use the
request's inclusive `<=` or `>=` operator, and do not pass when pending,
unavailable, or partial-window evidence is involved.

`compare_ab_tests` groups recorded deliveries by comparison and arm, returns
arm-level primary/secondary metrics and design metadata, and reports descriptive
results without claiming causal effects. `sensitivity_analysis` holds the
observed denominator fixed while reclassifying successes and/or changing the
threshold. Metric results retain their inputs and source table/ID references.
Reports published by `as_of` remain `pending` when their `settles_on` date is
later than the cutoff, even when the provisional source row contains a value.
Missing values and zero denominators are `unavailable`; a settled measured zero
remains a numeric zero. A missing settlement date does not delay a report whose
publication and value are available.

`optimizer.py` creates candidates from campaign ads and case-specific eligible
scopes. It blocks candidates without confirmed primary evidence, a confirmed
passing secondary metric, a positive objective score, known spend limits, and
verified client constraints. It refuses missing scope spend caps. When an ad
limit has `remaining_capacity`, an explicit whole-unit capacity reservation
is required; the module never converts dollars into a forecasted unit count.
Recommendations are ranked separately for `cost_per_outcome`,
`max_confirmed_outcomes`, and `net_value`. Recommended spend is capped by the
minimum of explicit hard spend limits and cutoff-visible historical spend
whose primary and secondary evidence has settled. A signed, priced full-block
instruction can support that exact block. Historical results rank and bound
the recommendation; they are not forecasts of future performance.

Each optimization also reports a hard-valid capacity ceiling from the same
eligible candidates and hard constraints. Its difference from the recommended
allocation is a capacity comparison only, not an expected-spend or performance
forecast. Unallocated amounts carry direct evidence, economics, secondary
limit, constraint, cap, or capacity reasons in the rationale and candidate
decision metrics. Run diagnostics summarize allocations and hard-valid
capacity by objective without adding columns to the organizer CSV contract.

Call `optimize(request, scopes=..., ads=..., deliveries=..., outcome_reports=...,
secondary_reports=..., ad_limits=...)` with `EvidenceRecord` lists from
`EvidenceRepository`. For candidates with unit capacity, pass
`capacity_units_per_allocation={(ad_id, scope_id): explicit_units}` only when
the booking reserves that known unit count. `as_output_record()` returns
output-contract fields as Python data and does not write a file.

`decision_agent.py` connects the existing components per request. It retrieves
the campaign brief, scoped deliveries, visible reports, A/B evidence, video
segments, and ad limits. `request_understanding.py` parses explicit facts and
constraints from requests, briefs, and current signed ad-limit records. Facts
retain their excerpt, source type/ID, value, unit, status, and effective dates.
Structured request fields remain authoritative. Hard geographic, audience,
platform/channel, creative, outcome-count, allocation-count, and complete-block
requirements are checked against available scope/ad/evidence metadata before a
candidate can be funded; preferences remain separate. Unverified creative or
geographic matches and unpriced indivisible bookings fail closed. The agent
then emits optimizer decisions, descriptive A/B
summaries, creative descriptions tied to funded ads, and source references.
Per-case errors are logged and become explicit no-allocation fallback rows.
Completed A/B summaries place arm delivery IDs, spend/outcomes, primary and
secondary results, actual secondary numerators/denominators, measurement
windows, report dates, and evidence status in the guide's `finding` string;
underlying record IDs are listed in `evidence_refs_json`. No extra comparison
properties are serialized. A proposed comparison is emitted only for an
explicit request when existing two-arm evidence identifies one changed element,
held-fixed design elements, and eligible rollout alternatives. Proposals state
a decision rule without invented price, lift, timing, or causal claims; they
are omitted when the request requires test price or result timing that the data
cannot establish.

`process_requests()` reports explicit and ambiguous economic fact counts,
actionable constraints, conflicts, net-value cases newly supported by valid
economics, and requests whose eligible candidate set changed. The validator
checks explicit allocation-count and full-block requirements in addition to
existing budget, scope, ad-limit, and evidence rules.

The validator enforces the exact eight-column contract, 500 unique case IDs in
request order, JSON array/object shapes, numeric USD values, budget
reconciliation, and evidence-backed eligible candidate/ad/scope caps. CSV uses
UTF-8 without BOM, LF line endings, and compact JSON. Unknown metrics and
indeterminate limit checks use JSON `null`; measured zero stays numeric `0`.

Run the agent to write the generated output at the repository root:

```powershell
python code/decision_agent.py --dataset dataset --output output.csv
```

The command prints processed, funded, unallocated-budget, fallback, and
validated-row counts. End-to-end tests generate CSV in a temporary directory.
The blank `dataset/output.csv` template remains unchanged.

## AI foundation boundaries

`ai_contracts.py` accepts only normalized Python values and the JSON data
model. Provider SDK response objects must be converted by a future adapter
before entering these contracts. `ToolRegistry` exposes six fixed read-only
operations; model tool names and arguments are checked against the deterministic
router decision.

Create one `ToolCallBudget.for_request(max_calls=..., timeout_seconds=...)`
when a user request begins and pass that same instance to every
`invoke_provider()` and `dispatch_tool_calls()` turn. The budget has one
monotonic deadline, counts rejected attempts, and blocks repeated identical
tool calls. Creating a new budget is a new request; the runtime does not reset
or carry state implicitly.

Each registered Python tool executes in a disposable spawned process. The
production worker reconstructs only the fixed read-only services from the
dataset path; it does not share SQLite connections with the caller. If the
worker exceeds the remaining request deadline, the parent stops that isolated
process and returns `tool_timeout`. This bounds slow Python handlers after the
OS successfully starts the worker and does not rely on cancelling Python
threads. As with any process design, the operating system call that starts a
worker and host scheduling cannot themselves be given an absolute real-time
guarantee. The worker only opens read-only database services and runs the
existing side-effect-free scenario service; termination can skip cleanup in
the child, but its handles and memory are private and reclaimed by the OS.

`response_validator.py` is a conservative claim linter. It checks explicit
currency amounts against context-matched returned values, named metric values
and units, cited source IDs, stated evidence statuses, scenario labels, and
obvious causal/forecast language. It is not general natural-language
verification: paraphrases, implied claims, source-table/ID association in free
prose, nuanced negation, and semantic attribution may escape detection or be
flagged conservatively. A clear result means only that these limited rules
found no violation; Python evidence remains authoritative.
