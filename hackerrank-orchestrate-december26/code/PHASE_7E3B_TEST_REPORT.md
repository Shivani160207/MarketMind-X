# Phase 7E.3B conversation verification

## Offline coverage

- Fake OpenAI Responses API end-to-end flow for case information, allocation explanation, unallocated budget, campaign comparison, ad comparison, and hypothetical budget scenario.
- Clarification and unsupported requests without provider calls; refusal, timeout, and provider failure without tool execution.
- Router-locked tool name and arguments, one approved tool dispatch, and rejection of a second-turn tool call.
- Malicious instructions in retrieved campaign brief text, structured case budget versus campaign budget, unsupported evidence status, and allocation evidence references.
- A real read-only hypothetical scenario with SHA-256 checks of `output.csv` and all SQLite files before and after.

## Results

- `test_openai_conversation.py`: 23 passed.
- `test_ai_foundation.py`: 28 passed.
- Full suite: 194 passed (`python -B -m unittest discover -s code/tests -q`).
- `output.csv` SHA-256: `F8DDC94CEB6F6C32457EFFED6E3A7C689F03C4817692434166B90DDF0FDD0534`.
- No live API or smoke request was run.

## Limits

The response validator checks selected monetary, metric, source-reference, status, scenario-label, causal, and forecast patterns. It is heuristic and does not provide general semantic fact verification. The Responses API integration is exercised with fake client objects; actual SDK/network behavior remains unverified by this test report.
