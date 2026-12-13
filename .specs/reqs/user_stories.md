# User Stories: RL Harness Proxy

- **Traces to:** REQ-1..REQ-22 in `requirements.db` (22 rows, all covered below), BUC-001..BUC-004
- **Status:** Draft (Stage 8 — derived artifact; Task: T-STORIES)
- **Actor key:** *Operator* = the person running the proxy; *Harness* = an agent harness (`~/.harness`, opencode, pi, optional hermes).

| Story | As a… | I want… | So that… | Req | BUC |
|---|---|---|---|---|---|
| US-01 | Harness | each chat request assigned to exactly one bucket and forwarded to the provider that bucket's status selects | every turn has one unambiguous serving path | REQ-1 | BUC-001 |
| US-02 | Operator | buckets not yet `active` served by the OpenRouter oracle | quality stays high while no trusted local adapter exists | REQ-2 | BUC-001 |
| US-03 | Operator | `active` buckets served by the local 4B model with that bucket's LoRA adapter | I stop paying oracle cost where the adapter has earned trust | REQ-3 | BUC-001 |
| US-04 | Harness | streamed responses passed through live and logged once the stream ends | I get tokens in real time and training still sees the whole turn | REQ-4 | BUC-001 |
| US-05 | Operator | every turn stored as a trajectory with messages, response, tokens and cost | there is a complete record to train and audit from | REQ-5 | BUC-001 |
| US-06 | Operator | a per-turn outcome recorded as 1 (passed), 0 (failed/retried) or NULL (unknown) | only turns with a real success signal can teach the adapter | REQ-6 | BUC-002 |
| US-07 | Operator | unverified or schema-invalid turns excluded from training | the adapter never learns from failures or malformed tool calls | REQ-7 | BUC-002, BUC-003 |
| US-08 | Operator | training to start only when the machine is idle and enough new verified turns exist | training never competes with live harness work | REQ-8 | BUC-003 |
| US-09 | Operator | new turns mixed with replayed old ones and a KL penalty against the frozen base | the adapter learns new behavior without forgetting old behavior | REQ-9 | BUC-003 |
| US-10 | Operator | candidates scored on a pinned held-out slice with no training overlap | parity numbers are not inflated by leakage | REQ-10 | BUC-004 |
| US-11 | Operator | a candidate that regresses past the margin discarded and the current adapter kept | a bad training run cannot degrade a working bucket | REQ-11 | BUC-004 |
| US-12 | Operator | a bucket promoted to `active` once a candidate meets its parity threshold | cutover to local serving is automatic and evidence-based | REQ-12 | BUC-004 |
| US-13 | Harness | adapter swaps to be atomic | no request ever loads a half-written adapter | REQ-13 | BUC-004 |
| US-14 | Operator | any training or evaluation failure to restart inference and leave adapters unchanged | a failed night never takes serving down | REQ-14 | BUC-003, BUC-004 |
| US-15 | Harness | one OpenAI-compatible endpoint for every supported harness, with no harness-side code | I can connect any harness by changing a base URL | REQ-15 | BUC-001 |
| US-16 | Operator | each trajectory tagged with the originating harness from a header or path | per-harness data stays separable | REQ-16 | BUC-001 |
| US-17 | Operator | one adapter per harness unless I configure a shared one | harness-specific habits are not blended by accident | REQ-17 | BUC-003 |
| US-18 | Operator | each harness's outcome source declared in configuration | verified_win means the same thing the harness means by success | REQ-18 | BUC-002 |
| US-19 | Operator | turns with an undeclared tool schema logged as schema-invalid and excluded from training | the adapter only learns tools the harness actually offers | REQ-19 | BUC-002 |
| US-20 | Operator | parity defined as the share of held-out turns whose tool call parses and whose outcome matches the oracle's | "ready to promote" has one checkable meaning | REQ-20 | BUC-004 |
| US-21 | Operator | oracle responses whose terms forbid training kept out of every batch | I never train on outputs I am not licensed to train on | REQ-21 | BUC-002, BUC-003 |
| US-22 | Operator | hermes accepted as an optional harness under the same rules | I can add it later without a design change | REQ-22 | BUC-001 |
| US-23 | Operator | sequential wake/sleep training where frontier GGUFs train only on high-surprise failures while 4B models distill frontier wins | I can adapt both frontier and 4B models on one 16 GB GPU without offloading 40k steps | REQ-23 | BUC-003, BUC-004 |
| US-24 | Operator | Dr. GRPO length-unbiased advantages that reward succinct passing reasoning traces | smaller models do not ramble in `<think>` blocks to game per-token loss dilution | REQ-24 | BUC-003 |
