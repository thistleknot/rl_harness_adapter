# SUC-003: Ingest Per-Harness Outcome Signal

- **Traces to:** BUC-002, REQ-6, REQ-18
- **Entities:** `HarnessConfig`, `Trajectory`, `EvalSliceItem`
- **Operations:** `OutcomeAdapter.parse(harness_id, event_payload)`, `Trajectory.set_verified_win(traj_id, outcome)`

## Preconditions
- Target `Trajectory` row exists in the store.
- `HarnessConfig.outcome_source_type` is configured for `harness_id`.

## Main Success Scenario
1. Per-harness hook/plugin posts an outcome event (`harness_id`, `session_id` or `trajectory_id`, raw signal).
2. `OutcomeAdapter.parse` maps the raw signal using `HarnessConfig.outcome_source_type`:
   - Explicit test/verifier pass or accepted diff -> `1`.
   - Explicit test/verifier fail, syntax error, or immediate user retry/correction -> `0`.
   - Ambiguous or missing signal -> `NULL`.
3. `Trajectory.set_verified_win` updates `verified_win` on the matching `Trajectory`.
4. If the `Trajectory` has `is_held_out = true` and `verified_win` is `0` or `1` from the oracle, it becomes eligible for pinning into `EvalSliceItem` (`SUC-005`).

## Alternative & Error Flows
- **E1 (Unknown trajectory/session):** Return `404 Not Found` and log a warning without mutating other rows.
- **E2 (Undeclared outcome source for harness):** Reject with `422 Unprocessable Entity` (REQ-18).
