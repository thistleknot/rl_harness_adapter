# BUC-002: Record Verified Turn Outcome

- **Traces to:** REQ-6, REQ-7, REQ-18, REQ-19, REQ-21
- **Primary Actor:** Per-Harness Outcome Source (hook, plugin, or verifier)
- **Secondary Actor:** Trajectory Store
- **Trigger:** A harness turn completes and its verification/outcome signal becomes available (e.g., test pass/fail, diff accepted/retried, exit code).

## Preconditions
- The turn's trajectory has already been logged by BUC-001 with a unique trajectory/session reference.
- An outcome source mapping is declared in configuration for the originating harness (REQ-18).

## Main Success Scenario
1. The per-harness outcome source emits an outcome event referencing the turn/session.
2. The proxy's outcome recorder maps the harness-specific signal using the declared configuration for that harness.
3. The recorder updates `verified_win` on the corresponding trajectory: `1` for a verified pass, `0` for a failed or retried turn, or leaves it `NULL` when the outcome is indeterminate.
4. The recorder checks oracle output terms eligibility (REQ-21) and tool-schema validity (REQ-7, REQ-19), ensuring only `verified_win = 1`, schema-valid, and terms-eligible trajectories are eligible for future training batches.

## Alternative Flows
- **A1 (Indeterminate outcome):** If no clear pass/fail signal is emitted within the observation window, `verified_win` remains `NULL` and the trajectory is excluded from training.
- **A2 (Restricted oracle terms):** If the trajectory was served by an OpenRouter oracle model whose terms prohibit training on its outputs, the trajectory is marked ineligible for training batches regardless of `verified_win`.

## Minimum Guarantees
- No unverified (`verified_win != 1`), schema-invalid, or terms-restricted trajectory can be selected by the training sampler.
