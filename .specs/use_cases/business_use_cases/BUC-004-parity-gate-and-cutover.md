# BUC-004: Evaluate Parity and Promote or Discard Candidate Adapter

- **Traces to:** REQ-10, REQ-11, REQ-12, REQ-13, REQ-20
- **Primary Actor:** Parity Evaluator / Consolidation Pipeline
- **Secondary Actors:** Trajectory Store, Adapter Registry, Local GGUF Inference Server
- **Trigger:** A candidate GGUF LoRA adapter finishes training and conversion in BUC-003.

## Preconditions
- A pinned, leak-free held-out evaluation slice exists for the bucket, containing no trajectories used in training (REQ-10).
- Each held-out turn has a recorded oracle outcome and declared tool schema.

## Main Success Scenario
1. The evaluator runs the candidate GGUF LoRA adapter on the bucket's designated base model (`Qwopus3.5-4B-v3-MTP` or `Kestrel-4B-Coder`) against the pinned held-out slice.
2. For each held-out turn, the evaluator checks whether:
   - the adapter's tool call (if any) parses against the declared tool schema, and
   - the turn's verifier outcome matches the oracle's recorded outcome (REQ-20).
3. The evaluator computes `parity_score` as the fraction of held-out turns passing both checks.
4. If `parity_score >= prev_score - regression_margin`:
   - The system atomically swaps the bucket's active adapter pointer to the candidate adapter (REQ-13).
   - If `parity_score >= parity_thresh`, the system promotes the bucket's status to `active` (REQ-12); otherwise it remains `shadow`.
   - The system marks the new training trajectories as `trained_on = 1`.
5. If `parity_score < prev_score - regression_margin`, the system discards the candidate adapter and keeps the previous adapter and `trained_on = 0` flags intact (REQ-11).

## Alternative Flows
- **A1 (Evaluation error):** If evaluation fails mid-run, the candidate is discarded, the current adapter is kept unchanged, and inference is restored (REQ-14).

## Minimum Guarantees
- No request ever loads a partially written or half-swapped adapter.
- A regressing candidate never replaces a higher-scoring active or shadow adapter.
