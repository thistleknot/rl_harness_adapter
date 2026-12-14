# SUC-006: Atomic Adapter Swap, Promotion, or Rollback

- **Traces to:** BUC-004, REQ-11, REQ-12, REQ-13, REQ-14
- **Entities:** `AdapterBucket`, `ConsolidationRun`, `Trajectory`
- **Operations:** `AdapterRegistry.atomic_swap(bucket_id, cand_peft, cand_gguf, new_score)`, `InferenceController.start()`

## Preconditions
- `SUC-005` returned `eval_parity_score` for `ConsolidationRun`.

## Main Success Scenario
1. Compare `eval_parity_score` against `AdapterBucket.parity_score - AdapterBucket.regression_margin`:
   - If `eval_parity_score < parity_score - regression_margin` (regression, REQ-11):
     - Delete `candidate_peft_path` and `candidate_gguf_path`.
     - Update `ConsolidationRun.status = 'discarded_regression'`.
     - Leave `AdapterBucket` and `Trajectory.trained_on` unchanged.
   - Else (non-regressing):
     - Atomically update the Windows adapter pointer/manifest and `AdapterBucket.current_peft_path`, `current_gguf_path`, `parity_score` (REQ-13).
     - If `eval_parity_score >= AdapterBucket.parity_thresh`, set `AdapterBucket.status = 'active'` and `ConsolidationRun.status = 'promoted'` (REQ-12); else keep `shadow` and set `ConsolidationRun.status = 'kept_shadow'`.
     - Mark the batch's `new_rows` as `Trajectory.trained_on = true`.
2. In the `finally` block, `InferenceController.start()` restarts the local GGUF inference server loading the current active adapters.

## Alternative & Error Flows
- **E2 (Invalid parity result):** If the evaluator returns a non-numeric, non-finite, or out-of-range score, fail the run before updating the adapter pointer, bucket, or training flags; restart inference (REQ-11, REQ-14).
- **E1 (Atomic swap or DB commit failure):** Roll back DB transaction, keep previous adapter pointers intact, mark `ConsolidationRun.status = 'failed'`, and restart inference server (REQ-14).
