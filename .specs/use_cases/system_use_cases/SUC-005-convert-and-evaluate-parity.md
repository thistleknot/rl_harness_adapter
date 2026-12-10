# SUC-005: Convert to GGUF LoRA and Evaluate Parity

- **Traces to:** BUC-004, REQ-10, REQ-20, DEC-001
- **Entities:** `AdapterBucket`, `BaseModelProfile`, `EvalSliceItem`, `ConsolidationRun`
- **Operations:** `GGUFLoRAConverter.convert(candidate_peft_path, base_hf_repo, out_gguf_path)`, `ParityEvaluator.score(bucket_id, gguf_base, candidate_gguf_path)`

## Preconditions
- `SUC-004` produced a valid `candidate_peft_path` while inference is paused.
- `EvalSliceItem` rows exist for `bucket_id` (all referencing `Trajectory.is_held_out = true`).

## Main Success Scenario
1. `GGUFLoRAConverter.convert` converts `candidate_peft_path` into `candidate_gguf_path` compatible with `BaseModelProfile.gguf_file` (`Qwopus3.5-4B-v3-MTP-Q4_K_M.gguf` or `Kestrel-4B-Coder-Q4_K_M.gguf`).
2. `ParityEvaluator.score` runs the candidate GGUF LoRA on the local GGUF engine against every `EvalSliceItem` for `bucket_id`.
3. For each item, evaluator verifies:
   - generated tool call (if any) parses against `declared_schema_hash`, and
   - verifier outcome equals `EvalSliceItem.oracle_outcome` (REQ-20).
4. Computes `eval_parity_score = passed_items / total_items`, stores it on `ConsolidationRun`, and passes to `SUC-006`.

## Alternative & Error Flows
- **E1 (Empty held-out slice):** Abort promotion, mark `ConsolidationRun` as `failed` (`no_held_out_slice`), discard candidate, and let `finally` restart inference.
- **E2 (Conversion error):** Mark `ConsolidationRun` as `failed`, clean up candidate artifacts, and let `finally` restart inference.
