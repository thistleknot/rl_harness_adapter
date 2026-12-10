# SUC-004: Idle Sample and Train QLoRA Candidate

- **Traces to:** BUC-003, REQ-7, REQ-8, REQ-9, REQ-14, REQ-17, REQ-21, DEC-001
- **Entities:** `AdapterBucket`, `BaseModelProfile`, `Trajectory`, `ConsolidationRun`
- **Operations:** `IdleDetector.is_idle(window_minutes)`, `InferenceController.stop()`, `BatchSampler.sample(bucket_id, min_new, replay_ratio)`, `QLoRATrainer.train(base_hf_repo, batch, init_peft, kl_beta, out_dir)`

## Preconditions
- Local GGUF inference server may be running on the 16 GiB GPU.

## Main Success Scenario
1. `IdleDetector.is_idle` checks `MAX(Trajectory.created_at)` against the configured idle window; if active, exits immediately.
2. `BatchSampler.sample` queries non-`oracle_only` buckets for unconsumed eligible trajectories (`verified_win = 1 AND tool_valid = true AND terms_eligible = true AND is_held_out = false AND trained_on = false`, scoped to `AdapterBucket.harness_id` unless shared).
3. If no bucket meets `MIN_NEW_ROWS`, exits without stopping inference.
4. `InferenceController.stop` stops `llama-server` / `ollama` runner to free 100% of VRAM.
5. Inside a `try ... finally` block:
   - Create `ConsolidationRun(status='running')`.
   - Mix `new_rows` with `replay_rows` (`trained_on = true`) at the configured replay ratio (REQ-9).
   - `QLoRATrainer.train` loads `BaseModelProfile.hf_repo` (`Jackrong/Qwopus3.5-4B-v3-MTP` or `Jackrong/Kestrel-4B-Coder`) in 4-bit `nf4` (`fp16` compute), resumes from `current_peft_path` if present, and trains with assistant/tool-token CE loss + `kl_beta * D_KL(P_theta || P_base)` via `model.disable_adapter()`.
   - Writes `candidate_peft_path` and passes control to `SUC-005`.

## Alternative & Error Flows
- **E1 (Training exception / OOM):** `ConsolidationRun` is marked `failed` with `error_message`, incomplete `candidate_peft_path` is removed, and the `finally` block invokes `InferenceController.start()` (REQ-14).
