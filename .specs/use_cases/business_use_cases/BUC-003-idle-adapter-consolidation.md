# BUC-003: Consolidate Bucket Adapter During Idle Window

- **Traces to:** REQ-7, REQ-8, REQ-9, REQ-14, REQ-17, REQ-21
- **Primary Actor:** Idle Consolidation Scheduler
- **Secondary Actors:** Local GGUF Inference Server, QLoRA Trainer, Trajectory Store
- **Trigger:** The scheduled idle check runs and detects no harness requests for at least the configured idle window.

## Preconditions
- At least one non-`oracle_only` bucket holds at least `MIN_NEW_ROWS` unconsumed (`trained_on = 0`), `verified_win = 1`, schema-valid, terms-eligible trajectories (filtered to one harness per adapter unless configured shared, REQ-17).
- The GPU is available once local inference is paused.

## Main Success Scenario
1. The scheduler confirms the idle window has elapsed and selects eligible buckets with sufficient new verified trajectories.
2. The scheduler stops the local GGUF inference server to free 100% of GPU VRAM (16 GiB).
3. For each selected bucket:
   - The sampler builds a batch mixing new verified trajectories with replayed past verified trajectories at the configured replay ratio (REQ-9).
   - The trainer loads the bucket's designated 4-bit base model (`Qwopus3.5-4B-v3-MTP` or `Kestrel-4B-Coder`) and current adapter (if any) and runs QLoRA training with a frozen-base KL anchor (`disable_adapter()`).
   - The exporter converts the resulting candidate PEFT LoRA adapter to GGUF LoRA format.
4. The scheduler hands the candidate adapter to BUC-004 for parity evaluation and atomic swap.
5. Regardless of training/eval outcome, the scheduler restarts the local GGUF inference server so live harness traffic can resume.

## Alternative Flows
- **A1 (System not idle or insufficient rows):** The scheduler exits without stopping the inference server or modifying any adapters.
- **A2 (Training or conversion failure):** The scheduler logs the failure, discards the incomplete candidate directory, leaves all active adapters unchanged, and restarts the local GGUF inference server (REQ-14).

## Minimum Guarantees
- The local GGUF inference server is always restarted in a `finally` path if it was stopped.
- Active adapters and `trained_on` flags are never mutated on a failed consolidation run.
