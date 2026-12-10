# Entity Model: RL Harness Proxy

- **Traces to:** REQ-1..REQ-22, BUC-001..BUC-004, DEC-001
- **Status:** Draft (Stage 3)

## ER Diagram

```mermaid
erDiagram
    BaseModelProfile ||--o{ AdapterBucket : "backs"
    OracleModelPolicy ||--o{ AdapterBucket : "supervises"
    HarnessConfig ||--o{ AdapterBucket : "scopes (optional)"
    HarnessConfig ||--o{ Trajectory : "originates"
    AdapterBucket ||--o{ Trajectory : "routes"
    AdapterBucket ||--o{ EvalSliceItem : "evaluates_on"
    Trajectory ||--o| EvalSliceItem : "pinned_as"
    AdapterBucket ||--o{ ConsolidationRun : "trains"

    BaseModelProfile {
        String model_id PK
        String hf_repo
        String gguf_repo
        String gguf_file
        String quant_format
        Integer context_limit
        Boolean supports_mtp
    }

    HarnessConfig {
        String harness_id PK
        String header_or_path_tag
        String outcome_source_type
        String declared_tools_json
        Boolean is_optional
        Boolean enabled
    }

    OracleModelPolicy {
        String oracle_model_id PK
        String provider_name
        Boolean allows_output_training
        String notes
    }

    AdapterBucket {
        String bucket_id PK
        String bucket_name
        String harness_id FK
        String base_model_id FK
        String oracle_model_id FK
        String status
        String current_peft_path
        String current_gguf_path
        Decimal parity_score
        Decimal parity_thresh
        Decimal regression_margin
        DateTime updated_at
    }

    Trajectory {
        Long id PK
        String session_id
        String harness_id FK
        String bucket_id FK
        String provider
        String model_used
        String messages_json
        String response_json
        Integer tokens_in
        Integer tokens_out
        Decimal cost_usd
        Boolean is_streamed
        Boolean tool_valid
        Boolean terms_eligible
        Integer verified_win
        Boolean trained_on
        Boolean is_held_out
        DateTime created_at
    }

    EvalSliceItem {
        Long id PK
        String bucket_id FK
        Long trajectory_id FK
        Integer oracle_outcome
        String declared_schema_hash
        DateTime pinned_at
    }

    ConsolidationRun {
        Long run_id PK
        String bucket_id FK
        String status
        Integer new_rows_count
        Integer replay_rows_count
        Decimal kl_beta
        String candidate_peft_path
        String candidate_gguf_path
        Decimal eval_parity_score
        String error_message
        DateTime started_at
        DateTime finished_at
    }
```

## Entity Definitions

### 1. BaseModelProfile
Represents a designated local 4B base model for training (HF safetensors) and serving (GGUF).
Seeded profiles per DEC-001:
- `qwopus35-4b-v3-mtp`: `Jackrong/Qwopus3.5-4B-v3-MTP` / `Jackrong/Qwopus3.5-4B-v3-MTP-GGUF` (`Qwopus3.5-4B-v3-MTP-Q4_K_M.gguf`)
- `kestrel-4b-coder`: `Jackrong/Kestrel-4B-Coder` / `Jackrong/Kestrel-4B-Coder-GGUF` (`Kestrel-4B-Coder-Q4_K_M.gguf`)

| Attribute | Type | Constraints | Description |
|---|---|---|---|
| `model_id` | `String` | Primary Key, Not Null | Canonical local profile identifier |
| `hf_repo` | `String` | Not Null | Hugging Face repo for QLoRA base weights |
| `gguf_repo` | `String` | Not Null | Hugging Face GGUF repo (`hf.co/...`) |
| `gguf_file` | `String` | Not Null | Specific GGUF file (e.g., `*-Q4_K_M.gguf`) |
| `quant_format` | `String` | Not Null | Serving quantization (e.g., `Q4_K_M`) |
| `context_limit` | `Integer` | Not Null, Min: 1024 | Max context window in tokens |
| `supports_mtp` | `Boolean` | Not Null | Whether Multi-Token Prediction is enabled |

### 2. HarnessConfig
Declares each supported agent harness (`harness`, `opencode`, `pi`, optional `hermes`) and its outcome source and tool schema (REQ-15, REQ-18, REQ-19, REQ-22).

| Attribute | Type | Constraints | Description |
|---|---|---|---|
| `harness_id` | `String` | Primary Key, Not Null | `harness`, `opencode`, `pi`, or `hermes` |
| `header_or_path_tag` | `String` | Not Null, Unique | Header value or path segment identifying the harness |
| `outcome_source_type` | `String` | Not Null | Declared outcome hook/verifier type (REQ-18) |
| `declared_tools_json` | `String` | Not Null | JSON schema/names of declared tools (REQ-19) |
| `is_optional` | `Boolean` | Not Null | `true` for `hermes` (REQ-22) |
| `enabled` | `Boolean` | Not Null | Whether requests from this harness are accepted |

### 3. OracleModelPolicy
Records OpenRouter oracle models and whether their terms permit training on outputs (REQ-21).

| Attribute | Type | Constraints | Description |
|---|---|---|---|
| `oracle_model_id` | `String` | Primary Key, Not Null | OpenRouter model slug |
| `provider_name` | `String` | Not Null | Upstream provider name |
| `allows_output_training` | `Boolean` | Not Null | Gate for training eligibility (REQ-21) |
| `notes` | `String` | Optional | Citation or terms summary |

### 4. AdapterBucket
Tracks routing status, active adapter pointers, base model binding, and parity metrics for each specialized bucket (REQ-1, REQ-2, REQ-3, REQ-12, REQ-17).

| Attribute | Type | Constraints | Description |
|---|---|---|---|
| `bucket_id` | `String` | Primary Key, Not Null | Unique bucket key (e.g., `pi:tool_orch`, `opencode:coder`) |
| `bucket_name` | `String` | Not Null | Logical task category (`tool_orch`, `coder`, `oracle_debug`) |
| `harness_id` | `String` | Foreign Key (`HarnessConfig.harness_id`), Optional | Bound harness, or `NULL` if explicitly shared (REQ-17) |
| `base_model_id` | `String` | Foreign Key (`BaseModelProfile.model_id`), Not Null | Designated local 4B base model |
| `oracle_model_id` | `String` | Foreign Key (`OracleModelPolicy.oracle_model_id`), Not Null | Upstream oracle model |
| `status` | `String` | Not Null, Values: `shadow`, `active`, `oracle_only` | Current routing mode |
| `current_peft_path` | `String` | Optional | Path to active PEFT LoRA checkpoint |
| `current_gguf_path` | `String` | Optional | Path to active GGUF LoRA file |
| `parity_score` | `Decimal` | Not Null, Min: 0.0, Max: 1.0 | Latest held-out parity score |
| `parity_thresh` | `Decimal` | Not Null, Min: 0.0, Max: 1.0 | Threshold to promote `shadow` -> `active` |
| `regression_margin` | `Decimal` | Not Null, Min: 0.0, Max: 1.0 | Max allowed drop before discarding candidate |
| `updated_at` | `DateTime` | Not Null | Last state update timestamp |

### 5. Trajectory
Stores every proxied turn, its outcome, schema validity, terms eligibility, and held-out/training partition (REQ-4, REQ-5, REQ-6, REQ-7, REQ-16, REQ-19, REQ-21).

| Attribute | Type | Constraints | Description |
|---|---|---|---|
| `id` | `Long` | Primary Key, Not Null | Auto-incrementing trajectory ID |
| `session_id` | `String` | Not Null | Harness session identifier |
| `harness_id` | `String` | Foreign Key (`HarnessConfig.harness_id`), Not Null | Originating harness (REQ-16) |
| `bucket_id` | `String` | Foreign Key (`AdapterBucket.bucket_id`), Not Null | Assigned routing bucket (REQ-1) |
| `provider` | `String` | Not Null, Values: `openrouter`, `local` | Provider that served the turn |
| `model_used` | `String` | Not Null | Exact model/adapter identifier used |
| `messages_json` | `String` | Not Null | Serialized request messages |
| `response_json` | `String` | Not Null | Serialized assistant message + tool calls |
| `tokens_in` | `Integer` | Not Null, Min: 0 | Prompt token count |
| `tokens_out` | `Integer` | Not Null, Min: 0 | Completion token count |
| `cost_usd` | `Decimal` | Not Null, Min: 0.0 | Recorded upstream cost |
| `is_streamed` | `Boolean` | Not Null | Whether response was streamed (REQ-4) |
| `tool_valid` | `Boolean` | Not Null | True iff tool calls match declared schema (REQ-7, REQ-19) |
| `terms_eligible` | `Boolean` | Not Null | True iff oracle terms permit training (REQ-21) |
| `verified_win` | `Integer` | Optional, Min: 0, Max: 1 | `1` = pass, `0` = fail/retry, `NULL` = unknown (REQ-6) |
| `trained_on` | `Boolean` | Not Null | Whether consumed by a promoted training run |
| `is_held_out` | `Boolean` | Not Null | True if reserved for held-out eval (REQ-10) |
| `created_at` | `DateTime` | Not Null | Turn timestamp |

### 6. EvalSliceItem
Pins leak-free held-out turns for parity evaluation (REQ-10, REQ-20).

| Attribute | Type | Constraints | Description |
|---|---|---|---|
| `id` | `Long` | Primary Key, Not Null | Auto-incrementing eval item ID |
| `bucket_id` | `String` | Foreign Key (`AdapterBucket.bucket_id`), Not Null | Target bucket |
| `trajectory_id` | `Long` | Foreign Key (`Trajectory.id`), Not Null, Unique | Pinned trajectory (`is_held_out = true`) |
| `oracle_outcome` | `Integer` | Not Null, Min: 0, Max: 1 | Recorded oracle `verified_win` |
| `declared_schema_hash` | `String` | Not Null | Hash of declared tool schema for validation |
| `pinned_at` | `DateTime` | Not Null | When item was pinned to held-out slice |

### 7. ConsolidationRun
Audits each idle QLoRA training, GGUF conversion, and parity gate run (REQ-8, REQ-9, REQ-11, REQ-13, REQ-14).

| Attribute | Type | Constraints | Description |
|---|---|---|---|
| `run_id` | `Long` | Primary Key, Not Null | Auto-incrementing run ID |
| `bucket_id` | `String` | Foreign Key (`AdapterBucket.bucket_id`), Not Null | Target bucket |
| `status` | `String` | Not Null, Values: `running`, `promoted`, `kept_shadow`, `discarded_regression`, `failed` | Final run disposition |
| `new_rows_count` | `Integer` | Not Null, Min: 0 | Count of new verified trajectories in batch |
| `replay_rows_count` | `Integer` | Not Null, Min: 0 | Count of replayed trajectories in batch |
| `kl_beta` | `Decimal` | Not Null, Min: 0.0 | Frozen-base KL anchor weight |
| `candidate_peft_path` | `String` | Optional | Output directory of candidate PEFT LoRA |
| `candidate_gguf_path` | `String` | Optional | Output path of converted GGUF LoRA |
| `eval_parity_score` | `Decimal` | Optional, Min: 0.0, Max: 1.0 | Measured held-out parity score |
| `error_message` | `String` | Optional | Failure details if `status = failed` |
| `started_at` | `DateTime` | Not Null | Run start timestamp |
| `finished_at` | `DateTime` | Optional | Run completion timestamp |

## Cross-Attribute Invariants
1. **Training Eligibility Invariant (REQ-7, REQ-10, REQ-19, REQ-21):** A `Trajectory` is eligible for training if and only if `verified_win == 1 AND tool_valid == true AND terms_eligible == true AND is_held_out == false`.
2. **Leak-Free Eval Invariant (REQ-10):** For any `EvalSliceItem`, its linked `Trajectory` must have `is_held_out == true` and `trained_on == false`.
3. **Bucket-Base Integrity (DEC-001):** An `AdapterBucket` with `status == 'active'` must have non-null `current_gguf_path` matching its `BaseModelProfile`.
