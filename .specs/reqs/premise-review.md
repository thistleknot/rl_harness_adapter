<!-- Spec: sw-design stage 1 (intake and evidence) · Source: premises.md · Task: no ledger task; operator instruction 2026-12-08 "review premises.md and apply sw-design" -->
# Premise review: premises.md

## Objective (operator's words, from premises.md and later messages)
"an efficient fast tool orchestrator. Maybe even a coder", "find the sweet spot / efficient frontier between local compute and frontier models in harnesses", trained "in the background until we achieve some level of parity. Then switch". Applies to "~\.harness and opencode and pi", "maybe even hermes".

## Premises that survive
| Premise | Class |
|---|---|
| Token-level proxy-tuning cannot steer closed APIs over OpenRouter (tokenizer mismatch, no raw logits, per-token round trips) | [empirical:cited] arXiv 2401.08565 needs full logit access; OpenRouter exposes at most top-k logprobs |
| Sampled upstream outputs + cross-entropy give forward KL up to a constant entropy term | [empirical:cited] derivation in premises.md; standard |
| Frozen-base KL anchor costs no extra VRAM via disable_adapter() | [empirical:uncited] holds for PEFT adapters; not run here |
| Idle-only training with inference stopped avoids VRAM contention | [inferred] |
| Parity per bucket, not global | [inferred] design choice, kept |

## Premises that fail or are unproven (defects in the blueprint)
| # | Defect | Evidence in premises.md | Effect |
|---|---|---|---|
| D1 | Nothing writes `verified_win`. | Schema line 907 declares it; proxy.py inserts no value; no hook exists. | `sample_training_batch` filters `verified_win=1`, so it returns no rows. Training never starts. |
| D2 | `tool_valid` checks nothing. | `not tool_calls or isinstance(tool_calls, list)` is true for any list. | Bad tool calls pass the schema filter. |
| D3 | No streaming path. | proxy.py calls `resp.json()` on a non-stream post. | Harnesses that set `stream: true` break. `data["choices"]` raises on an upstream error body. |
| D4 | Parity gate is undefined. | `eval_shadow_parity.py` is named, never specified; `parity_score` starts 0.0 so the first candidate always clears the regression check. | "Parity" has no measurable meaning. |
| D5 | Held-out slice can leak. | Eval slice is "recent real prompts"; training samples the same stream. | Parity inflated by memorized prompts. |
| D6 | Platform mismatch. | systemd, `/mnt/external`, POSIX symlink rename, vLLM. Host is Windows 11. | Consolidator and atomic swap as written do not run here. vLLM has no native Windows build (not verified this session). **Partially resolved 2026-12-09:** local serving targets GGUF (`llama-server` / `ollama`) natively on Windows. |
| D7 | Qwen3.5-4B-Instruct id and tokenizer assumed. | Model id appears only in the script. | **Resolved 2026-12-09:** Operator specified `Jackrong/Qwopus3.5-4B-v3-MTP-GGUF:Q4_K_M` and `Jackrong/Kestrel-4B-Coder-GGUF:Q4_K_M` (both Qwen3.5-4B family). |
| D8 | Output-training terms ignored. | Distilling OpenRouter outputs into a local model. | Some providers restrict training on outputs. [empirical:uncited] check each oracle model's terms. |
| D9 | One bucket router for four harnesses. | Router keys on "traceback"/"architect" in the last message. | Different harnesses phrase prompts differently; bucket drift. Added scope (2026-12-08) makes this load-bearing. |
| D10 | QLoRA adapter served on a different base precision. | Train on 4-bit base, serve with vLLM LoRA. | Small quality gap possible. [inferred], not measured. With GGUF `Q4_K_M` serving, PEFT LoRA must also be converted to GGUF LoRA and validated at parity gate. |

## Resolved 2026-12-08 (observed)
- GPU: `Quadro RTX 5000 with Max-Q Design, 16384 MiB, 1145 MiB` used. Turing card: no native bf16 [empirical:uncited, from architecture generation], so 4-bit QLoRA of a 2B or 4B model fits; serve stack needs a Windows option.
- opencode sets `baseURL` per provider in `~\.config\opencode\opencode.json` (lines 9, 71, 168: OpenRouter, `http://127.0.0.1:8789/v1`, `http://127.0.0.1:11434/v1`). A proxy is one more provider entry. An older backup shows `http://127.0.0.1:4001/v1` already used, so something may listen on 8789 or 4001; check before choosing a port.
- `pi`, `hermes`, `opencode` all resolve on PATH.
- `pi` sets `baseUrl` per provider in `~\.pi\agent\models.json` (`ollama` -> `http://localhost:4000/v1`, `local-party` -> `http://127.0.0.1:11434/v1`, `"api": "openai-completions"`). `~\.pi\agent\settings.json` sets `defaultProvider: "local-party"`.
- `hermes` sets `model.provider: custom:litellm` and `providers.litellm.api: http://127.0.0.1:4000/v1` (`transport: chat_completions`) in `~\AppData\Local\hermes\config.yaml`.
- `~\.harness` is a policy/agent renderer (`tiers.toml`, `render_agents.py`), not a standalone LLM client; `[binding.litellm]` sets `base_url = "http://127.0.0.1:4000/v1"`.
- Listening ports observed on host: `4000` (LiteLLM), `8789`, and `11434` (Ollama).
- Existing hook/telemetry surfaces: `~\.claude\hooks\log_event.py` + `verify_gate.py`, `~\.harness\hooks\turn_write_log.py`, `~\.config\opencode\plugins\`, `~\.pi\agent\extensions\`, and `~\AppData\Local\hermes\{hooks,telemetry,state.db}`. None currently write a `verified_win` outcome to a proxy DB.

## Unknowns that gate design (still open)
- [unknown] Whether each harness sends a stable session or harness header on the wire (or needs per-harness `apiKey`/header config in LiteLLM/proxy). Gates the harness-tag requirement.
- [unknown] Exact per-harness outcome definition and hook integration (e.g., `verify_gate` pass, accepted diff, exit status) that maps to `verified_win`. Gates the outcome-signal requirement.

## Diaeresis: label vs content
Operator label: "parity". Content in premises.md: a 0.90 threshold on an undefined score. These are two different objects; parity needs its own definition before the active switch means anything.
