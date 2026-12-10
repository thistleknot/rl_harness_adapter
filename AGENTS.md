# AGENTS.md — rl_harness_proxy

## Environment & Runtime
- **Platform:** Windows 11. Do not use `systemd`, POSIX symlinks, or Linux-only `vLLM` commands.
- **Python:** Always use `C:\Users\user\py310\Scripts\python.exe` explicitly (bare `python` on PATH may resolve to `AppData\...\Python310` without project deps).
- **Models:**
  - `qwopus35-4b-v3-mtp`: `Jackrong/Qwopus3.5-4B-v3-MTP` / `hf.co/Jackrong/Qwopus3.5-4B-v3-MTP-GGUF:Qwopus3.5-4B-v3-MTP-Q4_K_M.gguf`
  - `kestrel-4b-coder`: `Jackrong/Kestrel-4B-Coder` / `hf.co/Jackrong/Kestrel-4B-Coder-GGUF:Kestrel-4B-Coder-Q4_K_M.gguf`

## Verification Discipline
- Run `C:\Users\user\py310\Scripts\python.exe -m pytest -v` after every code change and report exact pass/fail counts.
- Run `C:\Users\user\py310\Scripts\python.exe C:\Users\user\.agents\skills\sw-design\scripts\verify_deliverables.py .` after any `.specs/` change.
- Clean up any `.tmp/` scratch scripts (e.g., `.tmp/add_provider.js`) before finishing a task.
- Never claim completion without running the relevant check after the final edit.

## Learned Guardrails (from Claude reviews)
- **Session ID alignment (2026-12-09):** `rl-proxy-outcomes.js` initially posted `input.sessionID` while `proxy.py` defaulted to `"default"` when `x-session-id` header was absent, which would 404 in live `opencode`. Always ensure `'chat.headers'` sets `x-session-id` or `POST /v1/outcomes` matches the logged `session_id`.
- **No scratch leftovers (2026-12-09):** Remove temporary helper scripts in `.tmp/` (e.g., `.tmp/add_provider.js`) before reporting completion.
