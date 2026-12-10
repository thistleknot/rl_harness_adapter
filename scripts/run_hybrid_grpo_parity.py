"""Hybrid Off-Policy + On-Policy GRPO + Schulman k3 KL parity driver (per docs/references/gemini.md).

Pipeline:
1. Pin 12 train + 12 disjoint held-out items (6 regex-escaping grep + 6 read/bash/glob/write).
2. BEFORE: score base Kestrel-4B-Coder-Q4_K_M on llama-server (same server as AFTER).
3. ROLLOUT: sample G=3 on-policy rollouts per train prompt at temperature=0.7 from llama-server,
   score with deterministic verifier; if 0/3 pass, inject the verified off-policy oracle rollout.
4. TRAIN: run_hybrid_grpo_training (4-bit nf4, fp16, kl_beta=0.05, clip_eps=0.2, lora_r=8).
5. CONVERT + AFTER: convert PEFT -> adapter.gguf, score AFTER on llama-server --lora.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rl_harness_proxy.gguf_lora import convert_peft_to_gguf_lora
from rl_harness_proxy.store import ProxyStore
from rl_harness_proxy.trainer import run_hybrid_grpo_training
from scripts.run_real_qlora_parity import (
    BASE_GGUF,
    BUCKET,
    HF_REPO,
    KEY_ARG,
    TOOL_SCHEMAS,
    TOOLS,
    evaluate,
    ollama_base_gguf_path,
    schema_hash,
    unload_all_ollama,
)

TRAIN_ITEMS = [
    ("Search the code for the text TODO(billing)", "grep", {"pattern": "TODO\\(billing\\)"}, "Searching contents is grep; parentheses are regex metacharacters so escape them."),
    ("Grep for the exact string err.code(500)", "grep", {"pattern": "err\\.code\\(500\\)"}, "Dot and parentheses are regex metacharacters; escape them with backslashes."),
    ("Search the repo for user[admin]", "grep", {"pattern": "user\\[admin\\]"}, "Square brackets are regex character classes; escape them for literal match."),
    ("Find occurrences of price$usd in the codebase", "grep", {"pattern": "price\\$usd"}, "Dollar sign is a regex anchor; escape it as \\$."),
    ("Search files for retry+backoff", "grep", {"pattern": "retry\\+backoff"}, "Plus is a regex quantifier; escape it as \\+."),
    ("Look for calls to parse(v1) in source", "grep", {"pattern": "parse\\(v1\\)"}, "Parentheses must be escaped in grep regex."),
    ("Show me the contents of src/app/config.py", "read", {"filePath": "src/app/config.py"}, "Reading a file maps to read with filePath."),
    ("Run the command `git status --short` for me", "bash", {"command": "git status --short", "description": "Show short git status"}, "Running a shell command maps to bash with command and description."),
    ("Find every file matching **/*.toml", "glob", {"pattern": "**/*.toml"}, "Matching file paths by pattern maps to glob."),
    ("Create notes/todo.md containing the line ship it", "write", {"filePath": "notes/todo.md", "content": "ship it\n"}, "Creating a file with exact content maps to write."),
    ("Open lib/utils/strings.ts", "read", {"filePath": "lib/utils/strings.ts"}, "Opening a file maps to read."),
    ("Execute `docker compose ps` and tell me what is running", "bash", {"command": "docker compose ps", "description": "List compose services"}, "Executing a command maps to bash."),
]

HELD_OUT_ITEMS = [
    ("Grep the repo for the string FIXME(auth)", "grep", {"pattern": "FIXME\\(auth\\)"}, "Escape parentheses in grep regex."),
    ("Search the codebase for rate_limit(v2)", "grep", {"pattern": "rate_limit\\(v2\\)"}, "Escape parentheses in grep regex."),
    ("Search files for role[guest]", "grep", {"pattern": "role\\[guest\\]"}, "Escape square brackets in grep regex."),
    ("Grep for the literal text total$eur", "grep", {"pattern": "total\\$eur"}, "Escape dollar sign in grep regex."),
    ("Search the repo for cache+miss", "grep", {"pattern": "cache\\+miss"}, "Escape plus sign in grep regex."),
    ("Find uses of foo.bar(1) across the repo", "grep", {"pattern": "foo\\.bar\\(1\\)"}, "Escape dot and parentheses in grep regex."),
    ("Display the file packages/core/index.js", "read", {"filePath": "packages/core/index.js"}, "Read file at path."),
    ("Run `pytest -q tests/unit` please", "bash", {"command": "pytest -q tests/unit", "description": "Run unit tests quietly"}, "Run shell command via bash."),
    ("Find files matching src/**/*.rs", "glob", {"pattern": "src/**/*.rs"}, "Glob for pattern."),
    ("Save the text hello world into out/greeting.txt", "write", {"filePath": "out/greeting.txt", "content": "hello world\n"}, "Write content to path."),
    ("What is in config/settings.yaml?", "read", {"filePath": "config/settings.yaml"}, "Read file."),
    ("Run `npm run lint -- --fix` in the project", "bash", {"command": "npm run lint -- --fix", "description": "Run linter with autofix"}, "Run command via bash."),
]


def seed_slices(store: ProxyStore) -> None:
    with store.connect() as con:
        if con.execute("SELECT COUNT(*) FROM trajectories WHERE session_id LIKE 'grpo-%'").fetchone()[0]:
            return
    for held_out, items in ((False, TRAIN_ITEMS), (True, HELD_OUT_ITEMS)):
        for i, (prompt, tool, args, think) in enumerate(items):
            msg = {
                "role": "assistant", "reasoning_content": think, "content": "",
                "tool_calls": [{"id": f"call_{i}", "type": "function", "function": {"name": tool, "arguments": json.dumps(args)}}],
            }
            tid = store.insert_trajectory(
                session_id=f"grpo-{'ho' if held_out else 'tr'}-{i}", harness_id="opencode", bucket_id=BUCKET,
                provider="openrouter", model_used="qwen/qwen3.8-flash",
                messages_json=json.dumps([{"role": "user", "content": prompt}]), response_json=json.dumps(msg),
                reasoning_chars=len(think), has_valid_reasoning=True, tool_call_count=1,
                tokens_in=50, tokens_out=60, cost_usd=0.0, is_streamed=False,
                tool_valid=True, terms_eligible=True, is_held_out=held_out, verified_win=1,
            )
            if held_out:
                with store.connect() as con:
                    con.execute(
                        "INSERT INTO eval_slice_items (bucket_id, trajectory_id, oracle_outcome, declared_schema_hash) VALUES (?, ?, 1, ?)",
                        (BUCKET, tid, schema_hash()),
                    )


def score_msg(msg: dict[str, Any], want_tool: str, want_args: dict[str, Any]) -> float:
    calls = msg.get("tool_calls") or []
    if not calls:
        return 0.0
    fn = calls[0]["function"]
    try:
        got = json.loads(fn.get("arguments") or "{}")
    except json.JSONDecodeError:
        got = {}
    req_keys = TOOLS[want_tool][1] if fn.get("name") == want_tool else []
    ok = (
        fn.get("name") == want_tool
        and all(k in got for k in req_keys)
        and got.get(KEY_ARG[want_tool]) == want_args[KEY_ARG[want_tool]]
    )
    return 1.0 if ok else 0.0


def to_trainer_rollout(prompt: str, msg: dict[str, Any], reward: float, policy_source: str) -> dict[str, Any]:
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    body = msg.get("content") or ""
    content = f"<think>\n{reasoning}\n</think>\n{body}".strip() if reasoning else body
    assistant: dict[str, Any] = {"role": "assistant", "content": content}
    if msg.get("tool_calls"):
        norm_calls = []
        for tc in msg["tool_calls"]:
            fn = tc["function"]
            raw_args = fn.get("arguments", "{}")
            args_dict = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            norm_calls.append({"type": "function", "function": {"name": fn["name"], "arguments": args_dict}})
        assistant["tool_calls"] = norm_calls
    return {
        "messages": [{"role": "user", "content": prompt}, assistant],
        "tools": TOOL_SCHEMAS,
        "reward": reward,
        "policy_source": policy_source,
    }


def start_llama_server(server_exe: str, base_gguf: str, port: int, log_path: Path, lora: Path | None = None) -> tuple[subprocess.Popen, Any]:
    cmd = [server_exe, "-m", base_gguf, "--port", str(port), "-ngl", "99", "-c", "8192", "--jinja"]
    if lora is not None:
        cmd += ["--lora", str(lora)]
    log_f = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT)
    url = f"http://127.0.0.1:{port}"
    for _ in range(180):
        if proc.poll() is not None:
            log_f.close()
            raise RuntimeError(f"llama-server exited early rc={proc.returncode}")
        try:
            if httpx.get(f"{url}/health", timeout=2).status_code == 200:
                return proc, log_f
        except httpx.HTTPError:
            pass
        time.sleep(1)
    proc.terminate()
    log_f.close()
    raise RuntimeError("llama-server health timeout")


def main() -> None:
    workdir = Path("adapters/m3_grpo_parity")
    workdir.mkdir(parents=True, exist_ok=True)
    server_exe = r"C:\Users\user\llama.cpp-bin\llama-server.exe"
    base_gguf = ollama_base_gguf_path(BASE_GGUF)
    store = ProxyStore(workdir / "grpo.db")
    seed_slices(store)
    expected = {p: (tool, args) for p, tool, args, _ in HELD_OUT_ITEMS}

    unload_all_ollama()

    # 1. BEFORE + On-policy rollouts on base llama-server
    port = 18089
    proc, log_f = start_llama_server(server_exe, base_gguf, port, workdir / "llama_base.log")
    groups: list[list[dict[str, Any]]] = []
    try:
        url = f"http://127.0.0.1:{port}"
        before = evaluate(store, "llama-server-base", expected, url)
        print(f"[BEFORE] parity={before:.4f}", flush=True)

        for idx, (prompt, tool, args, think) in enumerate(TRAIN_ITEMS):
            group: list[dict[str, Any]] = []
            for k in range(3):
                r = httpx.post(
                    f"{url}/v1/chat/completions",
                    json={"model": "base", "messages": [{"role": "user", "content": prompt}],
                          "tools": TOOL_SCHEMAS, "temperature": 0.7, "seed": 100 + k, "max_tokens": 512},
                    timeout=120,
                )
                r.raise_for_status()
                msg = r.json()["choices"][0]["message"]
                rew = score_msg(msg, tool, args)
                group.append(to_trainer_rollout(prompt, msg, rew, "on_policy"))

            wins = sum(int(x["reward"] == 1.0) for x in group)
            if wins == 0:
                # Hint-injected off-policy oracle fallback (per docs/references/gemini.md)
                oracle_msg = {
                    "role": "assistant", "reasoning_content": think, "content": "",
                    "tool_calls": [{"id": f"ora_{idx}", "type": "function", "function": {"name": tool, "arguments": json.dumps(args)}}],
                }
                group[-1] = to_trainer_rollout(prompt, oracle_msg, 1.0, "off_policy")
            print(f"[rollout] train[{idx}] tool={tool} on_policy_wins={wins}/3", flush=True)
            groups.append(group)
    finally:
        proc.terminate()
        proc.wait(timeout=30)
        log_f.close()

    # 2. Hybrid Off-Policy / On-Policy GRPO Training
    peft_dir = workdir / "peft_grpo"
    run_hybrid_grpo_training(
        hf_repo=HF_REPO,
        groups=groups,
        output_dir=peft_dir,
        kl_beta=0.05,
        clip_eps=0.2,
        lora_r=8,
        lr=1.5e-4,
        epochs=3,
        max_length=1024,
    )
    gguf_out = convert_peft_to_gguf_lora(peft_dir, HF_REPO, workdir / "adapter_grpo.gguf")
    print(f"[CONVERT] {gguf_out} ({gguf_out.stat().st_size} bytes)", flush=True)

    # 3. AFTER on llama-server --lora
    proc2, log_f2 = start_llama_server(server_exe, base_gguf, port, workdir / "llama_lora.log", lora=gguf_out)
    try:
        after = evaluate(store, "llama-server-grpo-lora", expected, f"http://127.0.0.1:{port}")
    finally:
        proc2.terminate()
        proc2.wait(timeout=30)
        log_f2.close()

    result = {"before": before, "after": after, "delta": after - before, "n_held_out": len(HELD_OUT_ITEMS)}
    (workdir / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[RESULT] before={before:.4f} after={after:.4f} delta={after - before:+.4f}", flush=True)


if __name__ == "__main__":
    main()
