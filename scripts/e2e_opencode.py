"""End-to-end driver: start rl_harness_proxy, drive real `opencode run`, verify trajectory & reasoning trace."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import httpx
import uvicorn

from rl_harness_proxy.consolidator import sample_training_batch
from rl_harness_proxy.proxy import ProxyConfig, create_app
from rl_harness_proxy.store import ProxyStore
from rl_harness_proxy.trainer import export_batch_jsonl


def main() -> None:
    work_dir = Path(tempfile.mkdtemp(prefix="opencode_e2e_"))
    db_path = work_dir / "e2e_harness.db"
    port = 4011

    store = ProxyStore(db_path)
    # Activate opencode:coder so it drives local Kestrel-4B-Coder-Q4_K_M.gguf via Ollama
    store.set_bucket_status("opencode:coder", "active", gguf_path="base_only")

    cfg = ProxyConfig(
        db_path=str(db_path),
        local_url="http://127.0.0.1:11434/v1/chat/completions",
        held_out_rate=0.0,
        default_harness="opencode",
    )
    app = create_app(cfg, store=store)

    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    for _ in range(30):
        try:
            r = httpx.get(f"http://127.0.0.1:{port}/health", timeout=1.0)
            if r.status_code == 200:
                break
        except Exception:
            time.sleep(0.2)

    global_cfg_path = Path.home() / ".config/opencode/opencode.json"
    disabled_mcps = {}
    if global_cfg_path.exists():
        gcfg = json.loads(global_cfg_path.read_text(encoding="utf-8"))
        disabled_mcps = {k: {"enabled": False} for k in gcfg.get("mcp", {})}

    oc_cfg = {
        "$schema": "https://opencode.ai/config.json",
        "model": "rl-proxy/kestrel-4b-coder",
        "small_model": "rl-proxy/kestrel-4b-coder",
        "lsp": False,
        "mcp": disabled_mcps,
        "default_agent": "build",
        "provider": {
            "rl-proxy": {
                "name": "RL Harness Proxy",
                "npm": "@ai-sdk/openai-compatible",
                "options": {
                    "baseURL": f"http://127.0.0.1:{port}/h/opencode/v1",
                    "apiKey": "local-proxy",
                    "timeout": 120000,
                },
                "models": {
                    "kestrel-4b-coder": {
                        "name": "Kestrel 4B Coder (via Proxy)",
                        "reasoning": True,
                    },
                    "qwopus35-4b-v3-mtp": {
                        "name": "Qwopus3.5 4B MTP (via Proxy)",
                        "reasoning": True,
                    },
                },
            }
        },
    }
    cfg_path = work_dir / "opencode.json"
    cfg_path.write_text(json.dumps(oc_cfg, indent=2), encoding="utf-8")

    env = dict(os.environ)
    env["OPENCODE_CONFIG"] = str(cfg_path)

    opencode_bin = shutil.which("opencode")
    if not opencode_bin:
        raise RuntimeError("opencode executable not found on PATH")
    print("Running real opencode against rl_harness_proxy...", flush=True)
    proc = subprocess.run(
        [
            opencode_bin, "run",
            "--pure",
            "--format", "json",
            "--thinking",
            "--dir", str(work_dir),
            "-m", "rl-proxy/kestrel-4b-coder",
            "Reply with only the single Python function: def square(x): return x * x",
        ],
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=90,
    )
    print("opencode exit:", proc.returncode, flush=True)
    if proc.returncode != 0:
        print("opencode stderr:", proc.stderr[:1000], flush=True)

    with store.connect() as con:
        rows = [dict(r) for r in con.execute("SELECT id, session_id, harness_id, bucket_id, provider, model_used, reasoning_chars, has_valid_reasoning, tool_valid, is_streamed FROM trajectories").fetchall()]
    print("Logged trajectories:", json.dumps(rows, indent=2))

    if rows:
        tid = rows[-1]["id"]
        out_resp = httpx.post(
            f"http://127.0.0.1:{port}/v1/outcomes",
            json={"harness_id": "opencode", "trajectory_id": tid, "verified_win": 1},
            timeout=5.0,
        )
        print("Outcome post:", out_resp.status_code, out_resp.json())
        new_rows, _ = sample_training_batch(store, rows[-1]["bucket_id"], min_new_rows=1)
        batch_path = work_dir / "train_batch.jsonl"
        written = export_batch_jsonl(new_rows, batch_path, require_reasoning=False)
        print(f"Exported {written} training record(s) to {batch_path}")
        print(batch_path.read_text(encoding="utf-8")[:800])

    server.should_exit = True
    thread.join(timeout=3)


if __name__ == "__main__":
    main()
