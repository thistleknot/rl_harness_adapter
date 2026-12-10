"""End-to-end driver: run real `hermes chat` through rl_harness_proxy and verify trajectory + outcome."""
from __future__ import annotations

import json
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
    hermes_bin = shutil.which("hermes")
    if not hermes_bin:
        raise RuntimeError("hermes executable not found on PATH")

    work_dir = Path(tempfile.mkdtemp(prefix="hermes_e2e_"))
    db_path = work_dir / "hermes_e2e.db"
    port = 4013

    store = ProxyStore(db_path)
    store.set_bucket_status("hermes:tool_orch", "active", gguf_path="base_only")
    store.set_bucket_status("hermes:coder", "active", gguf_path="base_only")

    cfg = ProxyConfig(
        db_path=str(db_path),
        local_url="http://127.0.0.1:11434/v1/chat/completions",
        held_out_rate=0.0,
        default_harness="hermes",
    )
    app = create_app(cfg, store=store)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    for _ in range(30):
        try:
            if httpx.get(f"http://127.0.0.1:{port}/health", timeout=1.0).status_code == 200:
                break
        except Exception:
            time.sleep(0.2)

    print("Running real hermes chat against rl_harness_proxy...", flush=True)
    proc = subprocess.run(
        [
            hermes_bin, "chat",
            "--base-url", f"http://127.0.0.1:{port}/h/hermes/v1",
            "--api-key", "local-proxy",
            "-m", "kestrel-4b-coder",
            "--oneshot", "-Q", "--safe-mode",
            "--max-turns", "2",
            "-q", "Reply with only the single Python function: def square(x): return x * x",
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=90,
    )
    print("hermes exit:", proc.returncode, flush=True)
    print("hermes stdout:", proc.stdout[:500], flush=True)
    if proc.returncode != 0:
        print("hermes stderr:", proc.stderr[:800], flush=True)

    with store.connect() as con:
        rows = [
            dict(r)
            for r in con.execute(
                "SELECT id, session_id, harness_id, bucket_id, provider, model_used, reasoning_chars, has_valid_reasoning, tool_valid, is_streamed FROM trajectories"
            ).fetchall()
        ]
    print("Logged hermes trajectories:", json.dumps(rows, indent=2), flush=True)

    if rows:
        tid = rows[-1]["id"]
        out_resp = httpx.post(
            f"http://127.0.0.1:{port}/v1/outcomes",
            json={"harness_id": "hermes", "trajectory_id": tid, "verified_win": 1},
            timeout=5.0,
        )
        print("Outcome post:", out_resp.status_code, out_resp.json(), flush=True)
        new_rows, _ = sample_training_batch(store, rows[-1]["bucket_id"], min_new_rows=1)
        bpath = work_dir / "hermes_train_batch.jsonl"
        written = export_batch_jsonl(new_rows, bpath, require_reasoning=False)
        print(f"Exported {written} hermes training record(s) to {bpath}", flush=True)

    server.should_exit = True
    thread.join(timeout=3)


if __name__ == "__main__":
    main()
