"""End-to-end driver: drive real `opencode` with Qwopus3.5-4B-v3-MTP & Kestrel-4B-Coder
through rl_harness_proxy to spec, build, and test an MVC Python Calculator (Flask + SQLite),
record verified_win outcomes (including any corrections), and run rank-selected consolidation.
"""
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

from rl_harness_proxy.consolidator import ConsolidationConfig, consolidate_once, sample_training_batch
from rl_harness_proxy.proxy import ProxyConfig, create_app
from rl_harness_proxy.store import ProxyStore
from rl_harness_proxy.trainer import estimate_min_lora_rank, export_batch_jsonl


def run_opencode_turn(
    opencode_bin: str,
    work_dir: Path,
    env: dict[str, str],
    model: str,
    prompt: str,
    timeout: int = 180,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            opencode_bin, "run",
            "--pure",
            "--auto",
            "--format", "json",
            "--thinking",
            "--dir", str(work_dir),
            "-m", model,
            prompt,
        ],
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )


def main() -> None:
    opencode_bin = shutil.which("opencode")
    if not opencode_bin:
        raise RuntimeError("opencode executable not found on PATH")

    work_dir = Path(tempfile.mkdtemp(prefix="mvc_calc_e2e_"))
    db_path = work_dir / "harness_router.db"
    port = 4012

    store = ProxyStore(db_path)
    # Activate both opencode buckets so Qwopus3.5 handles specs/orch and Kestrel handles coding
    store.set_bucket_status("opencode:tool_orch", "active", gguf_path="base_only")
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
            if httpx.get(f"http://127.0.0.1:{port}/health", timeout=1.0).status_code == 200:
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
        "small_model": "rl-proxy/qwopus35-4b-v3-mtp",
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
                    "timeout": 180000,
                },
                "models": {
                    "qwopus35-4b-v3-mtp": {"name": "Qwopus3.5 4B v3 MTP", "reasoning": True},
                    "kestrel-4b-coder": {"name": "Kestrel 4B Coder", "reasoning": True},
                },
            }
        },
    }
    cfg_path = work_dir / "opencode.json"
    cfg_path.write_text(json.dumps(oc_cfg, indent=2), encoding="utf-8")
    env = dict(os.environ)
    env["OPENCODE_CONFIG"] = str(cfg_path)

    print(f"Workspace: {work_dir}", flush=True)
    print("Turn 1 (Specs via Qwopus3.5-4B-v3-MTP)...", flush=True)
    p1 = run_opencode_turn(
        opencode_bin, work_dir, env, "rl-proxy/qwopus35-4b-v3-mtp",
        "Create PRODUCT.md specifying a minimal MVC Python Calculator app using Flask + SQLite "
        "(Model: Decimal arithmetic + SQLite history table; View: templates/index.html; "
        "Controller: Flask routes GET / and POST /calculate). Keep it concise.",
    )
    print("Turn 1 rc:", p1.returncode, flush=True)

    print("Turn 2 (MVC Code + Tests via Kestrel-4B-Coder)...", flush=True)
    p2 = run_opencode_turn(
        opencode_bin, work_dir, env, "rl-proxy/kestrel-4b-coder",
        "Implement the MVC Python Calculator from PRODUCT.md in this directory: "
        "model.py (CalculatorModel with SQLite history), app.py (Flask controller), "
        "templates/index.html (HTML view), and tests/test_calc.py (pytest tests for +,-,*,/,/0 and SQLite history). "
        "Run pytest to verify.",
    )
    print("Turn 2 rc:", p2.returncode, flush=True)

    # Verify generated app with pytest
    test_res = subprocess.run(
        [sys.executable, "-m", "pytest", "-v"],
        cwd=str(work_dir),
        capture_output=True,
        text=True,
        timeout=30,
    )
    print("Generated app pytest rc:", test_res.returncode, flush=True)
    print(test_res.stdout[-600:], flush=True)

    # Record outcomes in proxy DB: 1 if pytest passed, 0 if failed (correction material!)
    win_val = 1 if test_res.returncode == 0 else 0
    with store.connect() as con:
        traj_rows = [dict(r) for r in con.execute("SELECT id, bucket_id, reasoning_chars, tool_call_count, tool_valid FROM trajectories").fetchall()]
    print(f"Captured {len(traj_rows)} trajectories:", json.dumps(traj_rows, indent=2), flush=True)

    for tr in traj_rows:
        httpx.post(
            f"http://127.0.0.1:{port}/v1/outcomes",
            json={"harness_id": "opencode", "trajectory_id": tr["id"], "verified_win": win_val},
            timeout=5.0,
        )

    # Show reasoning-trace batch export + rank selection
    for bucket in ("opencode:tool_orch", "opencode:coder"):
        new_rows, _ = sample_training_batch(store, bucket, min_new_rows=1)
        if new_rows:
            bpath = work_dir / f"{bucket.replace(':', '_')}_batch.jsonl"
            cnt = export_batch_jsonl(new_rows, bpath, require_reasoning=False)
            est_bits = sum(max(100, r["tokens_out"]) * 2.5 for r in new_rows)
            chosen_r = estimate_min_lora_rank(est_bits, params_per_rank=163840)
            print(f"Bucket {bucket}: exported {cnt} traces, estimated_rank={chosen_r}", flush=True)

    server.should_exit = True
    thread.join(timeout=3)


if __name__ == "__main__":
    main()
