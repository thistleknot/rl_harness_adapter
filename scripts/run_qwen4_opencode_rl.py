"""Run Qwen4-only opencode development tasks through rl_harness_proxy.

Starts an in-process rl_harness_proxy (unless one is already healthy on --port),
loads NVIDIA_APIKEY from env or ..\\rl_v2\\.env, executes `opencode run --standalone
-m rl-proxy/qwen4-9b`, and prints captured trajectories + `agy-sweep` status.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import httpx
import uvicorn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl_harness_proxy.cli import main as cli_main
from rl_harness_proxy.log_translators import _is_test_tool_call, _text_looks_like_error, _text_looks_like_pass
from rl_harness_proxy.proxy import ProxyConfig, create_app
from rl_harness_proxy.store import ProxyStore

DEFAULT_TASK = (
    "Read rlv2/common/checkpoint.py and summarize how atomic checkpointing works, "
    "then run `C:\\Users\\user\\py310\\Scripts\\python.exe -m pytest -q tests/test_atomic_checkpoint.py` "
    "and report the exact pass/fail output."
)


def _load_nvidia_key(env_files: list[Path]) -> str:
    for var in ("NVIDIA_APIKEY", "NVIDIA_API_KEY"):
        if os.environ.get(var):
            return os.environ[var]
    for ef in env_files:
        if not ef.is_file():
            continue
        for line in ef.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() in ("NVIDIA_APIKEY", "NVIDIA_API_KEY"):
                val = v.strip().strip('"').strip("'")
                if val:
                    return val
    return ""


def _kill_tree(pid: int) -> None:
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, check=False)
    else:
        try:
            os.kill(pid, 9)
        except OSError:
            pass


def _run_opencode(
    opencode_bin: str,
    model: str,
    prompt: str,
    workdir: str,
    env: dict[str, str],
    timeout: int,
) -> tuple[int, list[tuple[str, int]]]:
    import queue

    proc = subprocess.Popen(
        [opencode_bin, "run", "--standalone", "--format", "json", "-m", model, prompt],
        cwd=workdir,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert proc.stdout is not None
    q: queue.Queue[str | None] = queue.Queue()

    def _reader() -> None:
        assert proc.stdout is not None
        for ln in proc.stdout:
            q.put(ln)
        q.put(None)

    threading.Thread(target=_reader, daemon=True).start()
    deadline = time.monotonic() + timeout
    saw_stop = False
    stop_grace_deadline: float | None = None
    observed_outcomes: list[tuple[str, int]] = []
    try:
        while True:
            now = time.monotonic()
            if now > deadline:
                _kill_tree(proc.pid)
                raise subprocess.TimeoutExpired(proc.args, timeout)
            if saw_stop and stop_grace_deadline and now > stop_grace_deadline:
                _kill_tree(proc.pid)
                return 0, observed_outcomes
            try:
                line = q.get(timeout=0.25)
            except queue.Empty:
                if proc.poll() is not None:
                    break
                continue
            if line is None:
                break
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                print(line, end="")
                continue
            etype = ev.get("type")
            part = ev.get("part") or {}
            sid = str(ev.get("sessionID") or part.get("sessionID") or "")
            if etype == "text":
                txt = part.get("text", "")
                if txt:
                    print(txt, end="", flush=True)
            elif etype == "tool_use":
                tool = str(part.get("tool") or "")
                state = part.get("state") or {}
                if tool in ("bash", "shell", "execute") and state.get("status") == "completed":
                    inp = state.get("input") or {}
                    out_txt = str(state.get("output") or "")
                    if _is_test_tool_call("bash", {"command": inp.get("command") or inp.get("cmd") or ""}):
                        if _text_looks_like_error(out_txt):
                            observed_outcomes.append((sid, 0))
                        elif _text_looks_like_pass(out_txt):
                            observed_outcomes.append((sid, 1))
            elif etype == "error":
                print(f"\n[opencode error] {ev.get('error')}", file=sys.stderr)
            elif etype == "step_finish" and part.get("reason") == "stop":
                saw_stop = True
                stop_grace_deadline = time.monotonic() + 2.0
        return proc.wait(timeout=5), observed_outcomes
    finally:
        if proc.poll() is None:
            _kill_tree(proc.pid)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _proxy_healthy(port: int) -> bool:
    try:
        return httpx.get(f"http://127.0.0.1:{port}/health", timeout=0.5).status_code == 200
    except httpx.HTTPError:
        return False


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run Qwen4-only opencode RL task via rl_harness_proxy.")
    ap.add_argument("--workdir", default=str(REPO_ROOT.parent / "rl_v2"))
    ap.add_argument("--db", default=str(REPO_ROOT / "harness_router.db"))
    ap.add_argument("--port", type=int, default=4010)
    ap.add_argument("--model", default="rl-proxy/qwen4-9b")
    ap.add_argument("--bucket", default="opencode:qwen4_research")
    ap.add_argument("--prompt", default=DEFAULT_TASK)
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--train", action="store_true", help="Run live agy-sweep instead of --dry-run.")
    args = ap.parse_args(argv)

    nvidia_key = _load_nvidia_key([Path(args.workdir) / ".env", REPO_ROOT / ".env", REPO_ROOT.parent / "rl_v2" / ".env"])
    if nvidia_key:
        os.environ.setdefault("NVIDIA_APIKEY", nvidia_key)

    port = args.port
    server: uvicorn.Server | None = None
    thread: threading.Thread | None = None
    store = ProxyStore(args.db)

    if not _proxy_healthy(port):
        app = create_app(ProxyConfig(db_path=str(args.db), held_out_rate=0.0), store)
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="info"))
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        for _ in range(100):
            if _proxy_healthy(port):
                break
            time.sleep(0.1)
        else:
            raise RuntimeError(f"rl_harness_proxy failed to start on port {port}")

    xdg_dir = Path(tempfile.gettempdir()) / "rl_proxy_opencode_xdg"
    (xdg_dir / "opencode" / "plugins").mkdir(parents=True, exist_ok=True)
    plugin_src = REPO_ROOT / "integrations" / "opencode" / "rl-proxy-outcomes.js"
    (xdg_dir / "opencode" / "plugins" / "rl-proxy-outcomes.js").write_text(
        plugin_src.read_text(encoding="utf-8"), encoding="utf-8"
    )
    (xdg_dir / "opencode" / "opencode.json").write_text(
        json.dumps(
            {
                "$schema": "https://opencode.ai/config.json",
                "provider": {
                    "rl-proxy": {
                        "name": "RL Harness Proxy",
                        "npm": "@ai-sdk/openai-compatible",
                        "options": {
                            "baseURL": f"http://127.0.0.1:{port}/h/opencode/v1",
                            "apiKey": "rl-proxy-local",
                        },
                        "models": {
                            "qwen4-9b": {
                                "name": "Qwen4 9B (RL Proxy)",
                                "reasoning": True,
                                "limit": {"context": 131072, "output": 4096},
                            }
                        },
                    }
                },
                "mcp": {},
                "instructions": [],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    opencode_bin = shutil.which("opencode") or "opencode"
    env = {
        **os.environ,
        "RL_PROXY_URL": f"http://127.0.0.1:{port}",
        "XDG_CONFIG_HOME": str(xdg_dir),
    }
    try:
        rc, outcomes = _run_opencode(opencode_bin, args.model, args.prompt, args.workdir, env, args.timeout)
        for sid, win in outcomes:
            if sid:
                store.record_outcome(verified_win=win, session_id=sid, harness_id="opencode")
        with store.connect() as con:
            rows = con.execute(
                """SELECT id, session_id, model_used, tool_valid, has_valid_reasoning, verified_win
                   FROM trajectories WHERE bucket_id = ? AND model_used LIKE '%qwen4%' ORDER BY id DESC LIMIT 10""",
                (args.bucket,),
            ).fetchall()
        print("\n\n=== Captured qwen4_research trajectories ===", flush=True)
        print(json.dumps([dict(r) for r in rows], indent=2), flush=True)

        if args.train:
            sweep_args = ["--db", str(args.db), "agy-sweep", "--bucket", args.bucket, "--min-new-rows", "1"]
            print("\n=== agy-sweep ===", flush=True)
            cli_main(sweep_args)
        else:
            from rl_harness_proxy.consolidator import sample_contrastive_batch, sample_training_batch
            pos, replay = sample_training_batch(store, args.bucket, min_new_rows=1)
            _, neg = sample_contrastive_batch(store, args.bucket, min_new_rows=1)
            print(
                f"\n=== Consolidation readiness ({args.bucket}) ===\n"
                + json.dumps({"new_positives": len(pos), "replay_positives": len(replay), "negatives": len(neg)}, indent=2),
                flush=True,
            )
        return rc
    finally:
        if server is not None and thread is not None:
            server.should_exit = True
            thread.join(timeout=5)


if __name__ == "__main__":
    raise SystemExit(main())
