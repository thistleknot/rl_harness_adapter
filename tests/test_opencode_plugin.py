"""Tests for the opencode rl-proxy-outcomes plugin and provider config.

Spec: no governing spec found. Basis: operator instruction 2026-12-09
(Milestone 1 - Autonomous opencode integration).

Stage | Mechanism | Contract
--- | --- | ---
CLASSIFY | node calls classifyOutcome over a battery of bash outputs. | [mandatory]
E2E | node runs the real plugin hook against a live uvicorn proxy; verified_win is read back from sqlite. | [mandatory]
CONFIG | opencode.json parses and carries provider["rl-proxy"]. | [mandatory]

Preconditions: `node` on PATH; plugin and config under ~/.config/opencode.
Failure modes: missing node or plugin fails the test (no skip).
"""
from __future__ import annotations

import json
import socket
import subprocess
import threading
import time
from pathlib import Path

import httpx
import uvicorn

from rl_harness_proxy.proxy import ProxyConfig, create_app
from rl_harness_proxy.store import ProxyStore

OPENCODE_DIR = Path.home() / ".config" / "opencode"
PLUGIN = OPENCODE_DIR / "plugins" / "rl-proxy-outcomes.js"
CONFIG = OPENCODE_DIR / "opencode.json"

CLASSIFY_JS = """
const plugin = require(process.argv[1]);
const c = plugin.server.classifyOutcome;
const cases = JSON.parse(process.argv[2]);
console.log(JSON.stringify(cases.map(([tool, args, out]) => c(tool, args, out))));
"""

HOOK_JS = """
const plugin = require(process.argv[1]);
(async () => {
  const hooks = await plugin.server({});
  await hooks['tool.execute.after'](
    { tool: 'bash', sessionID: process.argv[2], args: { command: process.argv[3] } },
    { output: process.argv[4] },
  );
})();
"""


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _node(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["node", *args], capture_output=True, text=True, timeout=20, check=True)


def _insert(store: ProxyStore, session_id: str) -> int:
    return store.insert_trajectory(
        session_id=session_id, harness_id="opencode", bucket_id="opencode:coder",
        provider="local", model_used="kestrel-4b-coder", messages_json="[]",
        response_json="{}", reasoning_chars=0, has_valid_reasoning=False,
        tool_call_count=0, tokens_in=1, tokens_out=1, cost_usd=0.0,
        is_streamed=False, tool_valid=True, terms_eligible=True,
    )


def _win(store: ProxyStore, tid: int) -> int | None:
    with store.connect() as con:
        return con.execute("SELECT verified_win FROM trajectories WHERE id = ?", (tid,)).fetchone()[0]


def test_plugin_syntax_and_classify_battery() -> None:
    subprocess.run(["node", "--check", str(PLUGIN)], check=True, timeout=20)
    cases = [
        ["bash", {"command": "python -m pytest -v"}, "===== 5 passed in 0.3s ====="],
        ["bash", {"command": "pytest"}, "===== 1 failed, 4 passed in 0.3s ====="],
        ["bash", {"command": "npm test"}, "npm ERR! Test failed."],
        ["bash", {"command": "python -m unittest"}, "Ran 3 tests in 0.001s\n\nOK"],
        ["bash", {"command": "python -m unittest"}, "Ran 3 tests in 0.001s\n\nFAILED (failures=1)"],
        ["bash", {"command": "ls -la"}, "5 passed"],
        ["read", {"command": "pytest"}, "5 passed"],
        ["bash", {"command": "pytest"}, "collecting ..."],
        ["read", {"filePath": "missing.py"}, "Error: ENOENT: no such file"],
        ["edit", {}, {"isError": True, "output": "schema error: missing oldString"}],
        ["bash", {"command": "python -m unittest"}, "Ran 0 tests in 0.000s\n\nOK"],
    ]
    out = json.loads(_node("-e", CLASSIFY_JS, str(PLUGIN), json.dumps(cases)).stdout)
    assert out == [1, 0, 0, 1, 0, None, None, None, 0, 0, None]


def test_plugin_posts_outcome_to_live_proxy(tmp_path: Path) -> None:
    store = ProxyStore(tmp_path / "t.db")
    app = create_app(ProxyConfig(db_path=str(tmp_path / "t.db")), store)
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        for _ in range(100):
            try:
                if httpx.get(f"http://127.0.0.1:{port}/health", timeout=0.5).status_code == 200:
                    break
            except httpx.HTTPError:
                time.sleep(0.1)
        else:
            raise AssertionError("proxy did not start")

        env_url = f"http://127.0.0.1:{port}"
        ids = {name: _insert(store, name) for name in ("sess-pass", "sess-fail", "sess-skip")}
        runs = [
            ("sess-pass", "python -m pytest", "===== 3 passed in 0.1s ====="),
            ("sess-fail", "pytest -q", "===== 2 failed, 1 passed in 0.1s ====="),
            ("sess-skip", "ls", "3 passed"),
        ]
        import os
        env = {**os.environ, "RL_PROXY_URL": env_url}
        for sess, cmd, out in runs:
            subprocess.run(["node", "-e", HOOK_JS, str(PLUGIN), sess, cmd, out],
                           env=env, check=True, timeout=20)
        assert _win(store, ids["sess-pass"]) == 1
        assert _win(store, ids["sess-fail"]) == 0
        assert _win(store, ids["sess-skip"]) is None
    finally:
        server.should_exit = True
        thread.join(timeout=5)


HEADERS_JS = """
const plugin = require(process.argv[1]);
(async () => {
  const hooks = await plugin.server({});
  const results = [];
  for (const input of JSON.parse(process.argv[2])) {
    const output = { headers: {} };
    await hooks['chat.headers'](input, output);
    results.push(output.headers);
  }
  console.log(JSON.stringify(results));
})();
"""


def test_chat_headers_hook_sets_session_id() -> None:
    inputs = [{"sessionID": "ses_abc"}, {"sessionID": "ses_xyz"}, {}, {"sessionID": ""}]
    out = json.loads(_node("-e", HEADERS_JS, str(PLUGIN), json.dumps(inputs)).stdout)
    assert out == [{"x-session-id": "ses_abc"}, {"x-session-id": "ses_xyz"}, {}, {}]


def test_plugin_survives_proxy_down() -> None:
    env_port = _free_port()  # nothing listening
    import os
    env = {**os.environ, "RL_PROXY_URL": f"http://127.0.0.1:{env_port}"}
    started = time.time()
    subprocess.run(["node", "-e", HOOK_JS, str(PLUGIN), "s", "pytest", "1 passed"],
                   env=env, check=True, timeout=20)
    assert time.time() - started < 5


def test_opencode_config_has_rl_proxy_provider() -> None:
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    prov = cfg["provider"]["rl-proxy"]
    assert prov["options"]["baseURL"] == "http://127.0.0.1:4010/h/opencode/v1"
    assert {"qwopus35-4b-v3-mtp", "kestrel-4b-coder", "qwen4-9b"} <= set(prov["models"])
    assert all(m["reasoning"] is True for m in prov["models"].values())
    assert {"openrouter", "litellm", "local-party"} <= set(cfg["provider"])
