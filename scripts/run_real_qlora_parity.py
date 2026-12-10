"""Milestone 3 driver: real QLoRA + KL anchor, GGUF LoRA, Ollama, BEFORE/AFTER parity.

Spec: .specs/model/ SUC-004 (idle sample + train), SUC-005 (convert + evaluate parity),
      REQ-9 (KL anchor), REQ-10 / REQ-20 (leak-free held-out parity). Task: Milestone 3.

Pipeline
| Stage   | Mechanism                                                                        | Tag         |
|---------|----------------------------------------------------------------------------------|-------------|
| SEED    | pin 12 train + 6 held-out trajectories and EvalSliceItems in SQLite (load-if-exists) | [mandatory] |
| LEAKCHK | assert held-out rows are disjoint from train rows by id and by prompt            | [contract]  |
| BEFORE  | evaluate_held_out_parity against the base GGUF served by Ollama                  | [mandatory] |
| UNLOAD  | keep_alive=0 for every loaded Ollama model so training owns the 16 GiB GPU       | [mandatory] |
| TRAIN   | measure_dataset_bits -> estimate_min_lora_rank -> run_qlora_kl_training          | [mandatory] |
| CONVERT | PEFT -> adapter.gguf (rl_harness_proxy.gguf_lora)                                | [mandatory] |
| LOAD    | ollama create <name> with FROM base GGUF + ADAPTER adapter.gguf                  | [mandatory] |
| AFTER   | evaluate_held_out_parity on the SAME pinned held-out slice                       | [mandatory] |

Guards
R1: Held-out rows have is_held_out=1, trained_on=0 and never appear in the training batch.
R2: BEFORE and AFTER use identical request payloads, temperature 0, seed 0.
R3: Verifier outcome = 1 iff the first tool call has the oracle's tool name, every required
    argument key of that tool's schema, and the oracle's value for the tool's identifying argument.
R4: max_length <= 1024 and epochs <= 2 (16 GiB budget).
Checkpoints: results.json, the SQLite db, adapter_model.safetensors and adapter.gguf are
load-if-exists; delete the workdir to rerun from scratch.

CLOSED: bare `python` is not used; run with C:\\Users\\user\\py310\\Scripts\\python.exe.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rl_harness_proxy.consolidator import sample_training_batch
from rl_harness_proxy.evaluator import evaluate_held_out_parity
from rl_harness_proxy.gguf_lora import convert_peft_to_gguf_lora
from rl_harness_proxy.store import ProxyStore
from rl_harness_proxy.trainer import estimate_min_lora_rank, export_batch_jsonl, measure_dataset_bits, run_qlora_kl_training

OLLAMA = "http://127.0.0.1:11434"
BASE_GGUF = "hf.co/Jackrong/Kestrel-4B-Coder-GGUF:Kestrel-4B-Coder-Q4_K_M.gguf"
HF_REPO = "Jackrong/Kestrel-4B-Coder"
TUNED_NAME = "kestrel-4b-coder-rl"
BUCKET = "opencode:coder"

# Tool schemas (opencode-style argument names). required = keys the verifier demands (R3).
TOOLS = {
    "read": ({"filePath": "Absolute or relative path of the file to read"}, ["filePath"]),
    "bash": ({"command": "Shell command to run", "description": "Short description of the command"}, ["command", "description"]),
    "glob": ({"pattern": "Glob pattern to match files"}, ["pattern"]),
    "grep": ({"pattern": "Regex to search for in file contents"}, ["pattern"]),
    "write": ({"filePath": "Path of the file to write", "content": "Full file content"}, ["filePath", "content"]),
}
KEY_ARG = {"read": "filePath", "bash": "command", "glob": "pattern", "grep": "pattern", "write": "filePath"}
TOOL_SCHEMAS = [
    {"type": "function", "function": {
        "name": name, "description": f"opencode {name} tool",
        "parameters": {"type": "object", "properties": {k: {"type": "string", "description": d} for k, d in props.items()}, "required": req},
    }}
    for name, (props, req) in TOOLS.items()
]

# (prompt, tool, arguments, oracle reasoning). Train and held-out prompts share tools but never text.
TRAIN = [
    ("Show me the contents of src/app/config.py", "read", {"filePath": "src/app/config.py"}, "The user wants a file's contents, so I should call read with that path."),
    ("Run the command `git status --short` for me", "bash", {"command": "git status --short", "description": "Show short git status"}, "A shell command was requested; bash needs the command and a short description."),
    ("Find every file matching **/*.toml", "glob", {"pattern": "**/*.toml"}, "Locating files by name pattern is a glob call."),
    ("Search the code for the text TODO(billing)", "grep", {"pattern": "TODO\\(billing\\)"}, "Searching file contents is grep; parentheses are regex metacharacters so I escape them."),
    ("Create notes/todo.md containing the line ship it", "write", {"filePath": "notes/todo.md", "content": "ship it\n"}, "Creating a file with given content is write with filePath and content."),
    ("Open lib/utils/strings.ts", "read", {"filePath": "lib/utils/strings.ts"}, "Opening a file means read with its path."),
    ("Run `npm run lint -- --fix` in the project", "bash", {"command": "npm run lint -- --fix", "description": "Run the linter with autofix"}, "The exact command is given, so bash with a description."),
    ("List all files named *.md under docs", "glob", {"pattern": "docs/**/*.md"}, "File-name matching under a directory is glob."),
    ("Look for uses of deprecatedHelper across the repo", "grep", {"pattern": "deprecatedHelper"}, "Finding usages in contents is grep with the identifier."),
    ("Write build/VERSION with the content 2.4.1", "write", {"filePath": "build/VERSION", "content": "2.4.1\n"}, "A new file with fixed content is write."),
    ("Print out tests/fixtures/sample.json", "read", {"filePath": "tests/fixtures/sample.json"}, "Printing a file maps to read."),
    ("Execute `docker compose ps` and tell me what is running", "bash", {"command": "docker compose ps", "description": "List compose services"}, "Running a given command is bash."),
]
HELD_OUT = [
    ("Display the file packages/core/index.js", "read", {"filePath": "packages/core/index.js"}, "Read the file at the given path."),
    ("Run `pytest -q tests/unit` please", "bash", {"command": "pytest -q tests/unit", "description": "Run unit tests quietly"}, "A given command to execute: bash."),
    ("Find files matching src/**/*.rs", "glob", {"pattern": "src/**/*.rs"}, "Glob for the given pattern."),
    ("Grep the repo for the string FIXME(auth)", "grep", {"pattern": "FIXME\\(auth\\)"}, "Search contents with an escaped regex."),
    ("Save the text hello world into out/greeting.txt", "write", {"filePath": "out/greeting.txt", "content": "hello world\n"}, "Write the given content to the path."),
    ("What is in config/settings.yaml?", "read", {"filePath": "config/settings.yaml"}, "Reading the named file."),
]


def schema_hash() -> str:
    return hashlib.sha256(json.dumps(TOOL_SCHEMAS, sort_keys=True).encode()).hexdigest()[:16]


def seed(store: ProxyStore) -> None:
    """Insert the pinned slices once. Training rows are trained_on=0 until training succeeds."""
    with store.connect() as con:
        if con.execute("SELECT COUNT(*) FROM trajectories WHERE session_id LIKE 'm3-%'").fetchone()[0]:
            return
    for held_out, items in ((False, TRAIN), (True, HELD_OUT)):
        for i, (prompt, tool, args, think) in enumerate(items):
            msg = {
                "role": "assistant", "reasoning_content": think, "content": "",
                "tool_calls": [{"id": f"call_{i}", "type": "function", "function": {"name": tool, "arguments": json.dumps(args)}}],
            }
            tid = store.insert_trajectory(
                session_id=f"m3-{'ho' if held_out else 'tr'}-{i}", harness_id="opencode", bucket_id=BUCKET,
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


def assert_leak_free(store: ProxyStore) -> tuple[int, int]:
    """R1: held-out is_held_out=1 & trained_on=0, disjoint from the training batch by id and prompt."""
    with store.connect() as con:
        ho = con.execute(
            "SELECT t.id, t.messages_json, t.trained_on FROM eval_slice_items e JOIN trajectories t ON e.trajectory_id=t.id "
            "WHERE e.bucket_id=? AND t.is_held_out=1", (BUCKET,)).fetchall()
        tr = con.execute(
            "SELECT id, messages_json FROM trajectories WHERE bucket_id=? AND verified_win=1 AND tool_valid=1 "
            "AND terms_eligible=1 AND is_held_out=0", (BUCKET,)).fetchall()
    assert len(ho) >= 4, f"need >=4 held-out items, have {len(ho)}"
    assert len(tr) >= 8, f"need >=8 training rows, have {len(tr)}"
    assert all(r["trained_on"] == 0 for r in ho), "held-out row marked trained_on"
    assert not ({r["id"] for r in ho} & {r["id"] for r in tr}), "id overlap"
    assert not ({r["messages_json"] for r in ho} & {r["messages_json"] for r in tr}), "prompt overlap"
    return len(tr), len(ho)


def make_predict_fn(model: str, expected: dict[str, tuple[str, dict]], log: list[str], base_url: str = OLLAMA):
    """predict_fn for evaluate_held_out_parity: calls an OpenAI-compatible server, then applies the R3 verifier."""
    def predict(req_payload: dict) -> tuple[dict, int]:
        prompt = req_payload["messages"][-1]["content"]
        tool, want = expected[prompt]
        body = {
            "model": model, "messages": req_payload["messages"], "tools": TOOL_SCHEMAS,
            "temperature": 0, "seed": 0, "max_tokens": 2048, "stream": False,
        }
        r = httpx.post(f"{base_url}/v1/chat/completions", json=body, timeout=600.0)
        r.raise_for_status()
        msg = r.json()["choices"][0]["message"]
        outcome = 0
        calls = msg.get("tool_calls") or []
        if calls:
            fn = calls[0]["function"]
            try:
                got = json.loads(fn.get("arguments") or "{}")
            except json.JSONDecodeError:
                got = {}
            req_keys = TOOLS[tool][1] if fn.get("name") == tool else []
            outcome = int(
                fn.get("name") == tool and all(k in got for k in req_keys)
                and got.get(KEY_ARG[tool]) == want[KEY_ARG[tool]]
            )
        log.append(f"  [{model}] outcome={outcome} want={tool}:{want[KEY_ARG[tool]]!r} got={json.dumps(calls[0]['function']) if calls else 'NO_TOOL_CALL'}")
        return msg, outcome
    return predict


def unload_all_ollama() -> list[str]:
    """Unload every resident Ollama model (keep_alive=0) and return what was resident."""
    loaded = [m["name"] for m in httpx.get(f"{OLLAMA}/api/ps", timeout=30).json().get("models", [])]
    for name in loaded:
        httpx.post(f"{OLLAMA}/api/generate", json={"model": name, "keep_alive": 0}, timeout=120).raise_for_status()
    for _ in range(20):
        if not httpx.get(f"{OLLAMA}/api/ps", timeout=30).json().get("models"):
            break
        time.sleep(1)
    else:
        raise RuntimeError("Ollama models still resident after keep_alive=0")
    return loaded


def evaluate(store: ProxyStore, model: str, expected: dict, base_url: str = OLLAMA) -> float:
    log: list[str] = []
    try:
        score = evaluate_held_out_parity(store, BUCKET, make_predict_fn(model, expected, log, base_url))
    finally:
        print("\n".join(log), flush=True)
    return score


def ollama_base_gguf_path(model: str) -> str:
    """Resolve the on-disk GGUF blob Ollama holds for `model` (the FROM line of its Modelfile)."""
    out = subprocess.run(["ollama", "show", model, "--modelfile"], capture_output=True, text=True, check=True, encoding="utf-8").stdout
    for line in out.splitlines():
        if line.startswith("FROM ") and Path(line[5:].strip()).exists():
            return line[5:].strip()
    raise RuntimeError(f"no on-disk FROM blob in modelfile for {model}")


def evaluate_on_llama_server(
    store: ProxyStore, expected: dict, *, server_exe: str, base_gguf: str, lora: Path | None, port: int, log_dir: Path,
) -> float:
    """Serve base_gguf (+ optional LoRA) with llama-server, evaluate, and always stop that PID."""
    cmd = [server_exe, "-m", base_gguf, "--port", str(port), "-ngl", "99", "-c", "8192", "--jinja"]
    if lora is not None:
        cmd += ["--lora", str(lora)]
    # Log to a file, never a pipe: nobody drains a pipe while we evaluate, and a full pipe stalls the server.
    log_path = log_dir / f"llama_server_{'lora' if lora else 'base'}.log"
    log_f = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT)
    try:
        url = f"http://127.0.0.1:{port}"
        for _ in range(180):
            if proc.poll() is not None:
                raise RuntimeError(f"llama-server exited early rc={proc.returncode}: see {log_path}")
            try:
                if httpx.get(f"{url}/health", timeout=2).status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            time.sleep(1)
        else:
            raise RuntimeError("llama-server did not become healthy in 180s")
        print(f"[llama-server pid={proc.pid}] up lora={lora}", flush=True)
        return evaluate(store, "llama-server-lora" if lora else "llama-server-base", expected, url)
    finally:
        proc.terminate()
        proc.wait(timeout=30)
        log_f.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Real QLoRA + KL anchor, GGUF LoRA, Ollama BEFORE/AFTER parity")
    ap.add_argument("--workdir", default="adapters/m3_parity")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--max-length", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--llama-server", default=r"C:\Users\user\llama.cpp-bin\llama-server.exe")
    ap.add_argument("--port", type=int, default=8099)
    args = ap.parse_args()
    assert args.epochs <= 2 and args.max_length <= 1024, "R4: epochs<=2, max_length<=1024"

    work = Path(args.workdir)
    work.mkdir(parents=True, exist_ok=True)
    results_path = work / "results.json"
    results = json.loads(results_path.read_text()) if results_path.exists() else {}

    store = ProxyStore(work / "m3.db")
    seed(store)
    n_train, n_held = assert_leak_free(store)
    print(f"[seed] train={n_train} held_out={n_held} leak-free OK", flush=True)

    # Prompt -> (tool, args) for the verifier; built from the pinned held-out rows, not a separate list.
    with store.connect() as con:
        rows = con.execute(
            "SELECT t.messages_json, t.response_json FROM eval_slice_items e JOIN trajectories t ON e.trajectory_id=t.id "
            "WHERE e.bucket_id=? AND t.is_held_out=1 AND t.trained_on=0", (BUCKET,)).fetchall()
    expected = {}
    for r in rows:
        call = json.loads(r["response_json"])["tool_calls"][0]["function"]
        expected[json.loads(r["messages_json"])[-1]["content"]] = (call["name"], json.loads(call["arguments"]))

    if "before" not in results:
        results["before"] = evaluate(store, BASE_GGUF, expected)
        results_path.write_text(json.dumps(results))
    print(f"[BEFORE] parity={results['before']:.4f} model={BASE_GGUF}", flush=True)

    print(f"[unload] resident={unload_all_ollama()}", flush=True)

    peft_dir = work / "peft"
    if not (peft_dir / "adapter_model.safetensors").exists():
        new_rows, _ = sample_training_batch(store, BUCKET, min_new_rows=8, limit=64)
        batch = work / "batch.jsonl"
        n = export_batch_jsonl(new_rows, batch, require_reasoning=True, tools=TOOL_SCHEMAS)
        bits, ppr = measure_dataset_bits(HF_REPO, batch, max_length=args.max_length)
        rank = estimate_min_lora_rank(bits, ppr)
        print(f"[rank] records={n} dataset_bits={bits:.0f} params_per_rank={ppr} -> lora_r={rank}", flush=True)
        run_qlora_kl_training(
            hf_repo=HF_REPO, batch_jsonl=batch, output_dir=peft_dir, kl_beta=0.05, lora_r=rank,
            lr=args.lr, epochs=args.epochs, max_length=args.max_length,
        )
        with store.connect() as con:
            con.executemany("UPDATE trajectories SET trained_on=1 WHERE id=?", [(r["id"],) for r in new_rows])
    assert_leak_free_after_training(store)

    gguf_path = work / "adapter.gguf"
    if not gguf_path.exists():
        convert_peft_to_gguf_lora(peft_dir, HF_REPO, gguf_path)
    print(f"[convert] {gguf_path} bytes={gguf_path.stat().st_size}", flush=True)

    modelfile = work / "Modelfile"
    modelfile.write_text(f"FROM {BASE_GGUF}\nADAPTER {gguf_path.resolve().as_posix()}\n", encoding="utf-8")
    created = subprocess.run(["ollama", "create", TUNED_NAME, "-f", str(modelfile)], capture_output=True, text=True, encoding="utf-8")
    if created.returncode == 0:
        results["after"] = evaluate(store, TUNED_NAME, expected)
        results["after_server"] = "ollama"
    else:
        # LABELLED FALLBACK, not a mask: Ollama 0.40.21 rejects every ADAPTER line ("LoRA adapters are
        # no longer supported", observed with two different bases). The same adapter.gguf is served by
        # llama.cpp's llama-server --lora instead, and a base-only run on that SAME server separates the
        # adapter's effect from the Ollama-vs-llama-server difference.
        print(f"[load] ollama create failed rc={created.returncode}: {(created.stderr or created.stdout).strip()[-300:]}", flush=True)
        base_path = ollama_base_gguf_path(BASE_GGUF)
        kw = dict(server_exe=args.llama_server, base_gguf=base_path, port=args.port, log_dir=work)
        results["before_llama_server"] = evaluate_on_llama_server(store, expected, lora=None, **kw)
        print(f"[BEFORE/llama-server] parity={results['before_llama_server']:.4f} (base only, same server as AFTER)", flush=True)
        results["after"] = evaluate_on_llama_server(store, expected, lora=gguf_path.resolve(), **kw)
        results["after_server"] = "llama-server"
    results_path.write_text(json.dumps(results))
    print(f"[AFTER]  parity={results['after']:.4f} server={results['after_server']}", flush=True)
    print(
        f"[RESULT] n_held_out={n_held} before(ollama base)={results['before']:.4f} "
        f"before(llama-server base)={results.get('before_llama_server', float('nan')):.4f} after={results['after']:.4f} "
        f"delta_vs_same_server={results['after'] - results.get('before_llama_server', results['before']):+.4f}"
    )


def assert_leak_free_after_training(store: ProxyStore) -> None:
    """After training, held-out rows must still be trained_on=0 (R1); training rows are trained_on=1."""
    with store.connect() as con:
        bad = con.execute("SELECT COUNT(*) FROM trajectories WHERE is_held_out=1 AND trained_on=1").fetchone()[0]
        trained = con.execute("SELECT COUNT(*) FROM trajectories WHERE is_held_out=0 AND trained_on=1").fetchone()[0]
    assert bad == 0, f"{bad} held-out rows were trained on"
    assert trained >= 8, f"only {trained} rows marked trained_on"


if __name__ == "__main__":
    main()
