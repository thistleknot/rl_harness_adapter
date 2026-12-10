"""CLI entrypoint for rl_harness_proxy: serve, import-agy, status, and parity."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from rl_harness_proxy.agy_importer import import_agy_transcript
from rl_harness_proxy.proxy import ProxyConfig, create_app
from rl_harness_proxy.store import ProxyStore
from rl_harness_proxy.vram_guard import query_gpu_vram_gb


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rl-proxy", description="RL Harness Proxy CLI")
    parser.add_argument("--db", default="harness_router.db", help="Path to SQLite DB")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_serve = sub.add_parser("serve", help="Start the OpenAI-compatible proxy server")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=4010)
    p_serve.add_argument("--local-url", default="http://127.0.0.1:11434/v1/chat/completions",
                         help="Local inference endpoint (llama-server for LoRA, or Ollama for base GGUF)")
    p_serve.add_argument("--local-model", default="", help="Override local model ID")
    p_serve.add_argument("--oracle-url", default="https://openrouter.ai/api/v1/chat/completions",
                         help="OpenAI-compatible oracle endpoint (OpenRouter, LiteLLM, etc.)")
    p_serve.add_argument("--oracle-model", default="", help="Override oracle model ID (e.g. party-oracle)")
    p_serve.add_argument("--oracle-api-key-env", default="OPENROUTER_API_KEY",
                         help="Env var holding the oracle Bearer token")

    p_agy = sub.add_parser("import-agy", help="Import Antigravity transcript.jsonl into SQLite")
    p_agy.add_argument("transcript", type=Path, help="Path to transcript.jsonl")
    p_agy.add_argument("--bucket", default="opencode:tool_orch")
    p_agy.add_argument("--session-id", default="agy-import")

    sub.add_parser("status", help="Show bucket statuses, trajectory counts, and GPU VRAM")

    args = parser.parse_args(argv)
    if args.cmd == "serve":
        import uvicorn

        cfg = ProxyConfig(
            db_path=args.db,
            local_url=args.local_url,
            local_model_override=args.local_model,
            openrouter_url=args.oracle_url,
            openrouter_api_key=os.environ.get(args.oracle_api_key_env, ""),
            oracle_model_override=args.oracle_model,
        )
        uvicorn.run(create_app(cfg), host=args.host, port=args.port)
        return 0

    store = ProxyStore(args.db)
    if args.cmd == "import-agy":
        count = import_agy_transcript(
            store, args.transcript, bucket_id=args.bucket, session_id=args.session_id
        )
        print(json.dumps({"imported": count, "bucket": args.bucket}))
        return 0

    if args.cmd == "status":
        with store.connect() as con:
            buckets = [dict(r) for r in con.execute("SELECT bucket_id, base_model_id, status, parity_score FROM adapter_buckets").fetchall()]
            traj_count = con.execute("SELECT COUNT(*) FROM trajectories").fetchone()[0]
            win_count = con.execute("SELECT COUNT(*) FROM trajectories WHERE verified_win = 1").fetchone()[0]
        snap = query_gpu_vram_gb()
        print(json.dumps({
            "trajectories": traj_count,
            "verified_wins": win_count,
            "buckets": buckets,
            "gpu_vram_gb": None if snap is None else {"used": round(snap.used_gb, 2), "free": round(snap.free_gb, 2), "total": round(snap.total_gb, 2)},
        }, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
