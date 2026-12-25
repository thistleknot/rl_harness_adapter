"""CLI entrypoint for rl_harness_proxy: serve, import-agy, status, and parity."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from rl_harness_proxy.agy_importer import import_agy_transcript, import_all_agy_transcripts
from rl_harness_proxy.consolidator import (
    ConsolidationConfig,
    build_kto_samples,
    sample_contrastive_batch,
    sample_training_batch,
)
from rl_harness_proxy.log_translators import import_all_sessions
from rl_harness_proxy.proxy import ProxyConfig, create_app
from rl_harness_proxy.store import ProxyStore
from rl_harness_proxy.vram_guard import acquire_vram_budget, query_gpu_vram_gb


def harvest_aha_from_store(
    store: ProxyStore,
    *,
    ledger_path: Path | None = None,
    limit: int = 500,
) -> dict[str, int]:
    """Scan unreviewed trajectories once for 'aha' spans and tag aha_reviewed=1."""
    hooks_dir = Path.home() / ".harness" / "hooks"
    if not hooks_dir.is_dir():
        return {"scanned": 0, "captured": 0}
    if str(hooks_dir) not in sys.path:
        sys.path.insert(0, str(hooks_dir))
    from aha_capture import DEFAULT_LEDGER, capture_aha_if_triggered

    target_ledger = ledger_path or DEFAULT_LEDGER
    rows = store.list_unreviewed_aha_trajectories(limit=limit)
    if not rows:
        return {"scanned": 0, "captured": 0}

    captured = 0
    reviewed_ids: list[int] = []
    for row in rows:
        reviewed_ids.append(int(row["id"]))
        try:
            msgs = json.loads(row.get("messages_json") or "[]")
        except Exception:
            continue
        if not isinstance(msgs, list):
            continue
        for msg in msgs:
            if not isinstance(msg, dict) or msg.get("role") != "user":
                continue
            content = msg.get("content")
            if isinstance(content, list):
                text = " ".join(
                    str(part.get("text") or "")
                    for part in content
                    if isinstance(part, dict) and part.get("type") == "text"
                )
            else:
                text = str(content or "")
            if text and capture_aha_if_triggered(
                text,
                cwd=f"{row['harness_id']}:{row['session_id']}#traj={row['id']}",
                ledger_path=target_ledger,
                source=f"rollout:{row['harness_id']}",
            ):
                captured += 1
    store.mark_aha_reviewed(reviewed_ids)
    return {"scanned": len(reviewed_ids), "captured": captured}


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
    p_serve.add_argument("--force-local", action="store_true",
                         help="Route all requests to --local-url regardless of bucket status")

    p_agy = sub.add_parser("import-agy", help="Import Antigravity transcript.jsonl into SQLite")
    p_agy.add_argument("transcript", type=Path, help="Path to transcript.jsonl")
    p_agy.add_argument("--bucket", default="opencode:tool_orch")
    p_agy.add_argument("--session-id", default="agy-import")

    sub.add_parser("status", help="Show bucket statuses, trajectory counts, and GPU VRAM")

    p_sweep = sub.add_parser("agy-sweep", help="Sift agy logs and consolidate while bucket < parity and VRAM is idle")
    p_sweep.add_argument("--bucket", default="opencode:tool_orch")
    p_sweep.add_argument("--min-new-rows", type=int, default=32)
    p_sweep.add_argument("--vram-target-gb", type=float, default=6.0)
    p_sweep.add_argument("--vram-ceiling-gb", type=float, default=14.0)
    p_sweep.add_argument("--backend", choices=["hf", "unsloth_gguf"], default="hf")
    p_sweep.add_argument("--dry-run", action="store_true", help="Import logs and check readiness without training")

    p_task = sub.add_parser("install-task", help="Register Windows Task Scheduler job for agy-sweep")
    p_task.add_argument("--task-name", default="RLHarnessProxy_AgyConsolidate")
    p_task.add_argument("--interval-minutes", type=int, default=15)
    p_task.add_argument("--bucket", default="opencode:tool_orch")

    p_logs = sub.add_parser("import-logs", help="Import Claude Code, Codex CLI, Antigravity, or all session logs")
    p_logs.add_argument("source", choices=["claude", "codex", "agy", "all"])
    p_logs.add_argument("--bucket", default="opencode:tool_orch")

    p_svc = sub.add_parser("install-service", help="Register ONLOGON Windows Task Scheduler job for rl-proxy serve")
    p_svc.add_argument("--task-name", default="RLHarnessProxy_Serve")
    p_svc.add_argument("--port", type=int, default=4010)

    p_nav = sub.add_parser("nav-rsi", help="Inspect or run NavRSI multi-objective harness frontier search")
    p_nav.add_argument("--bucket", default="opencode:qwen4_research")
    p_nav.add_argument("--rounds", type=int, default=2)
    p_nav.add_argument("--slots", type=int, default=2)
    p_nav.add_argument("--variants", type=int, default=2)
    p_nav.add_argument("--pilot-size", type=int, default=8)
    p_nav.add_argument("--dry-run", action="store_true", help="Report current 4D objective vector from store without running search")

    p_spec = sub.add_parser("specialize", help="Run Model Specializer EDA, group-disjoint split, and strategy selection")
    p_spec.add_argument("--data", required=True, help="Input JSONL dataset path (must include group_id)")
    p_spec.add_argument("--eval-fraction", type=float, default=0.25)
    p_spec.add_argument("--prefer-prompt-only", action="store_true")
    p_spec.add_argument("--no-gpu", action="store_true")

    p_aha = sub.add_parser("aha-harvest", help="Scan unreviewed rollouts once for 'aha' prompt spans and tag aha_reviewed=1")
    p_aha.add_argument("--limit", type=int, default=500)
    p_aha.add_argument("--ledger", default=str(Path.home() / ".harness" / "aha_prompts.md"))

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
            force_local=args.force_local,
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

    if args.cmd == "agy-sweep":
        route = store.get_bucket_route(args.bucket)
        if route is not None and route.status == "active":
            print(json.dumps({"status": "at_parity", "bucket": args.bucket}))
            return 0
        stats = {
            "agy": import_all_agy_transcripts(store, bucket_id=args.bucket),
            "claude": import_all_sessions(store, "claude", bucket_id=args.bucket),
            "codex": import_all_sessions(store, "codex", bucket_id=args.bucket),
        }
        stats["aha_harvest"] = harvest_aha_from_store(store)
        new_rows, replay_rows = sample_training_batch(
            store, args.bucket, min_new_rows=args.min_new_rows
        )
        _, neg_rows = sample_contrastive_batch(store, args.bucket, min_new_rows=1)
        if not new_rows:
            print(json.dumps({"status": "waiting_for_data", **stats, "min_new_rows": args.min_new_rows}))
            return 0
        try:
            snap = acquire_vram_budget(
                target_gb=args.vram_target_gb,
                hard_ceiling_gb=args.vram_ceiling_gb,
                max_attempts=1,
                apply_torch_cap=False,
            )
        except RuntimeError as exc:
            print(json.dumps({"status": "vram_busy", "error": str(exc), **stats}))
            return 0
        if args.dry_run:
            from rl_harness_proxy.trainer import extract_organic_dpo_pairs
            dpo_pairs = extract_organic_dpo_pairs(store, args.bucket)
            print(json.dumps({
                "status": "ready_to_train",
                "new_rows": len(new_rows),
                "replay_rows": len(replay_rows),
                "negative_rows": len(neg_rows),
                "organic_dpo_pairs": len(dpo_pairs),
                "vram_free_gb": None if snap is None else round(snap.free_gb, 2),
                **stats,
            }))
            return 0
        # Live consolidation runs Contrastive/GRPO (or Unsloth GGUF) when invoked without --dry-run
        cfg = ConsolidationConfig(min_new_rows=args.min_new_rows)
        harness_id = args.bucket.split(":")[0]
        harness = store.get_harness(harness_id)
        declared = json.loads(harness["declared_tools_json"]) if harness else []
        tools = [
            {"type": "function", "function": {"name": t, "parameters": {"type": "object", "properties": {}}}}
            for t in declared
        ] or None
        samples = build_kto_samples(new_rows + replay_rows, neg_rows, tools=tools)
        if args.backend == "unsloth_gguf":
            from rl_harness_proxy.trainer import run_unsloth_gguf_training

            pos_samples = [s for s in samples if s.get("is_desirable", True)]
            if not pos_samples:
                print(json.dumps({"status": "waiting_for_positives", **stats}))
                return 0
            out_dir = cfg.adapter_root / args.bucket.replace(":", "_") / "agy_unsloth_latest"
            run_unsloth_gguf_training(
                model_name=route.hf_repo if route else "Jackrong/Qwopus3.5-4B-v3-MTP",
                samples=pos_samples,
                output_dir=out_dir,
                vram_target_gb=args.vram_target_gb,
                vram_ceiling_gb=args.vram_ceiling_gb,
            )
            with store.connect() as con:
                con.executemany("UPDATE trajectories SET trained_on=1 WHERE id=?", [(r["id"],) for r in new_rows])
            print(json.dumps({"status": "trained_unsloth_gguf", "output_dir": str(out_dir), "records": len(pos_samples), **stats}))
            return 0

        from rl_harness_proxy.trainer import run_contrastive_training
        out_dir = cfg.adapter_root / args.bucket.replace(":", "_") / "agy_kto_latest"
        run_contrastive_training(
            hf_repo=route.hf_repo if route else "Jackrong/Qwopus3.5-4B-v3-MTP",
            samples=samples,
            output_dir=out_dir,
            mode="kto",
            vram_target_gb=args.vram_target_gb,
            vram_ceiling_gb=args.vram_ceiling_gb,
        )
        consumed_ids = [(r["id"],) for r in (new_rows + neg_rows)]
        with store.connect() as con:
            con.executemany("UPDATE trajectories SET trained_on=1 WHERE id=?", consumed_ids)
        print(json.dumps({"status": "trained_kto", "output_dir": str(out_dir), "records": len(samples), **stats}))
        return 0

    if args.cmd == "aha-harvest":
        res = harvest_aha_from_store(store, ledger_path=Path(args.ledger), limit=args.limit)
        print(json.dumps(res, indent=2))
        return 0

    if args.cmd == "install-task":
        workdir = Path(__file__).resolve().parents[1]
        db_abs = Path(args.db).resolve()
        tr_cmd = f'"{sys.executable}" -m rl_harness_proxy.cli --db "{db_abs}" agy-sweep --bucket {args.bucket}'
        cmd = [
            "schtasks", "/Create", "/F",
            "/TN", args.task_name,
            "/SC", "MINUTE", "/MO", str(args.interval_minutes),
            "/TR", tr_cmd,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            print(proc.stderr or proc.stdout, file=sys.stderr)
            return proc.returncode
        print(json.dumps({"installed": args.task_name, "interval_minutes": args.interval_minutes, "workdir": str(workdir), "command": tr_cmd}))
        return 0

    if args.cmd == "import-logs":
        if args.source == "all":
            res = {
                "agy": import_all_agy_transcripts(store, bucket_id=args.bucket),
                "claude": import_all_sessions(store, "claude", bucket_id=args.bucket),
                "codex": import_all_sessions(store, "codex", bucket_id=args.bucket),
            }
        elif args.source == "agy":
            res = import_all_agy_transcripts(store, bucket_id=args.bucket)
        else:
            res = import_all_sessions(store, args.source, bucket_id=args.bucket)
        print(json.dumps({"source": args.source, **res}))
        return 0

    if args.cmd == "install-service":
        db_abs = Path(args.db).resolve()
        tr_cmd = f'"{sys.executable}" -m rl_harness_proxy.cli --db "{db_abs}" serve --port {args.port}'
        cmd = ["schtasks", "/Create", "/F", "/TN", args.task_name, "/SC", "ONLOGON", "/TR", tr_cmd]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            print(proc.stderr or proc.stdout, file=sys.stderr)
            return proc.returncode
        print(json.dumps({"installed_service": args.task_name, "trigger": "ONLOGON", "command": tr_cmd}))
        return 0

    if args.cmd == "nav-rsi":
        from rl_harness_proxy.harness_search import objectives_from_store
        obj = objectives_from_store(store, args.bucket)
        print(json.dumps({
            "bucket": args.bucket,
            "objectives": obj,
            "rounds": args.rounds,
            "slots": args.slots,
            "variants": args.variants,
            "pilot_size": args.pilot_size,
            "dry_run": bool(args.dry_run),
        }, indent=2))
        return 0

    if args.cmd == "specialize":
        from rl_harness_proxy.specializer import audit_dataset_eda, load_jsonl_rows, select_strategy, split_by_group
        rows = load_jsonl_rows(Path(args.data))
        eda = audit_dataset_eda(rows)
        if not eda.passed:
            print(json.dumps({"eda_passed": False, "reasons": eda.reasons}, indent=2))
            return 2
        split = split_by_group(rows, eval_fraction=args.eval_fraction)
        dec = select_strategy(
            eda,
            train_rows=len(split.train_rows),
            has_gpu_budget=not args.no_gpu,
            prefer_prompt_only=bool(args.prefer_prompt_only),
        )
        print(json.dumps({
            "eda_passed": True,
            "train_rows": len(split.train_rows),
            "eval_rows": len(split.eval_rows),
            "strategy": dec.strategy,
            "reason": dec.reason,
        }, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
