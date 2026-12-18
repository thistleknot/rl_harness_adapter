"""Export rl_harness_proxy trajectories from SQLite to JSONL + AutoFA YAML config."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl_harness_proxy.store import ProxyStore


def export_autofa_traces(
    db_path: str | Path,
    out_dir: str | Path,
    *,
    bucket_id: str | None = None,
    failures_only: bool = True,
    limit: int = 200,
) -> Path:
    """Write trajectories as JSONL rollouts and emit a matching AutoFA config."""
    out = Path(out_dir)
    traces_dir = out / "traces"
    traces_dir.mkdir(parents=True, exist_ok=True)

    clauses = ["1=1"]
    params: list[object] = []
    if bucket_id:
        clauses.append("bucket_id = ?")
        params.append(bucket_id)
    if failures_only:
        clauses.append("(verified_win = 0 OR tool_valid = 0)")
    where = " AND ".join(clauses)

    store = ProxyStore(db_path)
    with store.connect() as con:
        rows = con.execute(
            f"""SELECT id, session_id, harness_id, bucket_id, model_used,
                       messages_json, response_json, tool_valid, verified_win, created_at
                FROM trajectories
                WHERE {where}
                ORDER BY id DESC LIMIT ?""",
            (*params, limit),
        ).fetchall()

    jsonl_path = traces_dir / "rl_proxy_rollouts.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for r in rows:
            record = {
                "id": f"traj_{r['id']}",
                "session_id": r["session_id"],
                "harness_id": r["harness_id"],
                "bucket_id": r["bucket_id"],
                "model": r["model_used"],
                "tool_valid": bool(r["tool_valid"]),
                "reward": 1.0 if r["verified_win"] == 1 else 0.0,
                "verified_win": r["verified_win"],
                "messages": json.loads(r["messages_json"]),
                "response": json.loads(r["response_json"]),
                "created_at": r["created_at"],
            }
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    cfg_path = out / "autofa_rl_proxy.yaml"
    cfg_path.write_text(
        "\n".join([
            "version: 2",
            "workflow: classification",
            "",
            "source:",
            f"  local_folder: {traces_dir.as_posix()}",
            "",
            "selection:",
            f"  per_run: {max(len(rows), 1)}",
            "  sample: first",
            "  seed: 0",
            f"  cache: {(out / 'evidence').as_posix()}",
            "",
            "taxonomy:",
            "  runs:",
            "    - first_pass: agentic",
            "      second_pass: agentic",
            "      judges:",
            "        - name: gpt-6.1-sol-agentic-updated",
            "          harness: codex",
            "          workers: 2",
            f"          output: {(out / 'classifications.jsonl').as_posix()}",
            "      report:",
            f"        output: {(out / 'report.html').as_posix()}",
            "",
        ]),
        encoding="utf-8",
    )
    return cfg_path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Export rl_harness_proxy traces for NVIDIA/AutoFA.")
    ap.add_argument("--db", default=str(REPO_ROOT / "harness_router.db"))
    ap.add_argument("--out-dir", default=str(REPO_ROOT / ".tmp" / "autofa_export"))
    ap.add_argument("--bucket", default="opencode:qwen4_research")
    ap.add_argument("--all", action="store_true", help="Include passing/valid turns too.")
    ap.add_argument("--limit", type=int, default=200)
    args = ap.parse_args(argv)

    cfg = export_autofa_traces(
        args.db,
        args.out_dir,
        bucket_id=args.bucket or None,
        failures_only=not args.all,
        limit=args.limit,
    )
    print(json.dumps({"exported_config": str(cfg), "traces_jsonl": str(Path(args.out_dir) / "traces" / "rl_proxy_rollouts.jsonl")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
