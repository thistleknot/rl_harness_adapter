"""Translate Antigravity (agy) transcript.jsonl logs into opencode-schema trajectories.

Maps Antigravity tool calls (read_file, write_file, edit_file, run_command, grep, glob)
into opencode tool schemas so verified agy sessions can seed off-policy SFT or
hint-injected GRPO fallback slots.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rl_harness_proxy.store import ProxyStore
from rl_harness_proxy.trace_filter import analyze_response_trace

AGY_TO_OPENCODE_TOOL = {
    "read_file": "read",
    "write_file": "write",
    "edit_file": "edit",
    "run_command": "bash",
    "grep_search": "grep",
    "find_by_name": "glob",
}


def translate_agy_tool_call(name: str, args: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
    """Map an Antigravity tool call + arguments to an opencode tool name + arguments."""
    mapped = AGY_TO_OPENCODE_TOOL.get(name)
    if mapped is None:
        return None

    if mapped == "read":
        return "read", {"filePath": str(args.get("Path") or args.get("path") or "")}
    if mapped == "write":
        return "write", {
            "filePath": str(args.get("Path") or args.get("path") or ""),
            "content": str(args.get("Content") or args.get("content") or ""),
        }
    if mapped == "edit":
        return "edit", {
            "filePath": str(args.get("Path") or args.get("path") or ""),
            "oldString": str(args.get("Target") or ""),
            "newString": str(args.get("Replacement") or ""),
        }
    if mapped == "bash":
        return "bash", {
            "command": str(args.get("CommandLine") or args.get("command") or ""),
            "description": str(args.get("toolSummary") or "Run shell command"),
        }
    if mapped == "grep":
        return "grep", {"pattern": str(args.get("Query") or args.get("pattern") or "")}
    if mapped == "glob":
        return "glob", {"pattern": str(args.get("Pattern") or args.get("pattern") or "**/*")}
    return None


def extract_agy_trajectories(transcript_path: str | Path) -> list[dict[str, Any]]:
    """Parse an Antigravity transcript.jsonl file into opencode-compatible turn dicts."""
    path = Path(transcript_path)
    if not path.is_file():
        raise FileNotFoundError(f"Transcript not found: {path}")

    turns: list[dict[str, Any]] = []
    last_user = ""
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        msg = obj.get("message") or obj
        otype = obj.get("type")
        role = msg.get("role") or otype

        if otype == "USER_INPUT" or role == "user":
            content = obj.get("content") if otype == "USER_INPUT" else msg.get("content")
            if isinstance(content, str) and content.strip():
                last_user = content.strip()
            elif isinstance(content, list):
                texts = [c.get("text", "") for c in content if isinstance(c, dict) and c.get("type") == "text"]
                joined = "\n".join(t for t in texts if t).strip()
                if joined:
                    last_user = joined
            continue

        if otype == "PLANNER_RESPONSE":
            if not last_user:
                continue
            reasoning = str(obj.get("thinking") or "").strip()
            body = str(obj.get("content") or "").strip()
            tool_calls = []
            for idx, tc in enumerate(obj.get("tool_calls") or []):
                if not isinstance(tc, dict):
                    continue
                tr = translate_agy_tool_call(tc.get("name", ""), tc.get("args") or tc.get("arguments") or {})
                if tr is not None:
                    oc_name, oc_args = tr
                    tool_calls.append({
                        "id": tc.get("id") or f"agy_{idx}",
                        "type": "function",
                        "function": {"name": oc_name, "arguments": json.dumps(oc_args)},
                    })
            if not tool_calls and not body:
                continue
            assistant_msg: dict[str, Any] = {"role": "assistant", "content": body}
            if reasoning:
                assistant_msg["reasoning_content"] = reasoning
            if tool_calls:
                assistant_msg["tool_calls"] = tool_calls
            turns.append({"messages": [{"role": "user", "content": last_user}], "response": assistant_msg})
            continue

        if role != "assistant" or not last_user:
            continue
        content = msg.get("content")

        reasoning_parts: list[str] = []
        text_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        if isinstance(content, list):
            for idx, part in enumerate(content):
                if not isinstance(part, dict):
                    continue
                ptype = part.get("type")
                if ptype == "thinking":
                    reasoning_parts.append(part.get("thinking", ""))
                elif ptype == "text":
                    text_parts.append(part.get("text", ""))
                elif ptype == "tool_use":
                    tr = translate_agy_tool_call(part.get("name", ""), part.get("input") or {})
                    if tr is not None:
                        oc_name, oc_args = tr
                        tool_calls.append({
                            "id": part.get("id") or f"agy_{idx}",
                            "type": "function",
                            "function": {"name": oc_name, "arguments": json.dumps(oc_args)},
                        })
        elif isinstance(content, str):
            text_parts.append(content)

        if not tool_calls and not text_parts:
            continue

        assistant_msg: dict[str, Any] = {
            "role": "assistant",
            "content": "\n".join(text_parts).strip(),
        }
        if reasoning_parts:
            assistant_msg["reasoning_content"] = "\n".join(reasoning_parts).strip()
        if tool_calls:
            assistant_msg["tool_calls"] = tool_calls

        turns.append({
            "messages": [{"role": "user", "content": last_user}],
            "response": assistant_msg,
        })
    return turns


def import_agy_transcript(
    store: ProxyStore,
    transcript_path: str | Path,
    *,
    bucket_id: str = "opencode:tool_orch",
    session_id: str = "agy-import",
    mark_verified: bool = True,
) -> int:
    """Import translated Antigravity turns into ProxyStore and return count inserted."""
    turns = extract_agy_trajectories(transcript_path)
    harness = store.get_harness("opencode")
    declared = json.loads(harness["declared_tools_json"]) if harness else []
    inserted = 0
    for turn in turns:
        analysis = analyze_response_trace({}, turn["response"], harness_declared_tools=declared)
        if not analysis.tool_valid or not analysis.has_valid_reasoning:
            continue
        store.insert_trajectory(
            session_id=session_id,
            harness_id="opencode",
            bucket_id=bucket_id,
            provider="openrouter",
            model_used="agy-translated",
            messages_json=json.dumps(turn["messages"]),
            response_json=json.dumps(turn["response"]),
            reasoning_chars=analysis.reasoning_chars,
            has_valid_reasoning=analysis.has_valid_reasoning,
            tool_call_count=analysis.tool_call_count,
            tokens_in=0,
            tokens_out=0,
            cost_usd=0.0,
            is_streamed=False,
            tool_valid=analysis.tool_valid,
            terms_eligible=True,
            is_held_out=False,
            verified_win=turn["verified_win"] if "verified_win" in turn else (1 if mark_verified else None),
        )
        inserted += 1
    return inserted


def import_all_agy_transcripts(
    store: ProxyStore,
    brain_root: str | Path | None = None,
    *,
    bucket_id: str = "opencode:tool_orch",
) -> dict[str, int]:
    """Scan all Antigravity brain/*/transcript.jsonl files idempotently.

    Skips conversations already imported (tracked via session_id='agy:<conv_id>').
    Returns {'files_scanned': N, 'files_imported': M, 'turns_inserted': K}.
    """
    root = Path(brain_root) if brain_root else (Path.home() / ".gemini" / "antigravity-cli" / "brain")
    if not root.is_dir():
        return {"files_scanned": 0, "files_imported": 0, "turns_inserted": 0}

    with store.connect() as con:
        seen_sessions = {
            r[0]
            for r in con.execute(
                "SELECT DISTINCT session_id FROM trajectories WHERE session_id LIKE 'agy:%'"
            ).fetchall()
        }

    files_scanned = 0
    files_imported = 0
    turns_inserted = 0
    for transcript in sorted(root.glob("*/.system_generated/logs/transcript.jsonl")):
        files_scanned += 1
        conv_id = transcript.parents[2].name
        sess_id = f"agy:{conv_id}"
        if sess_id in seen_sessions:
            continue
        count = import_agy_transcript(store, transcript, bucket_id=bucket_id, session_id=sess_id)
        if count > 0:
            files_imported += 1
            turns_inserted += count
            seen_sessions.add(sess_id)

    return {
        "files_scanned": files_scanned,
        "files_imported": files_imported,
        "turns_inserted": turns_inserted,
    }
