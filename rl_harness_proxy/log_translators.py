"""Translators for Claude Code (~/.claude/projects) and Codex CLI (~/.codex/sessions) logs.

Normalizes Claude Code and Codex CLI tool-call schemas into opencode tool calls
so verified off-policy trajectories from either harness feed ProxyStore.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

_ERROR_TEXT_RE = re.compile(
    r"Traceback \(most recent call last\)|\bExit code [1-9]\d*\b|^ERROR\b|\bFAILED\b|\btool_use_error\b",
    re.MULTILINE,
)


def _text_looks_like_error(text: str) -> bool:
    return bool(text and _ERROR_TEXT_RE.search(text))

from rl_harness_proxy.store import ProxyStore
from rl_harness_proxy.trace_filter import analyze_response_trace

CLAUDE_TO_OPENCODE = {
    "Read": "read",
    "Write": "write",
    "Edit": "edit",
    "MultiEdit": "edit",
    "Bash": "bash",
    "Grep": "grep",
    "Glob": "glob",
}

CODEX_TO_OPENCODE = {
    "read_file": "read",
    "write_file": "write",
    "apply_patch": "edit",
    "shell_command": "bash",
    "exec_command": "bash",
    "shell": "bash",
    "grep_files": "grep",
    "find_files": "glob",
}


def translate_claude_tool_call(name: str, inp: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
    mapped = CLAUDE_TO_OPENCODE.get(name)
    if mapped is None:
        return None
    if mapped == "read":
        return "read", {"filePath": str(inp.get("file_path") or inp.get("path") or "")}
    if mapped == "write":
        return "write", {"filePath": str(inp.get("file_path") or ""), "content": str(inp.get("content") or "")}
    if mapped == "edit":
        return "edit", {
            "filePath": str(inp.get("file_path") or ""),
            "oldString": str(inp.get("old_string") or ""),
            "newString": str(inp.get("new_string") or ""),
        }
    if mapped == "bash":
        return "bash", {"command": str(inp.get("command") or ""), "description": str(inp.get("description") or "Run shell command")}
    if mapped == "grep":
        return "grep", {"pattern": str(inp.get("pattern") or "")}
    if mapped == "glob":
        return "glob", {"pattern": str(inp.get("pattern") or "**/*")}
    return None


def translate_codex_tool_call(name: str, raw_args: str | dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
    mapped = CODEX_TO_OPENCODE.get(name)
    if mapped is None:
        return None
    if isinstance(raw_args, str):
        try:
            args = json.loads(raw_args) if raw_args.strip() else {}
        except json.JSONDecodeError:
            args = {"raw": raw_args}
    else:
        args = raw_args or {}

    if mapped == "bash":
        cmd = args.get("command") or args.get("cmd") or args.get("raw") or ""
        if isinstance(cmd, list):
            cmd = " ".join(str(x) for x in cmd)
        return "bash", {"command": str(cmd), "description": "Codex shell command"}
    if mapped == "read":
        return "read", {"filePath": str(args.get("file_path") or args.get("path") or "")}
    if mapped == "write":
        return "write", {"filePath": str(args.get("file_path") or args.get("path") or ""), "content": str(args.get("content") or "")}
    if mapped == "edit":
        return "edit", {"filePath": str(args.get("file_path") or "patch"), "oldString": "", "newString": str(args.get("patch") or args.get("raw") or "")}
    if mapped == "grep":
        return "grep", {"pattern": str(args.get("pattern") or args.get("query") or "")}
    if mapped == "glob":
        return "glob", {"pattern": str(args.get("pattern") or "**/*")}
    return None


def extract_claude_trajectories(jsonl_path: str | Path) -> list[dict[str, Any]]:
    """Parse a Claude Code ~/.claude/projects/*/*.jsonl file into opencode turns."""
    path = Path(jsonl_path)
    if not path.is_file():
        raise FileNotFoundError(f"Claude transcript not found: {path}")

    turns: list[dict[str, Any]] = []
    last_user = ""
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        t = obj.get("type")
        if t not in ("user", "assistant"):
            continue
        content = (obj.get("message") or {}).get("content")
        if t == "user":
            if isinstance(content, str) and content.strip():
                last_user = content.strip()
            elif isinstance(content, list):
                texts = [c.get("text", "") for c in content if isinstance(c, dict) and c.get("type") == "text"]
                joined = "\n".join(x for x in texts if x).strip()
                if joined:
                    last_user = joined
                if turns:
                    for part in content:
                        if isinstance(part, dict) and part.get("type") == "tool_result":
                            res_text = part.get("content") if isinstance(part.get("content"), str) else json.dumps(part.get("content") or "")
                            if part.get("is_error") or _text_looks_like_error(res_text):
                                turns[-1]["verified_win"] = 0
                                break
            continue

        if not last_user or not isinstance(content, list):
            continue
        thinking, texts, tool_calls = [], [], []
        for idx, part in enumerate(content):
            if not isinstance(part, dict):
                continue
            pt = part.get("type")
            if pt == "thinking":
                thinking.append(str(part.get("thinking") or ""))
            elif pt == "text":
                texts.append(str(part.get("text") or ""))
            elif pt == "tool_use":
                tr = translate_claude_tool_call(str(part.get("name") or ""), part.get("input") or {})
                if tr is not None:
                    oc_name, oc_args = tr
                    tool_calls.append({
                        "id": part.get("id") or f"claude_{idx}",
                        "type": "function",
                        "function": {"name": oc_name, "arguments": json.dumps(oc_args)},
                    })
        if not tool_calls and not texts:
            continue
        resp: dict[str, Any] = {"role": "assistant", "content": "\n".join(texts).strip()}
        if thinking:
            resp["reasoning_content"] = "\n".join(thinking).strip()
        if tool_calls:
            resp["tool_calls"] = tool_calls
        turns.append({"messages": [{"role": "user", "content": last_user}], "response": resp})
    return turns


def extract_codex_trajectories(jsonl_path: str | Path) -> list[dict[str, Any]]:
    """Parse a Codex CLI ~/.codex/sessions/**/*.jsonl file into opencode turns."""
    path = Path(jsonl_path)
    if not path.is_file():
        raise FileNotFoundError(f"Codex transcript not found: {path}")

    turns: list[dict[str, Any]] = []
    last_user = ""
    pending_reasoning: list[str] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if obj.get("type") != "response_item":
            continue
        pl = obj.get("payload") or {}
        ptype = pl.get("type")
        if ptype == "message" and pl.get("role") == "user":
            parts = [c.get("text", "") for c in (pl.get("content") or []) if isinstance(c, dict)]
            joined = "\n".join(x for x in parts if x).strip()
            if joined:
                last_user = joined
                pending_reasoning.clear()
        elif ptype == "reasoning":
            for s in pl.get("summary") or []:
                if isinstance(s, dict) and s.get("text"):
                    pending_reasoning.append(str(s["text"]))
        elif ptype == "function_call_output" and turns:
            out_text = str(pl.get("output") or "")
            if _text_looks_like_error(out_text):
                turns[-1]["verified_win"] = 0
        elif ptype == "function_call" and last_user:
            tr = translate_codex_tool_call(str(pl.get("name") or ""), pl.get("arguments") or "{}")
            if tr is None:
                continue
            oc_name, oc_args = tr
            resp: dict[str, Any] = {
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": pl.get("call_id") or "codex_call",
                    "type": "function",
                    "function": {"name": oc_name, "arguments": json.dumps(oc_args)},
                }],
            }
            if pending_reasoning:
                resp["reasoning_content"] = "\n".join(pending_reasoning).strip()
                pending_reasoning.clear()
            turns.append({"messages": [{"role": "user", "content": last_user}], "response": resp})
    return turns


def import_translated_turns(
    store: ProxyStore,
    turns: list[dict[str, Any]],
    *,
    bucket_id: str,
    session_id: str,
    model_used: str,
    mark_verified: bool = True,
) -> int:
    """Validate and insert translated turns into ProxyStore."""
    harness = store.get_harness("opencode")
    declared = json.loads(harness["declared_tools_json"]) if harness else []
    inserted = 0
    for turn in turns:
        analysis = analyze_response_trace({}, turn["response"], harness_declared_tools=declared)
        if not analysis.tool_valid or not analysis.has_valid_reasoning:
            continue
        verified_win = turn["verified_win"] if "verified_win" in turn else (1 if mark_verified else None)
        store.insert_trajectory(
            session_id=session_id,
            harness_id="opencode",
            bucket_id=bucket_id,
            provider="openrouter",
            model_used=model_used,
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
            verified_win=verified_win,
        )
        inserted += 1
    return inserted


def import_all_sessions(
    store: ProxyStore,
    source: str,
    root_dir: str | Path | None = None,
    *,
    bucket_id: str = "opencode:tool_orch",
) -> dict[str, int]:
    """Idempotently scan all Claude Code or Codex CLI session logs."""
    if source == "claude":
        root = Path(root_dir) if root_dir else (Path.home() / ".claude" / "projects")
        pattern, prefix, extractor, model_tag = "*/*.jsonl", "claude:", extract_claude_trajectories, "claude-translated"
    elif source == "codex":
        root = Path(root_dir) if root_dir else (Path.home() / ".codex" / "sessions")
        pattern, prefix, extractor, model_tag = "**/*.jsonl", "codex:", extract_codex_trajectories, "codex-translated"
    else:
        raise ValueError(f"Unsupported source: {source}")

    if not root.is_dir():
        return {"files_scanned": 0, "files_imported": 0, "turns_inserted": 0}

    with store.connect() as con:
        seen = {r[0] for r in con.execute("SELECT DISTINCT session_id FROM trajectories WHERE session_id LIKE ?", (f"{prefix}%",)).fetchall()}

    scanned = imported = turns_total = 0
    for jf in sorted(root.glob(pattern)):
        scanned += 1
        sid = f"{prefix}{jf.stem}"
        if sid in seen:
            continue
        cnt = import_translated_turns(store, extractor(jf), bucket_id=bucket_id, session_id=sid, model_used=model_tag)
        if cnt > 0:
            imported += 1
            turns_total += cnt
            seen.add(sid)
    return {"files_scanned": scanned, "files_imported": imported, "turns_inserted": turns_total}
