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
    r"Traceback \(most recent call last\)|\bExit code [1-9]\d*\b|^ERROR\b|\bFAILED\b|\btool_use_error\b|\b[1-9]\d*\s+(?:failed|errors?)\b",
    re.MULTILINE,
)
_PASS_TEXT_RE = re.compile(
    r"\b[1-9]\d*\s+passed\b|^Ran\s+[1-9]\d*\s+tests?\s+in\s+[\d.]+s\s*\n+\s*OK\b",
    re.MULTILINE,
)
_TEST_CMD_RE = re.compile(r"\b(pytest|unittest|npm\s+test|vitest|jest|cargo\s+test|go\s+test)\b", re.IGNORECASE)


def _safe_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _is_test_tool_call(oc_name: str, oc_args: dict[str, Any]) -> bool:
    return oc_name == "bash" and bool(_TEST_CMD_RE.search(str(oc_args.get("command") or "")))


def _text_looks_like_error(text: str) -> bool:
    return bool(text and _ERROR_TEXT_RE.search(text))


def _text_looks_like_pass(text: str) -> bool:
    return bool(text and _PASS_TEXT_RE.search(text) and not _ERROR_TEXT_RE.search(text))


from rl_harness_proxy.store import ProxyStore
from rl_harness_proxy.trace_filter import analyze_response_trace

CLAUDE_TO_OPENCODE = {
    "Read": "read",
    "Write": "write",
    "Edit": "edit",
    "Bash": "bash",
    "Grep": "grep",
    "Glob": "glob",
}

CODEX_TO_OPENCODE = {
    "read_file": "read",
    "write_file": "write",
    "shell_command": "bash",
    "exec_command": "bash",
    "shell": "bash",
    "grep_files": "grep",
    "find_files": "glob",
}


def translate_claude_tool_call(name: str, inp: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
    if not isinstance(inp, dict):
        return None
    mapped = CLAUDE_TO_OPENCODE.get(name)
    if mapped is None:
        return None
    if mapped == "read":
        fp = str(inp.get("file_path") or inp.get("path") or "").strip()
        if not fp:
            return None
        out: dict[str, Any] = {"filePath": fp}
        off = _safe_int(inp.get("offset"))
        lim = _safe_int(inp.get("limit"))
        if off is not None:
            out["offset"] = off
        if lim is not None:
            out["limit"] = lim
        return "read", out
    if mapped == "write":
        fp = str(inp.get("file_path") or "").strip()
        if not fp or "content" not in inp:
            return None
        return "write", {"filePath": fp, "content": str(inp.get("content") or "")}
    if mapped == "edit":
        fp = str(inp.get("file_path") or "").strip()
        old = str(inp.get("old_string") or "")
        new = str(inp.get("new_string") or "")
        if not fp or not old:
            return None
        return "edit", {"filePath": fp, "oldString": old, "newString": new}
    if mapped == "bash":
        cmd = str(inp.get("command") or "").strip()
        if not cmd:
            return None
        return "bash", {"command": cmd, "description": str(inp.get("description") or "Run shell command")}
    if mapped == "grep":
        pat = str(inp.get("pattern") or "").strip()
        if not pat:
            return None
        out = {"pattern": pat}
        if inp.get("path"):
            out["path"] = str(inp["path"])
        return "grep", out
    if mapped == "glob":
        pat = str(inp.get("pattern") or "").strip()
        if not pat:
            return None
        out = {"pattern": pat}
        if inp.get("path"):
            out["path"] = str(inp["path"])
        return "glob", out
    return None


def translate_codex_tool_call(name: str, raw_args: str | dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
    mapped = CODEX_TO_OPENCODE.get(name)
    if mapped is None:
        return None
    if isinstance(raw_args, str):
        try:
            args = json.loads(raw_args) if raw_args.strip() else {}
        except json.JSONDecodeError:
            return None
    else:
        args = raw_args or {}
    if not isinstance(args, dict):
        return None

    if mapped == "bash":
        cmd = args.get("command") or args.get("cmd") or ""
        if isinstance(cmd, list):
            cmd = " ".join(str(x) for x in cmd)
        cmd = str(cmd).strip()
        if not cmd:
            return None
        out: dict[str, Any] = {"command": cmd, "description": "Codex shell command"}
        if args.get("workdir"):
            out["workdir"] = str(args["workdir"])
        return "bash", out
    if mapped == "read":
        fp = str(args.get("file_path") or args.get("path") or "").strip()
        return ("read", {"filePath": fp}) if fp else None
    if mapped == "write":
        fp = str(args.get("file_path") or args.get("path") or "").strip()
        if not fp or "content" not in args:
            return None
        return "write", {"filePath": fp, "content": str(args.get("content") or "")}
    if mapped == "grep":
        pat = str(args.get("pattern") or args.get("query") or "").strip()
        return ("grep", {"pattern": pat}) if pat else None
    if mapped == "glob":
        pat = str(args.get("pattern") or "").strip()
        return ("glob", {"pattern": pat}) if pat else None
    return None


def extract_claude_trajectories(jsonl_path: str | Path) -> list[dict[str, Any]]:
    """Parse a Claude Code ~/.claude/projects/*/*.jsonl file into opencode turns."""
    path = Path(jsonl_path)
    if not path.is_file():
        raise FileNotFoundError(f"Claude transcript not found: {path}")

    turns: list[dict[str, Any]] = []
    pending_by_id: dict[str, tuple[int, bool]] = {}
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
                has_tool_result = any(isinstance(c, dict) and c.get("type") == "tool_result" for c in content)
                if not has_tool_result:
                    texts = [c.get("text", "") for c in content if isinstance(c, dict) and c.get("type") == "text"]
                    joined = "\n".join(x for x in texts if x).strip()
                    if joined:
                        last_user = joined
                for part in content:
                    if not isinstance(part, dict) or part.get("type") != "tool_result":
                        continue
                    tuid = str(part.get("tool_use_id") or "")
                    if tuid not in pending_by_id:
                        continue
                    t_idx, is_test = pending_by_id[tuid]
                    res_text = part.get("content") if isinstance(part.get("content"), str) else json.dumps(part.get("content") or "")
                    if part.get("is_error") or _text_looks_like_error(res_text):
                        turns[t_idx]["verified_win"] = 0
                    elif is_test and _text_looks_like_pass(res_text) and turns[t_idx].get("verified_win") != 0:
                        turns[t_idx]["verified_win"] = 1
            continue

        if not last_user or not isinstance(content, list):
            continue
        thinking, texts, tool_calls, call_ids = [], [], [], []
        unmapped_tool = False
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
                if tr is None:
                    unmapped_tool = True
                    break
                oc_name, oc_args = tr
                cid = str(part.get("id") or f"claude_{idx}")
                call_ids.append((cid, _is_test_tool_call(oc_name, oc_args)))
                tool_calls.append({
                    "id": cid,
                    "type": "function",
                    "function": {"name": oc_name, "arguments": json.dumps(oc_args)},
                })
        if unmapped_tool or (not tool_calls and not texts):
            continue
        resp: dict[str, Any] = {"role": "assistant", "content": "\n".join(texts).strip()}
        if thinking:
            resp["reasoning_content"] = "\n".join(thinking).strip()
        if tool_calls:
            resp["tool_calls"] = tool_calls
        turns.append({"messages": [{"role": "user", "content": last_user}], "response": resp})
        for cid, is_test in call_ids:
            pending_by_id[cid] = (len(turns) - 1, is_test)
    return turns


def extract_codex_trajectories(jsonl_path: str | Path) -> list[dict[str, Any]]:
    """Parse a Codex CLI ~/.codex/sessions/**/*.jsonl file into opencode turns."""
    path = Path(jsonl_path)
    if not path.is_file():
        raise FileNotFoundError(f"Codex transcript not found: {path}")

    turns: list[dict[str, Any]] = []
    pending_by_id: dict[str, tuple[int, bool]] = {}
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
            cid = str(pl.get("call_id") or "")
            if cid not in pending_by_id:
                continue
            t_idx, is_test = pending_by_id[cid]
            out_text = str(pl.get("output") or "")
            if _text_looks_like_error(out_text):
                turns[t_idx]["verified_win"] = 0
            elif is_test and _text_looks_like_pass(out_text) and turns[t_idx].get("verified_win") != 0:
                turns[t_idx]["verified_win"] = 1
        elif ptype == "function_call" and last_user:
            tr = translate_codex_tool_call(str(pl.get("name") or ""), pl.get("arguments") or "{}")
            if tr is None:
                pending_reasoning.clear()
                continue
            oc_name, oc_args = tr
            cid = str(pl.get("call_id") or "codex_call")
            resp: dict[str, Any] = {
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": cid,
                    "type": "function",
                    "function": {"name": oc_name, "arguments": json.dumps(oc_args)},
                }],
            }
            if pending_reasoning:
                resp["reasoning_content"] = "\n".join(pending_reasoning).strip()
                pending_reasoning.clear()
            turns.append({"messages": [{"role": "user", "content": last_user}], "response": resp})
            pending_by_id[cid] = (len(turns) - 1, _is_test_tool_call(oc_name, oc_args))
    return turns


def import_translated_turns(
    store: ProxyStore,
    turns: list[dict[str, Any]],
    *,
    bucket_id: str,
    session_id: str,
    model_used: str,
    mark_verified: bool = False,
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
        extracted = extractor(jf)
        if sid in seen:
            with store.connect() as con:
                existing = con.execute(
                    "SELECT id, response_json, verified_win FROM trajectories WHERE session_id = ? ORDER BY id",
                    (sid,),
                ).fetchall()
                by_resp = {row[1]: (row[0], row[2]) for row in existing}
                for turn in extracted:
                    rj = json.dumps(turn["response"])
                    if rj in by_resp and by_resp[rj][1] is None and "verified_win" in turn:
                        con.execute("UPDATE trajectories SET verified_win = ? WHERE id = ?", (turn["verified_win"], by_resp[rj][0]))
            continue
        cnt = import_translated_turns(store, extracted, bucket_id=bucket_id, session_id=sid, model_used=model_tag)
        if cnt > 0:
            imported += 1
            turns_total += cnt
            seen.add(sid)
    return {"files_scanned": scanned, "files_imported": imported, "turns_inserted": turns_total}
