"""Reasoning trace extraction, tool-schema validation, and training-sample formatting.

Implements the solid-reasoning-trace contract:
- Preserves reasoning_content / <think>...</think> blocks alongside tool_calls.
- Rejects unclosed <think> blocks, degenerate repetition, and runaway reasoning bloat.
- Validates tool_calls against request tools and HarnessConfig declared_tools_json (REQ-7, REQ-19).
- Normalizes verified turns into assistant-only-masked training examples.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from rl_harness_proxy.safeagents import inspect_tool_calls

THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)


@dataclass(frozen=True)
class TraceAnalysis:
    """Inspection result for a single assistant response."""
    reasoning_text: str
    reasoning_chars: int
    has_valid_reasoning: bool
    tool_call_count: int
    tool_valid: bool
    rejection_reason: str | None = None


def extract_reasoning_and_body(message: dict[str, Any]) -> tuple[str, str, bool]:
    """Extract (reasoning_text, clean_content, has_unclosed_think) from an assistant message."""
    content = message.get("content") or ""
    if not isinstance(content, str):
        content = json.dumps(content, ensure_ascii=False)

    reasoning = (
        message.get("reasoning_content")
        or message.get("reasoning")
        or ""
    )
    if not isinstance(reasoning, str):
        reasoning = str(reasoning)

    has_open = "<think>" in content
    has_close = "</think>" in content
    if has_open and not has_close:
        return reasoning.strip(), content, True

    matches = THINK_RE.findall(content)
    if matches:
        inline_reasoning = "\n".join(m.strip() for m in matches if m.strip())
        if not reasoning:
            reasoning = inline_reasoning
        content = THINK_RE.sub("", content).strip()

    return reasoning.strip(), content, False


def has_degenerate_repetition(text: str, min_repeats: int = 6) -> bool:
    """Detect looping lines in reasoning or output."""
    if not text:
        return False
    lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) >= 20]
    if len(lines) < min_repeats:
        return False
    counts: dict[str, int] = {}
    for ln in lines:
        counts[ln] = counts.get(ln, 0) + 1
        if counts[ln] >= min_repeats:
            return True
    return False


def validate_tool_calls(
    request_tools: list[dict[str, Any]] | None,
    response_message: dict[str, Any],
    harness_declared_tools: list[str] | None = None,
) -> tuple[bool, int, str | None]:
    """Validate request tools against harness config and response tool_calls against request tools.

    Returns (tool_valid, tool_call_count, reason).
    """
    req_tool_names: set[str] = set()
    for t in request_tools or []:
        fn = t.get("function") if isinstance(t, dict) else None
        if isinstance(fn, dict) and isinstance(fn.get("name"), str):
            req_tool_names.add(fn["name"])

    allowed: set[str] | None = set(harness_declared_tools) if harness_declared_tools is not None else None
    if allowed is not None:
        undeclared = req_tool_names - allowed
        if undeclared:
            return False, len(response_message.get("tool_calls") or []), f"undeclared_request_tools:{sorted(undeclared)}"

    tool_calls = response_message.get("tool_calls")
    if not tool_calls:
        return True, 0, None
    if not isinstance(tool_calls, list):
        return False, 0, "tool_calls_not_list"

    for tc in tool_calls:
        if not isinstance(tc, dict):
            return False, len(tool_calls), "tool_call_not_dict"
        fn = tc.get("function")
        if not isinstance(fn, dict):
            return False, len(tool_calls), "missing_function_obj"
        name = fn.get("name")
        if not isinstance(name, str) or not name:
            return False, len(tool_calls), "missing_tool_name"
        if req_tool_names and name not in req_tool_names:
            return False, len(tool_calls), f"unknown_tool:{name}"
        if allowed is not None and name not in allowed:
            return False, len(tool_calls), f"undeclared_response_tool:{name}"
        raw_args = fn.get("arguments", "{}")
        if isinstance(raw_args, str):
            try:
                parsed = json.loads(raw_args) if raw_args.strip() else {}
            except json.JSONDecodeError:
                return False, len(tool_calls), f"invalid_json_args:{name}"
            if not isinstance(parsed, dict):
                return False, len(tool_calls), f"args_not_object:{name}"
        elif isinstance(raw_args, dict):
            parsed = raw_args
        else:
            return False, len(tool_calls), f"args_invalid_type:{name}"

        req_groups = {
            "read": (("filePath", "path", "file_path"),),
            "write": (("filePath", "path", "file_path"), ("content",)),
            "edit": (("filePath", "path", "file_path"), ("oldString", "old_string")),
            "bash": (("command",),),
            "shell": (("command",),),
            "grep": (("pattern",),),
            "glob": (("pattern",),),
        }.get(name, ())
        for aliases in req_groups:
            primary = aliases[0]
            present = [k for k in aliases if k in parsed and parsed[k] is not None]
            if not present:
                return False, len(tool_calls), f"missing_required_arg:{name}.{primary}"
            val = parsed[present[0]]
            if primary == "content":
                if not isinstance(val, str):
                    return False, len(tool_calls), f"invalid_required_arg:{name}.{primary}"
            elif primary == "oldString":
                if not isinstance(val, str) or len(val) == 0:
                    return False, len(tool_calls), f"empty_required_arg:{name}.{primary}"
            elif not isinstance(val, str) or not val.strip():
                return False, len(tool_calls), f"empty_required_arg:{name}.{primary}"

    return True, len(tool_calls), None


def analyze_response_trace(
    request_payload: dict[str, Any],
    response_message: dict[str, Any],
    harness_declared_tools: list[str] | None = None,
    max_reasoning_chars: int = 24000,
) -> TraceAnalysis:
    """Analyze reasoning quality and tool-call validity for a completed turn."""
    reasoning, _, unclosed = extract_reasoning_and_body(response_message)
    tool_valid, tool_count, tool_err = validate_tool_calls(
        request_payload.get("tools"),
        response_message,
        harness_declared_tools=harness_declared_tools,
    )
    safe = inspect_tool_calls(response_message)
    if safe.blocked:
        tool_valid = False
        tool_err = f"safeagents:{','.join(safe.flags)}"

    if unclosed:
        return TraceAnalysis(
            reasoning_text=reasoning,
            reasoning_chars=len(reasoning),
            has_valid_reasoning=False,
            tool_call_count=tool_count,
            tool_valid=tool_valid,
            rejection_reason="unclosed_think_tag",
        )
    if len(reasoning) > max_reasoning_chars:
        return TraceAnalysis(
            reasoning_text=reasoning,
            reasoning_chars=len(reasoning),
            has_valid_reasoning=False,
            tool_call_count=tool_count,
            tool_valid=tool_valid,
            rejection_reason="reasoning_exceeds_budget",
        )
    if has_degenerate_repetition(reasoning):
        return TraceAnalysis(
            reasoning_text=reasoning,
            reasoning_chars=len(reasoning),
            has_valid_reasoning=False,
            tool_call_count=tool_count,
            tool_valid=tool_valid,
            rejection_reason="degenerate_reasoning_loop",
        )

    # A trace is reasoning-valid if it either has non-empty clean reasoning
    # OR is a direct non-reasoning turn without broken tags/loops.
    return TraceAnalysis(
        reasoning_text=reasoning,
        reasoning_chars=len(reasoning),
        has_valid_reasoning=True,
        tool_call_count=tool_count,
        tool_valid=tool_valid,
        rejection_reason=tool_err,
    )


def extract_text_from_content(content: Any) -> str:
    """Extract only text parts from string or OpenAI multimodal content arrays (skipping base64 image_url blobs)."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                itype = item.get("type")
                if itype == "text" and isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif itype in ("image_url", "image"):
                    parts.append("[image]")
        return "\n".join(parts)
    return json.dumps(content, ensure_ascii=False)


def has_image_parts(messages: list[dict[str, Any]]) -> bool:
    """Return True if any message contains an image_url or image content part."""
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and item.get("type") in ("image_url", "image"):
                    return True
    return False


def normalize_messages_for_text_training(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert multimodal list content into chat-template-safe strings with [image] markers."""
    out: list[dict[str, Any]] = []
    for msg in messages:
        copy = dict(msg)
        if isinstance(copy.get("content"), list):
            copy["content"] = extract_text_from_content(copy["content"])
        out.append(copy)
    return out


def format_training_messages(
    messages_json: str,
    response_json: str,
    require_reasoning: bool = False,
) -> list[dict[str, Any]] | None:
    """Build normalized chat messages preserving <think>...</think> in the final assistant turn."""
    messages = normalize_messages_for_text_training(json.loads(messages_json))
    response = json.loads(response_json)
    reasoning, clean_body, unclosed = extract_reasoning_and_body(response)
    if unclosed:
        return None
    if require_reasoning and not reasoning:
        return None

    assistant_msg: dict[str, Any] = {"role": "assistant"}
    if reasoning:
        assistant_msg["content"] = f"<think>\n{reasoning}\n</think>\n{clean_body}".strip()
    else:
        assistant_msg["content"] = clean_body
    if response.get("tool_calls"):
        assistant_msg["tool_calls"] = response["tool_calls"]
    return [*messages, assistant_msg]


def slice_rollout_at_first_failure(
    turns: list[dict[str, Any]],
    first_fail_idx: int,
    *,
    gamma: float = 0.0,
) -> list[dict[str, Any]]:
    """KISS credit assignment for asymmetrical failed multi-turn rollouts.

    Truncates turns after `first_fail_idx` (recovery noise after veering off track
    is discarded) and assigns per-turn loss weight: `1.0` on the failing turn,
    `0.0` on earlier valid turns by default (or `gamma**(first_fail_idx - t)`).
    """
    if not turns or first_fail_idx < 0 or first_fail_idx >= len(turns):
        return []
    kept = []
    for idx, turn in enumerate(turns[: first_fail_idx + 1]):
        weight = 1.0 if idx == first_fail_idx else (gamma ** (first_fail_idx - idx) if gamma > 0.0 else 0.0)
        kept.append({**turn, "loss_weight": weight})
    return kept
