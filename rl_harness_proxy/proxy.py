"""FastAPI OpenAI-compatible multi-harness proxy with SSE streaming and trajectory logging."""
from __future__ import annotations

import json
import logging
import os
import random
import ssl
from dataclasses import dataclass
from pathlib import Path
from typing import Any, AsyncIterator

import httpx
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

from rl_harness_proxy.store import BucketRoute, ProxyStore
from rl_harness_proxy.trace_filter import analyze_response_trace, extract_text_from_content


logger = logging.getLogger("rl_harness_proxy")


DEFAULT_NVIDIA_ENV_FILE = Path(r"C:\Users\user\Documents\dev\rl_v2\.env")


def _resolve_nvidia_api_key(configured: str) -> str:
    """Resolve NVIDIA API key from config, process env, or the hardcoded rl_v2 .env fallback."""
    if configured:
        return configured
    env_val = os.environ.get("NVIDIA_APIKEY") or os.environ.get("NVIDIA_API_KEY")
    if env_val:
        return env_val
    if DEFAULT_NVIDIA_ENV_FILE.is_file():
        for line in DEFAULT_NVIDIA_ENV_FILE.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() in ("NVIDIA_APIKEY", "NVIDIA_API_KEY"):
                val = v.strip().strip('"').strip("'")
                if val:
                    return val
    return ""


def _upstream_client(url: str) -> httpx.AsyncClient:
    """Honor an existing Requests CA bundle alongside default/certifi CAs for HTTPS."""
    bundle = os.getenv("REQUESTS_CA_BUNDLE")
    if (url.lower().startswith("https://") and bundle
            and not os.getenv("SSL_CERT_FILE") and not os.getenv("SSL_CERT_DIR")):
        try:
            import certifi
            ctx = ssl.create_default_context(cafile=certifi.where())
        except ImportError:
            ctx = ssl.create_default_context()
        ctx.load_verify_locations(cafile=bundle)
        return httpx.AsyncClient(timeout=180.0, verify=ctx)
    return httpx.AsyncClient(timeout=180.0)


@dataclass
class ProxyConfig:
    """Runtime configuration for the proxy server."""
    db_path: str = "harness_router.db"
    local_url: str = "http://127.0.0.1:11434/v1/chat/completions"
    local_model_override: str = ""
    openrouter_url: str = "https://openrouter.ai/api/v1/chat/completions"
    openrouter_api_key: str = ""
    nvidia_url: str = "https://integrate.api.nvidia.com/v1/chat/completions"
    nvidia_api_key: str = ""
    oracle_model_override: str = ""
    held_out_rate: float = 0.10
    default_harness: str = "opencode"
    force_local: bool = False


class OutcomePayload(BaseModel):
    """Outcome event posted by a harness hook or verifier."""
    harness_id: str
    verified_win: int | None = None
    trajectory_id: int | None = None
    session_id: str | None = None


def classify_bucket_name(payload: dict[str, Any], headers: dict[str, str]) -> str:
    """Assign a request to exactly one logical bucket (REQ-1)."""
    explicit = headers.get("x-bucket") or (payload.get("metadata") or {}).get("bucket")
    if explicit in {"tool_orch", "coder", "oracle_debug", "qwen4_research"}:
        return str(explicit)
    if str(payload.get("model") or "").lower() in {"qwen4-9b", "qwen4-9b-128k"}:
        return "qwen4_research"

    messages = payload.get("messages") or []
    last_text = extract_text_from_content(messages[-1].get("content")) if messages else ""
    lower = last_text.lower()
    if any(k in lower for k in ("traceback", "segfault", "deadlock", "architect")):
        return "oracle_debug"
    if payload.get("tools"):
        return "tool_orch"
    return "coder"


def assemble_sse_chunks(chunks: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Assemble streamed OpenAI SSE delta chunks into a single assistant message and usage dict."""
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_calls_by_idx: dict[int, dict[str, Any]] = {}
    usage: dict[str, Any] = {}

    for chunk in chunks:
        if chunk.get("usage"):
            usage = chunk["usage"]
        choices = chunk.get("choices") or []
        if not choices:
            continue
        delta = choices[0].get("delta") or {}
        if delta.get("content"):
            content_parts.append(delta["content"])
        r_piece = delta.get("reasoning_content") or delta.get("reasoning")
        if r_piece:
            reasoning_parts.append(r_piece)
        for tc in delta.get("tool_calls") or []:
            idx = int(tc.get("index", 0))
            slot = tool_calls_by_idx.setdefault(
                idx,
                {"id": tc.get("id", f"call_{idx}"), "type": "function", "function": {"name": "", "arguments": ""}},
            )
            if tc.get("id"):
                slot["id"] = tc["id"]
            fn = tc.get("function") or {}
            if fn.get("name"):
                slot["function"]["name"] += fn["name"]
            if fn.get("arguments"):
                slot["function"]["arguments"] += fn["arguments"]

    msg: dict[str, Any] = {
        "role": "assistant",
        "content": "".join(content_parts),
    }
    if reasoning_parts:
        msg["reasoning_content"] = "".join(reasoning_parts)
    if tool_calls_by_idx:
        msg["tool_calls"] = [tool_calls_by_idx[k] for k in sorted(tool_calls_by_idx)]
    return msg, usage


def create_app(config: ProxyConfig | None = None, store: ProxyStore | None = None) -> FastAPI:
    """Create the FastAPI proxy application."""
    cfg = config or ProxyConfig(
        openrouter_api_key=os.environ.get("OPENROUTER_API_KEY", ""),
    )
    db = store or ProxyStore(cfg.db_path)
    app = FastAPI(title="RL Harness Proxy", version="0.1.0")
    app.state.store = db
    app.state.config = cfg

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "db_path": str(db.db_path)}

    @app.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {"id": "qwopus35-4b-v3-mtp", "object": "model", "owned_by": "local"},
                {"id": "kestrel-4b-coder", "object": "model", "owned_by": "local"},
            ],
        }

    @app.post("/v1/outcomes")
    async def post_outcome(body: OutcomePayload) -> dict[str, Any]:
        harness = db.get_harness(body.harness_id)
        if not harness:
            raise HTTPException(status_code=422, detail=f"Undeclared or disabled harness: {body.harness_id}")
        if body.verified_win not in (None, 0, 1):
            raise HTTPException(status_code=422, detail="verified_win must be 0, 1, or null")
        updated = db.record_outcome(
            verified_win=body.verified_win,
            trajectory_id=body.trajectory_id,
            session_id=body.session_id,
            harness_id=body.harness_id,
        )
        if updated == 0:
            raise HTTPException(status_code=404, detail="Matching trajectory not found")
        return {"updated": updated}

    async def _handle_chat(request: Request, path_harness: str | None = None) -> Response:
        payload = await request.json()
        headers_lower = {k.lower(): v for k, v in request.headers.items()}
        harness_id = path_harness or headers_lower.get("x-harness-id") or cfg.default_harness
        harness = db.get_harness(harness_id)
        if not harness:
            raise HTTPException(status_code=403, detail=f"Unsupported or disabled harness: {harness_id}")

        bucket_name = classify_bucket_name(payload, headers_lower)
        bucket_id = f"{harness_id}:{bucket_name}"
        route: BucketRoute | None = db.get_bucket_route(bucket_id)
        if not route:
            route = db.get_bucket_route(f"{cfg.default_harness}:{bucket_name}")
        if not route:
            raise HTTPException(status_code=404, detail=f"No route configured for bucket {bucket_id}")

        use_local = cfg.force_local or (route.status == "active")
        upstream_payload = dict(payload)
        if use_local:
            target_url = cfg.local_url
            upstream_headers: dict[str, str] = {"Content-Type": "application/json"}
            upstream_payload["model"] = cfg.local_model_override or route.gguf_ref
            provider = "local"
            terms_eligible = True
        else:
            if route.oracle_provider == "nvidia" and cfg.openrouter_url == "https://openrouter.ai/api/v1/chat/completions":
                target_url = cfg.nvidia_url
                api_key = _resolve_nvidia_api_key(cfg.nvidia_api_key)
            else:
                target_url = cfg.openrouter_url
                api_key = cfg.openrouter_api_key or os.environ.get("OPENROUTER_API_KEY", "")
            upstream_headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            }
            upstream_payload["model"] = cfg.oracle_model_override or route.oracle_model_id
            provider = "openrouter"
            terms_eligible = route.allows_output_training

        session_id = headers_lower.get("x-session-id") or "default"
        declared_tools = json.loads(harness["declared_tools_json"] or "[]")
        is_stream = bool(upstream_payload.get("stream", False))
        is_held_out = (not use_local) and (random.random() < cfg.held_out_rate)

        if not is_stream:
            async with _upstream_client(target_url) as client:
                resp = await client.post(target_url, json=upstream_payload, headers=upstream_headers)
            if resp.status_code >= 400:
                return JSONResponse(status_code=resp.status_code, content=resp.json())
            data = resp.json()
            choices = data.get("choices") or []
            if not choices:
                return JSONResponse(status_code=502, content={"error": "Upstream returned empty choices", "raw": data})
            choice_msg = choices[0].get("message") or {}
            finish_reason = choices[0].get("finish_reason")
            is_empty_or_truncated = (finish_reason == "length") or (
                not (choice_msg.get("content") or "").strip() and not (choice_msg.get("tool_calls") or [])
            )
            usage = data.get("usage") or {}
            analysis = analyze_response_trace(payload, choice_msg, harness_declared_tools=declared_tools)
            if not analysis.tool_valid:
                logger.warning("tool_valid=False session=%s reason=%s", session_id, analysis.rejection_reason)
            traj_id = db.insert_trajectory(
                session_id=session_id,
                harness_id=harness_id,
                bucket_id=route.bucket_id,
                provider=provider,
                model_used=upstream_payload["model"],
                messages_json=json.dumps(payload.get("messages") or []),
                response_json=json.dumps(choice_msg),
                reasoning_chars=analysis.reasoning_chars,
                has_valid_reasoning=analysis.has_valid_reasoning,
                tool_call_count=analysis.tool_call_count,
                tokens_in=int(usage.get("prompt_tokens", 0)),
                tokens_out=int(usage.get("completion_tokens", 0)),
                cost_usd=float(usage.get("cost", 0.0) or 0.0),
                is_streamed=False,
                tool_valid=analysis.tool_valid,
                terms_eligible=terms_eligible,
                is_held_out=is_held_out,
                verified_win=0 if is_empty_or_truncated else None,
            )
            return JSONResponse(
                content=data,
                headers={"x-trajectory-id": str(traj_id), "x-bucket-id": route.bucket_id},
            )

        async def _stream_and_log() -> AsyncIterator[bytes]:
            parsed_chunks: list[dict[str, Any]] = []
            async with _upstream_client(target_url) as client:
                async with client.stream("POST", target_url, json=upstream_payload, headers=upstream_headers) as resp:
                    if resp.status_code >= 400:
                        err_bytes = await resp.aread()
                        yield err_bytes
                        return
                    async for line in resp.aiter_lines():
                        if not line:
                            yield b"\n"
                            continue
                        yield (line + "\n").encode("utf-8")
                        if line.startswith("data: "):
                            body = line[6:].strip()
                            if body == "[DONE]":
                                continue
                            try:
                                parsed_chunks.append(json.loads(body))
                            except json.JSONDecodeError:
                                pass

            if parsed_chunks:
                choice_msg, usage = assemble_sse_chunks(parsed_chunks)
                finish_reason = next(
                    (
                        c.get("finish_reason")
                        for chunk in reversed(parsed_chunks)
                        for c in (chunk.get("choices") or [])
                        if c.get("finish_reason")
                    ),
                    None,
                )
                is_empty_or_truncated = (finish_reason == "length") or (
                    not (choice_msg.get("content") or "").strip() and not (choice_msg.get("tool_calls") or [])
                )
                analysis = analyze_response_trace(payload, choice_msg, harness_declared_tools=declared_tools)
                if not analysis.tool_valid:
                    logger.warning("tool_valid=False session=%s reason=%s", session_id, analysis.rejection_reason)
                db.insert_trajectory(
                    session_id=session_id,
                    harness_id=harness_id,
                    bucket_id=route.bucket_id,
                    provider=provider,
                    model_used=upstream_payload["model"],
                    messages_json=json.dumps(payload.get("messages") or []),
                    response_json=json.dumps(choice_msg),
                    reasoning_chars=analysis.reasoning_chars,
                    has_valid_reasoning=analysis.has_valid_reasoning,
                    tool_call_count=analysis.tool_call_count,
                    tokens_in=int(usage.get("prompt_tokens", 0)),
                    tokens_out=int(usage.get("completion_tokens", 0)),
                    cost_usd=float(usage.get("cost", 0.0) or 0.0),
                    is_streamed=True,
                    tool_valid=analysis.tool_valid,
                    terms_eligible=terms_eligible,
                    is_held_out=is_held_out,
                    verified_win=0 if is_empty_or_truncated else None,
                )

        return StreamingResponse(_stream_and_log(), media_type="text/event-stream")

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Response:
        return await _handle_chat(request, path_harness=None)

    @app.post("/h/{harness_id}/v1/chat/completions")
    async def harness_chat_completions(harness_id: str, request: Request) -> Response:
        return await _handle_chat(request, path_harness=harness_id)

    return app
