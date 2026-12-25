"""Multi-profile preflight launcher for OpenCode + rl_harness_proxy.

Profiles:
  upstream  : 0 GB VRAM; starts rl_harness_proxy (:4010) -> NVIDIA NIM qwen/qwen4-35b-a3b (off-policy rollouts).
  local     : ~9.7 GB VRAM; starts run-qwen4-35b-a3b-opencode.bat (:8080, OpenCode LoRA) + rl_harness_proxy (:4010 --force-local).
  nemochonk : 16 GB VRAM + RAM; starts run-nemochonk-nano-95b.bat (:8080, Strata NemoChonk + MTP) + rl_harness_proxy (:4010 --force-local).

Waits for all required services to report healthy, then prints the exact `opencode` command
(or launches it in a new shell when --open is passed).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from run_qwen4_opencode_rl import _load_nvidia_key, _proxy_healthy

MODELS_DIR = Path(r"C:\Users\user\models")
LOCAL_PROFILES: dict[str, tuple[Path, str]] = {
    "local": (MODELS_DIR / "run-qwen4-35b-a3b-opencode.bat", "particle-qwen4-opencode:64k"),
    "nemochonk": (MODELS_DIR / "run-nemochonk-nano-95b.bat", "nemochonk-nano-95b:32k"),
}


def _local_model_ready(port: int, expected_id: str) -> bool:
    try:
        resp = httpx.get(f"http://127.0.0.1:{port}/v1/models", timeout=1.0)
        if resp.status_code != 200:
            return False
        ids = {m.get("id") for m in (resp.json().get("data") or [])}
        return expected_id in ids
    except httpx.HTTPError:
        return False


def _spawn_detached(cmd: list[str], cwd: Path, env: dict[str, str]) -> subprocess.Popen[bytes]:
    flags = getattr(subprocess, "CREATE_NEW_CONSOLE", 0)
    return subprocess.Popen(cmd, cwd=str(cwd), env=env, creationflags=flags)


def _choose_profile() -> str:
    print("Select OpenCode RL profile:")
    print("  [1] upstream   (0 GB VRAM — NVIDIA NIM qwen/qwen4-35b-a3b for off-policy rollouts)")
    print("  [2] local      (~9.7 GB VRAM — local Qwen4-35B + OpenCode LoRA on :8080)")
    print("  [3] nemochonk  (16 GB VRAM + RAM — local NemoChonk-Nano-95B + MTP on :8080)")
    ans = input("Profile [1/2/3] (default 1): ").strip().lower()
    if ans in ("2", "local", "l"):
        return "local"
    if ans in ("3", "nemochonk", "n"):
        return "nemochonk"
    return "upstream"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Preflight launcher for OpenCode + rl_harness_proxy.")
    ap.add_argument("--profile", choices=["upstream", "local", "nemochonk"], default=None)
    ap.add_argument("--workdir", default=str(REPO_ROOT.parent / "rl_v2"))
    ap.add_argument("--db", default=str(REPO_ROOT / "harness_router.db"))
    ap.add_argument("--proxy-port", type=int, default=4010)
    ap.add_argument("--local-port", type=int, default=8080)
    ap.add_argument("--open", action="store_true", help="Open opencode in a new console window once ready.")
    args = ap.parse_args(argv)

    profile = args.profile or _choose_profile()
    env = dict(os.environ)
    nvidia_key = _load_nvidia_key([Path(args.workdir) / ".env", REPO_ROOT / ".env", REPO_ROOT.parent / "rl_v2" / ".env"])
    if nvidia_key:
        env["NVIDIA_APIKEY"] = nvidia_key

    local_spec = LOCAL_PROFILES.get(profile)
    if local_spec is not None:
        bat_path, model_alias = local_spec
        if not _local_model_ready(args.local_port, model_alias):
            if not bat_path.is_file():
                raise FileNotFoundError(f"Missing launcher: {bat_path}")
            print(f"[preflight] Starting local server: {bat_path}")
            _spawn_detached(["cmd.exe", "/k", str(bat_path)], MODELS_DIR, env)
            for _ in range(180):
                if _local_model_ready(args.local_port, model_alias):
                    break
                time.sleep(1.0)
            else:
                raise RuntimeError(f"Local server did not expose {model_alias} on :{args.local_port}")
        print(f"[ready] Local model {model_alias} is up on :{args.local_port}")

    if not _proxy_healthy(args.proxy_port):
        serve_cmd = [
            sys.executable, "-m", "rl_harness_proxy.cli",
            "--db", args.db,
            "serve", "--port", str(args.proxy_port),
        ]
        if local_spec is not None:
            _, model_alias = local_spec
            serve_cmd.extend([
                "--local-url", f"http://127.0.0.1:{args.local_port}/v1/chat/completions",
                "--local-model", model_alias,
                "--force-local",
            ])
        print(f"[preflight] Starting rl_harness_proxy on :{args.proxy_port} ({profile})")
        _spawn_detached(serve_cmd, REPO_ROOT, env)
        for _ in range(60):
            if _proxy_healthy(args.proxy_port):
                break
            time.sleep(0.5)
        else:
            raise RuntimeError(f"rl_harness_proxy failed health check on :{args.proxy_port}")
    print(f"[ready] rl_harness_proxy is healthy on :{args.proxy_port}")

    next_cmd = f'cd /d "{args.workdir}" && set RL_PROXY_URL=http://127.0.0.1:{args.proxy_port} && opencode -m rl-proxy/qwen4-9b'
    print("\n=== Services Ready ===")
    print(f"Profile : {profile}")
    print(f"Next cmd: {next_cmd}")

    if args.open:
        _spawn_detached(["cmd.exe", "/k", next_cmd], Path(args.workdir), {**env, "RL_PROXY_URL": f"http://127.0.0.1:{args.proxy_port}"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
