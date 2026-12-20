"""Fast interactive & CLI tester for configured and custom LLM models/APIs.

Reads API keys and base URLs from ``.env`` and discovers models from
``models/llm/models.json`` plus ``.env`` overrides. Also lets you paste any
model name (e.g. ``llama-3.1-8b-instant``, ``gemini-2.5-flash``,
``groq:openai/gpt-oss-120b``, ``ollama:vesper-core:latest``) to test it fast,
including realistic multi-step tool-calling latency simulation.

Usage:
    ./.venv/Scripts/python.exe scripts/test_models.py
    ./.venv/Scripts/python.exe scripts/test_models.py --all
    ./.venv/Scripts/python.exe scripts/test_models.py --model groq:openai/gpt-oss-120b --multistep
    ./.venv/Scripts/python.exe scripts/test_models.py --model gemini:gemini-3.1-flash-lite --tools
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv

load_dotenv(PROJECT_ROOT / ".env", override=True)

from app.core.config import settings
from llm.online_client import OnlineLLMClient

SAMPLE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_system_status",
            "description": "Get CPU, RAM, and battery usage of the laptop.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_folder",
            "description": "List files and folders inside a directory path.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "headless_search",
            "description": "Search the web without opening a visible browser.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "open_folder",
            "description": "Open a folder in Windows File Explorer.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
]

DEFAULT_SIMPLE_PROMPT = "Reply with OK and your model/purpose in 5 words."
DEFAULT_MULTISTEP_PROMPT = (
    "You are VESPER, a personal AI assistant. Please complete these steps in order: "
    "1) Check my current system status (CPU and RAM), "
    "2) List the folders inside D:\\Edith, and "
    "3) Summarize both observations in one concise sentence for the user."
)


def _load_catalog_models() -> List[Tuple[str, str, str]]:
    """Return list of (provider, model, source) from models.json and .env."""
    seen: set[Tuple[str, str]] = set()
    items: List[Tuple[str, str, str]] = []

    def add(provider: str, model: str, source: str) -> None:
        p = str(provider or "").strip().lower()
        m = str(model or "").strip()
        if not p or not m or (p, m) in seen:
            return
        seen.add((p, m))
        items.append((p, m, source))

    add("ollama", os.getenv("OLLAMA_MODEL", settings.OLLAMA_MODEL), ".env OLLAMA_MODEL")
    add("groq", os.getenv("ONLINE_MODEL", settings.ONLINE_MODEL), ".env ONLINE_MODEL")
    add("gemini", os.getenv("GEMINI_MODEL", settings.GEMINI_MODEL), ".env GEMINI_MODEL")
    if os.getenv("NVIDIA_MODEL", "").strip():
        add("nvidia", os.getenv("NVIDIA_MODEL", ""), ".env NVIDIA_MODEL")
    add("nvidia", os.getenv("NVIDIA_MODEL", settings.NVIDIA_MODEL), ".env NVIDIA_MODEL")

    for agent in ("BROWSER", "CODING", "RESEARCH", "SYSTEM", "MORNING_DIGEST"):
        p = os.getenv(f"AGENT_{agent}_PROVIDER", "").strip().lower()
        m = os.getenv(f"AGENT_{agent}_MODEL", "").strip()
        if p and m:
            add(p, m, f".env AGENT_{agent}")

    models_json = PROJECT_ROOT / "models" / "llm" / "models.json"
    if models_json.exists():
        try:
            data = json.loads(models_json.read_text(encoding="utf-8"))
            rows = data.get("models", []) if isinstance(data, dict) else data
            if isinstance(rows, list):
                for row in rows:
                    if isinstance(row, dict):
                        add(row.get("provider", ""), row.get("model", ""), "models.json")
        except Exception as exc:
            print(f"[WARN] Could not parse {models_json}: {exc}")

    return items


def _infer_provider(spec: str) -> Tuple[str, str]:
    """Parse 'provider:model' or infer provider from a bare model name."""
    raw = str(spec or "").strip()
    if ":" in raw:
        prefix, rest = raw.split(":", 1)
        if prefix.lower() in {"groq", "gemini", "ollama", "openai", "nvidia"}:
            return prefix.lower(), rest.strip()
    low = raw.lower()
    if "gemini" in low or "gemma" in low:
        return "gemini", raw
    if "nemotron" in low or low.startswith("nvidia/"):
        return "nvidia", raw
    if raw.endswith(":latest") or "gguf" in low or raw.startswith("vesper") or raw.startswith("edith"):
        return "ollama", raw
    return "groq", raw


def _fake_tool_output(name: str) -> str:
    if name == "get_system_status":
        return json.dumps({"ok": True, "cpu_percent": 18, "ram_percent": 62, "battery": "82%"})
    if name == "list_folder":
        return json.dumps({"ok": True, "entries": ["app", "docs", "models", "scripts", "tests"]})
    if name == "headless_search":
        return json.dumps({"ok": True, "results": [{"title": "AI News", "url": "https://example.com"}]})
    return json.dumps({"ok": True})


def _ollama_round(model: str, messages: List[Dict[str, Any]], tools: List[dict] | None) -> Tuple[str, List[dict]]:
    base = (os.getenv("OLLAMA_BASE_URL", settings.OLLAMA_BASE_URL) or "http://localhost:11434").rstrip("/")
    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": False,
        "think": False,
        "options": {"num_ctx": int(os.getenv("OLLAMA_NUM_CTX", "8192"))},
    }
    if tools:
        payload["tools"] = tools
    req = urllib.request.Request(
        f"{base}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=45) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    msg = data.get("message") or {}
    return str(msg.get("content") or "").strip(), list(msg.get("tool_calls") or [])


def _cloud_round(
    client: OnlineLLMClient,
    provider: str,
    model: str,
    messages: List[Dict[str, Any]],
    tools: List[dict] | None,
) -> Tuple[str, List[dict]]:
    if provider in {"groq", "openai", "nvidia"}:
        api_key = (
            os.getenv("NVIDIA_API_KEY", "").strip()
            if provider == "nvidia"
            else client.api_key.strip()
        )
        base_url = (
            os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1").strip()
            if provider == "nvidia"
            else client.base_url.strip()
        )
        if not api_key or not base_url:
            raise RuntimeError(f"Missing API key or base URL for {provider} in .env")
        text, calls = client._groq_request(
            messages,
            tools=tools,
            model_override=model,
            api_key_override=api_key,
            base_url_override=base_url,
        )
        return str(text or "").strip(), list(calls or [])
    if provider == "gemini":
        if not client.gemini_api_key.strip():
            raise RuntimeError("Missing GEMINI_API_KEY in .env")
        text, calls = client._gemini_request(messages, tools=tools, stream=False, model_override=model)
        return str(text or "").strip(), list(calls or [])
    raise RuntimeError(f"Unsupported provider: {provider}")


def run_single(provider: str, model: str, prompt: str, use_tools: bool, multistep: bool) -> bool:
    tools = SAMPLE_TOOLS if (use_tools or multistep) else None
    max_rounds = 4 if multistep else 1
    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": "You are VESPER. Use the provided tools when asked to inspect system state or folders."},
        {"role": "user", "content": prompt},
    ]
    client = OnlineLLMClient() if provider != "ollama" else None
    round_timings: List[str] = []
    t_total = time.perf_counter()

    try:
        final_text = ""
        for round_idx in range(1, max_rounds + 1):
            t_round = time.perf_counter()
            if provider == "ollama":
                text, calls = _ollama_round(model, messages, tools)
            else:
                if client is None:
                    raise RuntimeError("Missing cloud LLM client")
                text, calls = _cloud_round(client, provider, model, messages, tools)
            round_ms = (time.perf_counter() - t_round) * 1000

            if calls and multistep:
                called_names = [
                    (c.get("function") or {}).get("name", "?")
                    for c in calls
                    if isinstance(c, dict)
                ]
                round_timings.append(f"r{round_idx}:{round_ms:.0f}ms({','.join(called_names)})")
                normalized_calls = []
                for idx, call in enumerate(calls):
                    c = dict(call)
                    if not c.get("id"):
                        c["id"] = f"sim_{round_idx}_{idx}"
                    normalized_calls.append(c)
                messages.append({"role": "assistant", "content": text, "tool_calls": normalized_calls})
                for call in normalized_calls:
                    fn_name = (call.get("function") or {}).get("name", "")
                    messages.append({
                        "role": "tool",
                        "tool_call_id": call["id"],
                        "name": fn_name,
                        "content": _fake_tool_output(fn_name),
                    })
                continue

            round_timings.append(f"r{round_idx}:{round_ms:.0f}ms(final)")
            final_text = text or (f"[tool_calls={len(calls)}]" if calls else "")
            break

        total_ms = (time.perf_counter() - t_total) * 1000
        if not final_text:
            raise RuntimeError("Empty response received")
        steps_info = " | ".join(round_timings)
        print(f"  [PASS] {provider}/{model} | total={total_ms:.0f}ms [{steps_info}]")
        print(f"         -> {final_text[:180]}")
        return True
    except urllib.error.HTTPError as exc:
        total_ms = (time.perf_counter() - t_total) * 1000
        body = ""
        try:
            body = exc.read().decode("utf-8", errors="replace")[:160]
        except Exception:
            pass
        print(f"  [FAIL] {provider}/{model} ({total_ms:.0f} ms) -> HTTP {exc.code} {body}")
        return False
    except Exception as exc:
        total_ms = (time.perf_counter() - t_total) * 1000
        print(f"  [FAIL] {provider}/{model} ({total_ms:.0f} ms) -> {exc}")
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Fast API & multi-step model tester using .env credentials.")
    parser.add_argument("--all", action="store_true", help="Test all discovered models.")
    parser.add_argument("--model", action="append", default=[], help="Model name or provider:model (repeatable).")
    parser.add_argument("--tools", action="store_true", help="Include sample tool schemas.")
    parser.add_argument("--multistep", action="store_true", help="Simulate multi-step tool calling and log per-round latency.")
    parser.add_argument("--prompt", default="", help="Custom test prompt.")
    args = parser.parse_args()

    catalog = _load_catalog_models()
    targets: List[Tuple[str, str]] = []
    multistep = args.multistep

    if args.all:
        targets = [(p, m) for p, m, _ in catalog]
    elif args.model:
        targets = [_infer_provider(m) for m in args.model]
    else:
        print("\n=== VESPER Model & API Tester (.env credentials) ===")
        for idx, (p, m, src) in enumerate(catalog, 1):
            print(f"  [{idx}] {p:7s} | {m}  ({src})")
        print("  [A] Test ALL listed models")
        print("  Or paste any model name (e.g. llama-3.1-8b-instant, gemini:gemini-3.1-flash-lite)")
        choice = input("\nSelect number(s) (e.g. 1,2), 'A', or paste model name: ").strip()
        if not choice:
            return 0
        if choice.lower() == "a":
            targets = [(p, m) for p, m, _ in catalog]
        elif all(part.strip().isdigit() for part in choice.split(",") if part.strip()):
            for part in choice.split(","):
                part = part.strip()
                if not part:
                    continue
                i = int(part) - 1
                if 0 <= i < len(catalog):
                    targets.append((catalog[i][0], catalog[i][1]))
        else:
            for part in choice.split(","):
                if part.strip():
                    targets.append(_infer_provider(part.strip()))

        if not multistep and not args.tools:
            mode = input("Run multi-step tool-calling latency simulation? [y/N]: ").strip().lower()
            multistep = mode in {"y", "yes"}

    if not targets:
        print("No models selected.")
        return 1

    prompt = args.prompt.strip() or (DEFAULT_MULTISTEP_PROMPT if multistep else DEFAULT_SIMPLE_PROMPT)
    print(f"\nTesting {len(targets)} model(s) (tools={args.tools or multistep}, multistep={multistep})...\n")
    ok_count = 0
    for provider, model in targets:
        if run_single(provider, model, prompt, args.tools, multistep):
            ok_count += 1

    print(f"\nDone: {ok_count}/{len(targets)} passed.")
    return 0 if ok_count == len(targets) else 1


if __name__ == "__main__":
    raise SystemExit(main())
