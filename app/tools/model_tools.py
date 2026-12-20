"""
Read-only and controlled LLM model inspection/switching tools for VESPER.

Allows the assistant to inspect the active model, list all models configured
in ``models/llm/*.json`` and ``.env`` with full provider/capability details,
and switch to another configured model through
:class:`app.llm.model_manager.ModelManager` without modifying core settings.
"""

from __future__ import annotations

from typing import Any, Dict

from app.llm.model_manager import get_manager


def get_active_model() -> Dict[str, Any]:
    """Return the currently active LLM model and provider details."""

    mgr = get_manager()
    active = mgr.state.active
    return {
        "active_model": active.model if active else None,
        "provider": active.provider if active else None,
        "display_name": active.display_name if active else None,
        "local": bool(active.local) if active else None,
        "runtime": active.runtime if active else None,
        "context_capacity": active.context_capacity if active else None,
        "modalities": list(active.modalities) if active else [],
        "metadata_source": active.metadata_source if active else None,
        "summary": mgr.describe_active(),
    }


def list_available_models(refresh: bool = False) -> Dict[str, Any]:
    """List all configured and discovered LLM models with full details."""

    mgr = get_manager()
    if refresh:
        mgr.refresh_inventory(force=True)
    runtime = mgr.describe_runtime()
    active_key = mgr.state.active.key if mgr.state.active else None
    models = [
        {
            "key": item.get("key"),
            "provider": item.get("provider"),
            "model": item.get("model"),
            "display_name": item.get("display_name"),
            "local": item.get("local"),
            "runtime": item.get("runtime"),
            "configured": item.get("configured"),
            "installed": item.get("installed"),
            "authenticated": item.get("authenticated"),
            "reachable": item.get("reachable"),
            "available": bool(item.get("reachable") or item.get("installed")),
            "active": item.get("key") == active_key,
            "context_capacity": item.get("context_capacity"),
            "modalities": item.get("modalities", []),
            "metadata_source": item.get("metadata_source"),
            "capabilities": item.get("capabilities", {}),
        }
        for item in runtime.get("models", [])
    ]
    return {
        "total_count": len(models),
        "active_model": mgr.active_model_name(),
        "models": models,
        "summary": mgr.describe_available(),
    }


def switch_model(target: str) -> Dict[str, Any]:
    """Switch the active LLM to *target* (model name, provider, or display name)."""

    mgr = get_manager()
    result = mgr.switch(target)
    active = mgr.state.active
    return {
        "ok": bool(result.get("ok")),
        "stage": result.get("stage"),
        "message": result.get("message", ""),
        "active_model": active.model if active else None,
        "provider": active.provider if active else None,
    }
