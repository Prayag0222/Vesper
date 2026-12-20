"""Data-only planning against the host-authorized capability inventory."""

from __future__ import annotations

import json
import logging

from app.agents.plan_contracts import ExecutionPlan

logger = logging.getLogger(__name__)


def _extract_json_object(raw: str) -> dict | None:
    """Parse a JSON object from *raw*, tolerating markdown code fences."""
    text = str(raw or "").strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except (TypeError, ValueError):
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            try:
                parsed = json.loads(text[start : end + 1])
                return parsed if isinstance(parsed, dict) else None
            except (TypeError, ValueError):
                return None
        return None


def _normalize_plan_payload(payload: dict) -> dict:
    """Normalize common LLM JSON quirks into the strict ExecutionPlan contract."""
    cleaned: dict = {
        "goal": payload.get("goal") or payload.get("objective") or "",
        "steps": [],
    }
    if isinstance(payload.get("success_criteria"), list):
        cleaned["success_criteria"] = [
            str(item).strip()[:300]
            for item in payload["success_criteria"][:8]
            if isinstance(item, str) and item.strip()
        ]

    raw_steps = payload.get("steps")
    if not isinstance(raw_steps, list):
        return cleaned

    for idx, row in enumerate(raw_steps, start=1):
        if not isinstance(row, dict):
            continue
        step_id = str(row.get("id") or row.get("step_id") or f"step_{idx}").strip()
        tool = str(row.get("tool") or row.get("tool_name") or row.get("name") or "").strip()
        desc = str(row.get("description") or row.get("title") or f"Run {tool or step_id}").strip()
        args = row.get("arguments")
        if args is None:
            args = row.get("args")
        if not isinstance(args, dict):
            args = {}
        deps = row.get("depends_on")
        if not isinstance(deps, list):
            deps = []
        deps = [str(d).strip() for d in deps if isinstance(d, str) and d.strip()]

        step_obj: dict = {
            "id": step_id,
            "description": desc[:500],
            "tool": tool,
            "arguments": args,
            "depends_on": deps,
        }
        if isinstance(row.get("retry_safe"), bool):
            step_obj["retry_safe"] = row["retry_safe"]

        cond = row.get("condition")
        if isinstance(cond, dict) and {"step_id", "status"}.issubset(cond):
            step_obj["condition"] = {
                "step_id": str(cond["step_id"]).strip(),
                "status": str(cond["status"]).strip(),
            }

        ver = row.get("verification")
        if isinstance(ver, dict) and isinstance(ver.get("tool"), str) and ver.get("tool").strip():
            assertions = ver.get("assertions")
            if isinstance(assertions, list) and 1 <= len(assertions) <= 8:
                norm_asserts = []
                for a in assertions:
                    if isinstance(a, dict) and a.get("path") and a.get("op"):
                        entry = {"path": str(a["path"]), "op": str(a["op"])}
                        if "value" in a:
                            entry["value"] = a["value"]
                        norm_asserts.append(entry)
                if norm_asserts:
                    step_obj["verification"] = {
                        "tool": str(ver["tool"]).strip(),
                        "arguments": ver.get("arguments") if isinstance(ver.get("arguments"), dict) else {},
                        "assertions": norm_asserts,
                    }

        cleaned["steps"].append(step_obj)
    return cleaned


class Planner:
    """Ask the configured model for a bounded plan; never dispatch tool calls."""

    def __init__(self, max_steps: int = 12):
        self.max_steps = max(1, min(int(max_steps), 12))

    def plan(self, objective: str, feedback=None, *, context="", executor=None, llm=None):
        if llm is None or not callable(getattr(llm, "generate_for_task", None)):
            return None
        if executor is None:
            raise ValueError("Planner requires the existing authorized tool executor")
        schemas = executor.authorized_schemas(str(objective or ""), limit=24,
                                              origin="local_interactive")
        system_prompt = (
            "Create an execution plan as JSON only; do not execute actions. "
            "Use ONLY tool names and parameter schemas from authorized_tools. "
            "Return ONLY keys: goal, steps, optional success_criteria. "
            "Each step MUST have: id (string like s1), description (string), tool (exact tool name), "
            "arguments (object), depends_on (array of prior step ids, e.g. []). "
            "Omit verification unless you include a valid read-only tool AND 1+ assertions "
            "with {path, op} where op is one of equals, not_equals, contains, exists, truthy. "
            "Example: {\"goal\":\"open youtube\",\"steps\":[{\"id\":\"s1\",\"description\":\"Play video\","
            "\"tool\":\"play_youtube\",\"arguments\":{\"query\":\"GTA 6\"},\"depends_on\":[]}]}."
        )
        correction_hint = ""
        for attempt in range(2):
            user_payload = {
                "goal": str(objective or "")[:2000],
                "context": str(context or "")[:6000],
                "authorized_tools": schemas,
                "previous_failure_feedback": (
                    correction_hint or str(feedback or "")
                )[:3000],
                "step_limit": self.max_steps,
            }
            prompt = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
            ]
            response = llm.generate_for_task(prompt, "agent_planning")
            payload = _extract_json_object(response)
            if payload is None:
                logger.info("Planner returned invalid JSON (attempt %d)", attempt + 1)
                correction_hint = "Previous output was not valid JSON. Return a single valid JSON object only."
                continue
            normalized = _normalize_plan_payload(payload)
            try:
                return ExecutionPlan.from_dict(normalized, max_steps=self.max_steps)
            except (TypeError, ValueError) as exc:
                logger.info("Planner returned an invalid plan (%s, attempt %d)", type(exc).__name__, attempt + 1)
                correction_hint = f"Previous plan failed validation: {exc}. Fix and return valid JSON."
        return None
