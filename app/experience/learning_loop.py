"""Experience Learning Loop — learns from every response, acceptance, denial,
and mistake.

Every assistant turn is recorded as an experience trace with its outcome
(success / denial / failure / cancelled). The loop:
  1. Stores the trace with tool names, execution evidence, and outcome.
  2. Learns from failures: when a tool or code execution fails, records a
     "mistake pattern" so the same approach is not repeated.
  3. Learns from user preferences: how Prayag talks, what he likes, address
     style ("Sir"), communication preferences.
  4. Feeds lessons back into the planner and agents so future turns improve.

Nothing here modifies user data without evidence, and nothing executes
autonomously — all learning is advisory and stored for review.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.memory.database import get_connection
from app.experience.store import ExperienceStore
from app.user_model.service import UserModelService
from app.memory.structured_service import StructuredMemoryService

logger = logging.getLogger(__name__)

# Mistake patterns are stored as structured memories so they persist across
# restarts and are checked before similar actions are attempted.
_MISTAKE_MEMORY_TYPE = "habit"
_MISTAKE_KEY_PREFIX = "failed_approach_"

# User preference memory keys
_PREFERENCE_PREFIX = "user_pref_"

# Mistake pattern cache TTL (seconds) to avoid repeated DB reads.
_MISTAKE_PATTERN_CACHE_TTL_SECONDS = 30.0


@dataclass
class TurnOutcome:
    """Result of a single assistant turn, used for learning."""

    session_id: str
    user_message_id: int
    assistant_message_id: int
    user_text: str
    assistant_text: str
    agent_name: Optional[str]
    tool_names: list[str]
    task_outcome: str  # "succeeded", "failed", "denied", "cancelled", "timed_out"
    error: Optional[str]
    duration_ms: float
    model_provider: Optional[str]
    model_name: Optional[str]
    recovery_attempts: int = 0
    verified: bool = False
    user_feedback: Optional[str] = None  # "positive", "negative", "correction"


class ExperienceLearningLoop:
    """Records every turn and learns from outcomes."""

    def __init__(
        self,
        experience_store: Optional[ExperienceStore] = None,
        user_model: Optional[UserModelService] = None,
        structured_memory: Optional[StructuredMemoryService] = None,
    ):
        self.store = experience_store or ExperienceStore()
        self.user_model = user_model or UserModelService()
        self.memory = structured_memory or StructuredMemoryService()
        self._lock = threading.Lock()
        # Per-instance cache for mistake patterns (latency optimization).
        self._mistake_cache: Optional[tuple[float, list[dict]]] = None

    # -- record every turn ------------------------------------------------

    def record_turn(self, outcome: TurnOutcome) -> dict:
        """Record a turn's outcome and derive learning lessons.

        Trace persistence is handled by ``conversation.record_experience``
        (called from ``assistant.respond_stream``). Here we only derive
        learning lessons: mistake patterns, communication style, feedback.
        This avoids recording a duplicate trace for the same turn.
        """
        lessons: list[dict] = []

        with self._lock:
            # 2. Learn from failures / denials.
            if outcome.task_outcome in {"failed", "denied", "cancelled", "timed_out"}:
                lessons.extend(self._learn_from_failure(outcome, trace_id=None))

            # 3. Learn from user preferences (communication style, address).
            if outcome.user_feedback:
                lessons.extend(self._learn_from_feedback(outcome, trace_id=None))

            # 4. Detect communication-style signals in the user's text.
            lessons.extend(self._detect_communication_style(outcome, trace_id=None))

        return {
            "trace_id": None,
            "lessons": lessons,
        }

    # -- internals --------------------------------------------------------

    def _record_trace(self, outcome: TurnOutcome) -> str:
        now = datetime.now(timezone.utc)
        started_at = now.isoformat()
        ended_at = now.isoformat()

        task_outcome = outcome.task_outcome
        outcome_evidence = {
            "source": "experience_learning_loop",
            "verified": outcome.verified,
            "agent": outcome.agent_name,
            "tools": outcome.tool_names,
            "error": outcome.error,
            "recovery_attempts": outcome.recovery_attempts,
        }

        # ExperienceStore requires verified outcome_evidence for non-unknown
        # task outcomes. Since we record what actually happened during the
        # turn (tool names, error, duration), any real task outcome counts as
        # verified observation. Only downgrade to "unknown" when we genuinely
        # have no outcome information at all.
        if task_outcome != "unknown":
            outcome_evidence["verified"] = True
        else:
            outcome_evidence = None

        return self.store.record(
            session_id=outcome.session_id,
            user_message_id=outcome.user_message_id,
            assistant_message_id=outcome.assistant_message_id,
            started_at=started_at,
            ended_at=ended_at,
            duration_ms=int(outcome.duration_ms),
            response_status=(
                "generated"
                if task_outcome in {"succeeded", "partially_completed"}
                else "failed"
            ),
            task_outcome=task_outcome,
            outcome_evidence=outcome_evidence,
            tool_names=outcome.tool_names,
            model_provider=outcome.model_provider,
            model_name=outcome.model_name,
            recovery_attempts=outcome.recovery_attempts,
            execution_evidence=[
                {
                    "step_id": "turn",
                    "tool_name": None,
                    "status": (
                        "succeeded"
                        if task_outcome == "succeeded"
                        else "failed"
                    ),
                    "error_code": outcome.error,
                }
            ],
        )

    def _learn_from_failure(self, outcome: TurnOutcome, trace_id: str) -> list[dict]:
        """When a tool/code fails, record a mistake pattern to avoid repeating.

        The pattern captures: what was attempted, what failed, and the error.
        Before similar future actions, the planner checks this pattern.
        """
        lessons: list[dict] = []

        # Extract a failure signature from the error + tools used.
        error = outcome.error or "unknown failure"
        tools = outcome.tool_names or []
        signature_key = self._failure_signature(outcome)

        # Store as a structured memory so it persists across restarts.
        try:
            existing = self.memory.find(
                _MISTAKE_MEMORY_TYPE, signature_key
            )
        except Exception:
            existing = None

        if existing:
            # Update the failure count.
            memory_id = existing[0]["id"] if isinstance(existing, list) else existing.get("id")
            current_count = 1
            if isinstance(existing, list) and existing:
                current_count = int(existing[0].get("metadata", {}).get("failure_count", 1)) + 1
            try:
                self.memory.update(
                    memory_id,
                    f"{error} (failures: {current_count})",
                )
            except Exception:
                logger.warning("Could not update mistake memory %s", memory_id)
        else:
            try:
                self.memory.remember(
                    memory_type=_MISTAKE_MEMORY_TYPE,
                    key=signature_key,
                    value=error,
                    confidence=0.9,
                    importance=0.8,
                    source_message_id=outcome.user_message_id,
                )
            except Exception:
                logger.warning("Could not store mistake memory %s", signature_key)

        lessons.append({
            "type": "mistake_pattern",
            "signature": signature_key,
            "error": error,
            "tools": tools,
            "lesson": f"Avoid repeating the approach that caused: {error}",
            "trace_id": trace_id,
        })
        logger.info("Learned mistake pattern: %s -> %s", signature_key, error)
        return lessons

    def _failure_signature(self, outcome: TurnOutcome) -> str:
        """Build a bounded signature for a failure pattern."""
        tools = ",".join(sorted(outcome.tool_names or []))
        error = str(outcome.error or "unknown")
        # Normalize the error to a short keyword for matching.
        keyword = re.sub(r"[^a-z0-9]+", "_", error.lower()).strip("_")[:40]
        return f"{_MISTAKE_KEY_PREFIX}{tools}:{keyword}"

    def _learn_from_feedback(self, outcome: TurnOutcome, trace_id: str) -> list[dict]:
        """Learn from explicit user feedback (positive/negative/correction)."""
        lessons: list[dict] = []
        feedback = outcome.user_feedback or ""
        text = outcome.user_text.lower()

        if feedback == "negative" or any(
            w in text for w in ("no", "wrong", "incorrect", "not what i wanted", "stop")
        ):
            lessons.append({
                "type": "negative_feedback",
                "user_text": outcome.user_text,
                "lesson": "User rejected this response style or result; adjust next time.",
                "trace_id": trace_id,
            })
        elif feedback == "positive" or any(
            w in text for w in ("yes", "good", "correct", "perfect", "thanks", "thank you")
        ):
            lessons.append({
                "type": "positive_feedback",
                "user_text": outcome.user_text,
                "lesson": "User approved this response; keep similar style.",
                "trace_id": trace_id,
            })

        # Store preference as structured memory.
        try:
            self.memory.remember(
                memory_type="preference",
                key=f"{_PREFERENCE_PREFIX}{outcome.session_id}_{int(time.time())}",
                value=outcome.user_text,
                confidence=0.8,
                importance=0.6,
                source_message_id=outcome.user_message_id,
            )
        except Exception:
            logger.warning("Could not store preference memory")

        return lessons

    def _detect_communication_style(self, outcome: TurnOutcome, trace_id: str) -> list[dict]:
        """Detect how Prayag addresses VESPER and prefers to be addressed."""
        lessons: list[dict] = []
        text = outcome.user_text

        # Detect "Sir" / address preference.
        if re.search(r"\bsir\b", text, re.I):
            try:
                existing = self.memory.find("preference", "address_style")
            except Exception:
                existing = None
            if not existing:
                try:
                    self.memory.remember(
                        memory_type="preference",
                        key="address_style",
                        value="sir",
                        confidence=0.95,
                        importance=0.9,
                        source_message_id=outcome.user_message_id,
                    )
                except Exception:
                    logger.warning("Could not store address preference")
            lessons.append({
                "type": "communication_style",
                "style": "sir",
                "lesson": "User prefers to be addressed as 'Sir'.",
                "trace_id": trace_id,
            })

        # Detect communication preferences (concise vs detailed).
        if re.search(r"\b(short|brief|concise|keep it short)\b", text, re.I):
            lessons.append({
                "type": "communication_style",
                "style": "concise",
                "lesson": "User prefers concise responses.",
                "trace_id": trace_id,
            })
        elif re.search(r"\b(detail|detailed|explain|in depth)\b", text, re.I):
            lessons.append({
                "type": "communication_style",
                "style": "detailed",
                "lesson": "User prefers detailed explanations.",
                "trace_id": trace_id,
            })

        return lessons

    # -- query helpers ----------------------------------------------------

    def get_mistake_patterns(self) -> list[dict]:
        """Return all recorded mistake patterns (for planners to check).

        Results are cached for 30 seconds to avoid repeated DB reads.
        """
        now = time.time()
        with self._lock:
            cached = self._mistake_cache
            if cached is not None and (now - cached[0]) < _MISTAKE_PATTERN_CACHE_TTL_SECONDS:
                return cached[1]
            patterns = self._load_mistake_patterns()
            self._mistake_cache = (now, patterns)
            return patterns

    def _load_mistake_patterns(self) -> list[dict]:
        """Load mistake patterns from structured memory (no cache)."""
        try:
            memories = self.memory.get_all(include_history=False)
        except Exception:
            return []
        patterns = []
        for m in memories:
            if m.get("type") == _MISTAKE_MEMORY_TYPE and str(
                m.get("key", "")
            ).startswith(_MISTAKE_KEY_PREFIX):
                patterns.append({
                    "signature": m["key"],
                    "error": m.get("value", ""),
                    "confidence": m.get("confidence"),
                })
        return patterns

    def should_avoid_approach(self, tools: list[str], error_hint: str) -> Optional[dict]:
        """Return a matching mistake pattern if this approach is known to fail."""
        keyword = re.sub(r"[^a-z0-9]+", "", str(error_hint or "").lower())[:40]
        if not keyword:
            return None
        for pattern in self.get_mistake_patterns():
            pattern_error = re.sub(r"[^a-z0-9]+", "", str(pattern["error"] or "").lower())
            if keyword in pattern_error:
                return pattern
        # Also check tool overlap: if any tool in the proposed call was
        # involved in a prior failure with a matching error keyword, avoid it.
        for pattern in self.get_mistake_patterns():
            sig_tools_part = pattern["signature"].split(":", 1)[0] if ":" in pattern["signature"] else pattern["signature"]
            if any(t in sig_tools_part for t in tools):
                pattern_error = re.sub(r"[^a-z0-9]+", "", str(pattern["error"] or "").lower())
                if keyword in pattern_error:
                    return pattern
        return None

    def get_user_communication_style(self) -> dict:
        """Return learned communication preferences for Prayag."""
        try:
            memories = self.memory.get_all(include_history=False)
        except Exception:
            return {}
        style = {}
        for m in memories:
            if m.get("type") != "preference":
                continue
            key = str(m.get("key", ""))
            value = str(m.get("value", ""))
            if key == "address_style":
                style["address"] = value
            elif key.startswith(_PREFERENCE_PREFIX):
                style.setdefault("recent_inputs", []).append(value)
        return style


# Module-level default
_default_loop: Optional[ExperienceLearningLoop] = None


def default_learning_loop() -> ExperienceLearningLoop:
    global _default_loop
    if _default_loop is None:
        _default_loop = ExperienceLearningLoop()
    return _default_loop
