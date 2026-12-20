"""Smart request router.

Decides whether a user utterance should:
  a) go straight to the LLM as a normal conversational turn (greetings,
     short questions, chit-chat) -- no planner, no tools, no agent overhead;
  b) activate a specialist agent (search, code, file ops, system control,
     browsing) when the request genuinely needs tool use or multi-step reasoning.

This keeps the LLM from doing unnecessary work on simple turns and prevents
the planner/tool pipeline from firing when all the user wants is a chat.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)

# Strong signals that the user wants an ACTION performed, not just a chat.
_ACTION_VERBS = (
    "open", "launch", "start", "run", "create", "make", "write", "edit",
    "delete", "remove", "copy", "move", "search", "find", "browse", "go to",
    "navigate", "click", "download", "install", "update", "set", "change",
    "close", "quit", "shutdown", "restart", "lock", "sleep", "volume",
    "brightness", "play", "pause", "next", "previous", "organize",
    "summarize this file", "read this", "tell me about", "look up",
    "check", "list", "show me", "what is", "who is", "when is",
    "build", "develop", "construct",
)

# Tool-heavy domains that always route to an agent.
_TOOL_DOMAINS = (
    "file", "folder", "document", "pdf", "spreadsheet",
    "application", "app", "window", "desktop", "system",
    "browser", "chrome", "website", "url", "web", "online",
    "code", "script", "python", "program", "debug",
    "process", "volume", "brightness", "power", "shutdown",
)

# Weak signals = pure conversation, no agent needed.
_CONVERSATIONAL = (
    "hello", "hi ", "hey", "good morning", "good afternoon", "good evening",
    "how are you", "who are you", "what can you do", "thank you", "thanks",
    "bye", "goodbye", "nice to meet you",
)


@dataclass
class RouteDecision:
    """Routing decision for a user utterance."""

    kind: str  # "direct_chat", "agent", or "dynamic_agent_needed"
    agent_id: Optional[str] = None
    reason: str = ""
    confidence: float = 0.0
    suggested_kind: Optional[str] = None  # for dynamic_agent_needed: coding/research/etc.


class RequestRouter:
    """Routes utterances to direct-chat or a specialist agent."""

    def __init__(self, agent_hub=None):
        self.agent_hub = agent_hub

    def route(self, text: str) -> RouteDecision:
        cleaned = str(text or "").strip()
        if not cleaned:
            return RouteDecision("direct_chat", reason="empty_input", confidence=1.0)

        low = cleaned.lower()

        # 1. Pure conversation / greetings -> direct chat, no agent.
        if self._is_conversational(low):
            return RouteDecision(
                "direct_chat", reason="conversational", confidence=0.95
            )

        # 2. Short utterances (<=6 words) that aren't clearly action-oriented
        #    -> direct chat (trivial-turn direct path).
        words = [w for w in re.split(r"\s+", low) if w]
        if len(words) <= 6 and not self._is_action_oriented(low):
            return RouteDecision(
                "direct_chat", reason="trivial_turn", confidence=0.8
            )

        # 3. Action-oriented -> pick the best agent.
        agent_id = self._pick_agent(low)
        if agent_id:
            return RouteDecision(
                "agent", agent_id=agent_id, reason="action_requested", confidence=0.85
            )

        # 4. No existing agent fits -> suggest dynamic agent creation.
        suggested_kind = self._suggest_agent_kind(low)
        if suggested_kind:
            return RouteDecision(
                "dynamic_agent_needed",
                reason="no_existing_agent",
                confidence=0.7,
                suggested_kind=suggested_kind,
            )
        if self._is_informational(low):
            if self.agent_hub is not None and self.agent_hub.get("research_agent"):
                return RouteDecision(
                    "agent", agent_id="research_agent",
                    reason="informational_query", confidence=0.6,
                )
            return RouteDecision("direct_chat", reason="informational_no_agent", confidence=0.5)

        # 5. Default -> direct chat (don't force an agent on unclear input).
        return RouteDecision("direct_chat", reason="unclear", confidence=0.5)

    # -- helpers ---------------------------------------------------------

    def _is_conversational(self, low: str) -> bool:
        if any(phrase in low for phrase in _CONVERSATIONAL) and len(low) <= 60:
            return True
        conversational_patterns = (
            "how is everything",
            "how are things",
            "why is it unavailable",
            "why are you",
            "why did you",
            "what happened",
        )
        return any(p in low for p in conversational_patterns) and not self._is_action_oriented(low)

    def _is_action_oriented(self, low: str) -> bool:
        return any(verb in low for verb in _ACTION_VERBS)

    def _is_informational(self, low: str) -> bool:
        starters = ("what", "who", "when", "where", "why", "how", "tell me", "search", "look up")
        return any(low.startswith(s) for s in starters) or "search" in low

    def _pick_agent(self, low: str) -> Optional[str]:
        """Map an action-oriented utterance to the best agent id."""
        # Coding / code tasks
        if any(k in low for k in ("code", "python", "script", "program", "debug", "write code", "edit file")):
            if self.agent_hub is not None and self.agent_hub.get("coding_agent"):
                return "coding_agent"
        # Browser / web / search
        if any(k in low for k in ("browser", "chrome", "website", "url", "web ", "search", "look up", "browse", "open ")):
            if self.agent_hub is not None and self.agent_hub.get("browser_agent"):
                return "browser_agent"
        # Research / informational
        if any(k in low for k in ("research", "find", "look up", "tell me about", "what is", "who is")):
            if self.agent_hub is not None and self.agent_hub.get("research_agent"):
                return "research_agent"
        # System / desktop / files
        if any(k in low for k in ("file", "folder", "document", "pdf", "system", "desktop", "window",
                                   "volume", "brightness", "shutdown", "restart", "process", "app", "application")):
            if self.agent_hub is not None and self.agent_hub.get("system_agent"):
                return "system_agent"
        # Morning digest / scheduled
        if any(k in low for k in ("morning", "digest", "briefing", "summary")):
            if self.agent_hub is not None and self.agent_hub.get("morning_digest_agent"):
                return "morning_digest_agent"
        return None

    def _suggest_agent_kind(self, low: str) -> Optional[str]:
        """Suggest a new agent kind when no existing agent fits the task."""
        if any(kw in low for kw in ("code", "python", "script", "program", "debug", "build", "develop")):
            return "coding"
        if any(kw in low for kw in ("research", "find", "investigate", "look up", "search the web")):
            return "research"
        if any(kw in low for kw in ("automate", "control app", "desktop", "system", "file", "folder")):
            return "automation"
        if any(kw in low for kw in ("email", "calendar", "task", "schedule", "message")):
            return "communication"
        return None


# Module-level router instance for convenience.
_request_router: Optional[RequestRouter] = None


def get_request_router(agent_hub=None) -> RequestRouter:
    global _request_router
    if _request_router is None:
        _request_router = RequestRouter(agent_hub=agent_hub)
    elif agent_hub is not None:
        _request_router.agent_hub = agent_hub
    return _request_router
