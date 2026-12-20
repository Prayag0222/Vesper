"""Tests for Phase 4: Request Router dynamic-agent suggestion.

Exercises app/agents/router.py:
  * RequestRouter.route() returns kind="dynamic_agent_needed" with a
    suggested_kind when no existing agent fits the task.
  * RequestRouter.route() returns kind="agent" when an existing agent matches.
  * RequestRouter.route() returns kind="direct_chat" for conversational input.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.agents.router import RequestRouter, RouteDecision


class _FakeHub:
    def __init__(self, agents=None):
        self._agents = dict(agents or {})

    def get(self, agent_id):
        return self._agents.get(agent_id)


def _agent(agent_id):
    return SimpleNamespace(id=agent_id, enabled=True)


def test_route_direct_chat_for_greeting():
    hub = _FakeHub()
    router = RequestRouter(agent_hub=hub)

    decision = router.route("hello sir")

    assert decision.kind == "direct_chat"
    assert decision.confidence > 0


def test_route_agent_when_existing_agent_matches():
    hub = _FakeHub({"coding_agent": _agent("coding_agent")})
    router = RequestRouter(agent_hub=hub)

    decision = router.route("write a python script")

    assert decision.kind == "agent"
    assert decision.agent_id == "coding_agent"


def test_route_dynamic_agent_needed_when_no_agent_fits():
    hub = _FakeHub()
    router = RequestRouter(agent_hub=hub)

    decision = router.route("research quantum computing on the web")

    assert decision.kind == "dynamic_agent_needed"
    assert decision.suggested_kind == "research"
    assert decision.confidence > 0


def test_route_dynamic_agent_suggests_coding_for_code_task():
    hub = _FakeHub()
    router = RequestRouter(agent_hub=hub)

    decision = router.route("build a web scraper in python")

    assert decision.kind == "dynamic_agent_needed"
    assert decision.suggested_kind == "coding"
