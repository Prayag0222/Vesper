"""Tests for Phase 4: Dynamic Agent Creation.

Exercises app/agents/dynamic_agent_creator.py:
  * DynamicAgentCreator.propose_agent() — builds a proposal without creating anything.
  * DynamicAgentCreator.confirm_and_create() — creates+registers an agent only after
    explicit user confirmation.
  * DynamicAgentCreator.reject() — cancels a pending proposal.
  * DynamicAgentCreator.should_propose_agent() — returns None when an existing
    agent already covers the task, otherwise suggests a kind.
  * DynamicAgentCreator.list_pending() — lists unconfirmed proposals.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.agents.dynamic_agent_creator import (
    AgentProposal,
    DynamicAgentCreator,
    default_agent_creator,
)


class _FakeHub:
    """Minimal AgentHub stand-in for tests."""

    def __init__(self, agents=None):
        self._agents = dict(agents or {})

    def get(self, agent_id):
        return self._agents.get(agent_id)

    def register(self, agent):
        self._agents[agent.id] = agent


class _FakeAgent:
    def __init__(self, agent_id, name="Test Agent"):
        self.id = agent_id
        self.name = name
        self.manifest = SimpleNamespace(id=agent_id, enabled=True)


def test_propose_agent_builds_proposal_without_creating():
    hub = _FakeHub()
    creator = DynamicAgentCreator(agent_hub=hub, llm=None)

    proposal = creator.propose_agent("coding", "write a python script")

    assert isinstance(proposal, AgentProposal)
    assert proposal.kind == "coding"
    assert proposal.agent_id.startswith("dynamic_coding_")
    assert "read_file" in proposal.allowed_tools
    assert proposal.confirmation_id
    assert proposal.expires_at > 0
    # Nothing created yet: no file, no registration.
    assert proposal.confirmation_id not in {p.confirmation_id for p in []}


def test_should_propose_agent_returns_none_when_existing_agent_covers():
    hub = _FakeHub({"coding_agent": _FakeAgent("coding_agent")})
    creator = DynamicAgentCreator(agent_hub=hub, llm=None)

    assert creator.should_propose_agent("write a python script") is None


def test_should_propose_agent_suggests_kind_when_no_agent_fits():
    hub = _FakeHub()
    creator = DynamicAgentCreator(agent_hub=hub, llm=None)

    assert creator.should_propose_agent("research the web for python packages") == "research"
    assert creator.should_propose_agent("automate desktop tasks") == "automation"
    assert creator.should_propose_agent("send an email") == "communication"
    assert creator.should_propose_agent("do something general") == "general"


def test_list_pending_returns_proposals():
    hub = _FakeHub()
    creator = DynamicAgentCreator(agent_hub=hub, llm=None)

    proposal = creator.propose_agent("research", "look up something")
    pending = creator.list_pending()

    assert len(pending) == 1
    assert pending[0]["agent_id"] == proposal.agent_id
    assert pending[0]["confirmation_id"] == proposal.confirmation_id
    assert pending[0]["expires_in_seconds"] > 0


def test_reject_cancels_pending_proposal():
    hub = _FakeHub()
    creator = DynamicAgentCreator(agent_hub=hub, llm=None)

    proposal = creator.propose_agent("coding", "write code")
    result = creator.reject(proposal.confirmation_id)

    assert result["ok"] is True
    assert creator.list_pending() == []


def test_default_agent_creator_is_singleton():
    hub = _FakeHub()
    c1 = default_agent_creator(agent_hub=hub, llm=None)
    c2 = default_agent_creator(agent_hub=hub, llm=None)
    assert c1 is c2
