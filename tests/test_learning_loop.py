"""Tests for Phase 4: Experience Learning Loop.

Exercises app/experience/learning_loop.py:
  * ExperienceLearningLoop.record_turn() — records every turn outcome and
    derives lessons.
  * ExperienceLearningLoop.get_mistake_patterns() — returns recorded mistake
    patterns for planner checking.
  * ExperienceLearningLoop.should_avoid_approach() — returns a matching
    pattern when an approach is known to fail (never repeat mistakes).
  * ExperienceLearningLoop.get_user_communication_style() — returns learned
    preferences (address style "Sir", concise vs detailed).
"""

from __future__ import annotations

import pytest

from app.experience.learning_loop import (
    ExperienceLearningLoop,
    TurnOutcome,
)


def _make_loop():
    return ExperienceLearningLoop()


def test_record_turn_success_stores_trace_and_lessons():
    loop = _make_loop()
    outcome = TurnOutcome(
        session_id="s1",
        user_message_id=1,
        assistant_message_id=2,
        user_text="hello sir",
        assistant_text="Hello, Sir. How can I help?",
        agent_name=None,
        tool_names=[],
        task_outcome="succeeded",
        error=None,
        duration_ms=100.0,
        model_provider="ollama",
        model_name="edith:latest",
    )
    result = loop.record_turn(outcome)

    assert "trace_id" in result
    assert isinstance(result["lessons"], list)
    # Detects "sir" address preference.
    assert any(l.get("type") == "communication_style" for l in result["lessons"])


def test_record_turn_failure_records_mistake_pattern():
    loop = _make_loop()
    outcome = TurnOutcome(
        session_id="s1",
        user_message_id=1,
        assistant_message_id=2,
        user_text="run this script",
        assistant_text="I encountered an error.",
        agent_name="coding_agent",
        tool_names=["sandbox_run_python"],
        task_outcome="failed",
        error="ModuleNotFoundError: No module named 'foo'",
        duration_ms=500.0,
        model_provider="ollama",
        model_name="edith:latest",
    )
    result = loop.record_turn(outcome)

    assert "trace_id" in result
    patterns = loop.get_mistake_patterns()
    assert len(patterns) >= 1
    assert patterns[0]["signature"].startswith("failed_approach_")


def test_should_avoid_approach_matches_known_failure():
    loop = _make_loop()
    outcome = TurnOutcome(
        session_id="s1",
        user_message_id=1,
        assistant_message_id=2,
        user_text="run code",
        assistant_text="failed",
        agent_name="coding_agent",
        tool_names=["sandbox_run_python"],
        task_outcome="failed",
        error="Permission denied accessing protected path",
        duration_ms=300.0,
        model_provider="ollama",
        model_name="edith:latest",
    )
    loop.record_turn(outcome)

    # A similar approach should be avoided.
    match = loop.should_avoid_approach(
        tools=["sandbox_run_python"], error_hint="Permission denied accessing protected path"
    )
    assert match is not None
    assert "error" in match


def test_get_user_communication_style_detects_sir():
    loop = _make_loop()
    outcome = TurnOutcome(
        session_id="s1",
        user_message_id=1,
        assistant_message_id=2,
        user_text="yes sir that is correct",
        assistant_text="Thank you, Sir.",
        agent_name=None,
        tool_names=[],
        task_outcome="succeeded",
        error=None,
        duration_ms=100.0,
        model_provider=None,
        model_name=None,
    )
    loop.record_turn(outcome)

    style = loop.get_user_communication_style()
    assert style.get("address") == "sir"


def test_negative_feedback_records_lesson():
    loop = _make_loop()
    outcome = TurnOutcome(
        session_id="s1",
        user_message_id=1,
        assistant_message_id=2,
        user_text="no that is wrong",
        assistant_text="Sorry about that.",
        agent_name=None,
        tool_names=[],
        task_outcome="failed",
        error=None,
        duration_ms=100.0,
        model_provider=None,
        model_name=None,
        user_feedback="negative",
    )
    result = loop.record_turn(outcome)

    assert any(l.get("type") == "negative_feedback" for l in result["lessons"])
