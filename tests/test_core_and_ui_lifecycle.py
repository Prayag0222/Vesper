"""Consolidated Core, Command, Orchestration, and Desktop Window Lifecycle tests."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from app import main
from app.core.commands import (
    is_hibernate_command,
    is_shutdown_command,
    is_sleep_command,
)
from app.core.events import Event, EventBus, EventType
from app.core.lifecycle_models import TaskStatus
from app.core.orchestration_controller import OrchestrationController
from app.ui.desktop_window import EdithDesktopWindow


class CommandTests(unittest.TestCase):
    def test_sleep_command_is_case_and_punctuation_insensitive(self):
        self.assertTrue(is_sleep_command("Sleep!"))
        self.assertTrue(is_sleep_command("  SLEEP  "))

    def test_sleep_command_requires_an_exact_command(self):
        self.assertFalse(is_sleep_command("don't sleep"))
        self.assertFalse(is_sleep_command("sleep mode"))
        self.assertFalse(is_sleep_command(""))

    def test_sleep_aliases_are_exact_and_normalized(self):
        self.assertTrue(is_sleep_command("Go   to sleep!"))
        self.assertTrue(is_sleep_command("stop."))
        self.assertTrue(is_sleep_command("Sleep"))
        self.assertFalse(is_sleep_command("exit"))
        self.assertFalse(is_sleep_command("please stop"))

    def test_hibernate_command_requires_an_exact_command(self):
        self.assertTrue(is_hibernate_command("Hibernate!"))
        self.assertFalse(is_hibernate_command("please hibernate"))

    def test_exit_is_the_only_exact_shutdown_command(self):
        self.assertTrue(is_shutdown_command("Exit!"))
        self.assertFalse(is_shutdown_command("please exit"))
        self.assertFalse(is_shutdown_command("shutdown edith"))


class _MockEventBus(EventBus):
    def __init__(self):
        self.events = []

    def publish(self, event: Event):
        self.events.append(event)


class TestTaskLifecycle(unittest.TestCase):
    def setUp(self):
        self.bus = _MockEventBus()
        self.controller = OrchestrationController(self.bus)

    def test_task_lifecycle_transitions(self):
        task = self.controller.start_task("Test objective")
        self.assertEqual(task.status, TaskStatus.RECEIVED)

        self.controller.update_task_status(task, TaskStatus.RUNNING)
        self.assertEqual(task.status, TaskStatus.RUNNING)

        self.controller.update_task_status(task, TaskStatus.COMPLETED)
        self.assertEqual(task.status, TaskStatus.COMPLETED)

        event_types = [e.type for e in self.bus.events]
        self.assertIn(EventType.TASK_CREATED, event_types)
        self.assertIn(EventType.TASK_STATUS_CHANGED, event_types)
        self.assertIn(EventType.TASK_COMPLETED, event_types)

    def test_task_failure(self):
        task = self.controller.start_task("Test failure")
        self.controller.update_task_status(task, TaskStatus.FAILED, error="Something went wrong")
        self.assertEqual(task.status, TaskStatus.FAILED)
        self.assertEqual(task.error, "Something went wrong")


def test_system_monitor_stops_when_requested_and_records_resource_health(monkeypatch):
    class StopEvent:
        stopped = False

        def is_set(self):
            return self.stopped

        def wait(self, _seconds):
            self.stopped = True
            return True

    calls = []
    monkeypatch.setattr(main.psutil, "cpu_percent", lambda interval: 12.5)
    monkeypatch.setattr(main.psutil, "virtual_memory", lambda: SimpleNamespace(percent=37.0))
    monkeypatch.setattr(
        main.runtime_state,
        "update_resource_status",
        lambda cpu, memory: calls.append((cpu, memory)),
    )
    extensions = SimpleNamespace(registry={}, loaded_extensions={})
    lifecycle = SimpleNamespace(is_shutting_down=False)
    main.system_monitor(extensions, None, lifecycle, StopEvent())
    assert calls == [(12.5, 37.0)]


class DesktopWindowLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.desktop = EdithDesktopWindow.__new__(EdithDesktopWindow)
        self.desktop.window = Mock()
        self.desktop._closed = False
        self.desktop._allow_close = False

    def test_user_close_hides_window_and_cancels_close(self):
        self.assertFalse(self.desktop._on_closing())
        self.desktop.window.hide.assert_called_once_with()
        self.assertFalse(self.desktop._closed)

    def test_programmatic_close_is_allowed(self):
        self.desktop.close()
        self.assertTrue(self.desktop._allow_close)
        self.desktop.window.destroy.assert_called_once_with()
        self.assertTrue(self.desktop._on_closing())
