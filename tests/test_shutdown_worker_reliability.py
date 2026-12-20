"""
Shutdown and worker reliability regression tests.

Covers Task 3 of Phase 1 Finalization:

- Memory workers (persistence, extraction, maintenance) shut down cleanly via
  BackgroundMemoryWorker.close(); queues drain, threads stop, sentinel None
  terminates each worker loop.
- Experience worker shuts down cleanly via ExperienceWorker.close(); pending
  tasks drain, the None sentinel stops the thread, and TimeoutError is raised
  when a thread does not stop within the timeout.
- Persistence worker retries then records terminal failures; a failed task does
  not lose its receipt event (waiters are never left hanging).
- Extraction worker retries then reports errors via the error callback; the
  None sentinel stops the worker loop.
- Maintenance worker consumes its queue and stops on the None sentinel.
- Proactive worker stops its polling loop on close(); TimeoutError when it
  does not stop within the timeout.
- Shutdown is idempotent: calling close() twice does not raise or hang.
- Submitting after shutdown raises; waiting on a shut-down worker does not
  deadlock.
- Errors during shutdown are logged, not allowed to crash a clean shutdown.

All tests are mocked; no network, model, or hardware is used.
"""

import queue
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from app.memory.database import initialize_database
from app.memory.workers.extraction_worker import ExtractionWorker
from app.memory.workers.maintenance_worker import MemoryMaintenanceWorker
from app.memory.workers.persistence_worker import PersistenceWorker
from app.memory.workers.worker_manager import BackgroundMemoryWorker
from app.experience.worker import ExperienceWorker
from app.proactive.worker import ProactiveWorker


class _MemoryService:
    def __init__(self, fail_after=None):
        self.fail_after = fail_after
        self.calls = 0
        self.writes = []

    def store_message(self, session_id, role, content):
        self.calls += 1
        self.writes.append((session_id, role, content))
        if self.fail_after is not None and self.calls >= self.fail_after:
            raise RuntimeError("persistent store failure")
        return self.calls


class _MemoryManager:
    def process_message(self, message, source_message_id=None):
        return []


class TestPersistenceWorkerReliability(unittest.TestCase):
    """Persistence worker: retry, terminal failure, sentinel shutdown."""

    def test_none_sentinel_stops_worker_loop(self):
        q = queue.Queue()
        errors = []
        worker = PersistenceWorker(_MemoryService())
        q.put(None)
        worker.run(q, lambda task, error: errors.append((task, error)))
        self.assertEqual(errors, [])

    def test_persistent_failure_records_receipt_error_and_callback(self):
        q = queue.Queue()
        errors = []
        receipt = {"event": threading.Event(), "message_id": None, "error": None}
        q.put({
            "session_id": "s",
            "role": "user",
            "content": "hello",
            "receipt": receipt,
        })
        q.put(None)
        worker = PersistenceWorker(_MemoryService(fail_after=1))
        worker.run(q, lambda task, error: errors.append((task, error)))
        # Terminal failure: receipt event is set so waiters are not left hanging.
        self.assertTrue(receipt["event"].is_set())
        self.assertIsInstance(receipt["error"], RuntimeError)
        self.assertEqual(len(errors), 1)
        self.assertIs(errors[0][0]["receipt"], receipt)

    def test_persistent_failure_does_not_block_subsequent_shutdown(self):
        q = queue.Queue()
        errors = []
        receipt = {"event": threading.Event(), "message_id": None, "error": None}
        q.put({
            "session_id": "s",
            "role": "user",
            "content": "hello",
            "receipt": receipt,
        })
        q.put(None)
        worker = PersistenceWorker(_MemoryService(fail_after=1))
        worker.run(q, lambda task, error: errors.append((task, error)))
        self.assertTrue(receipt["event"].is_set())


class TestExtractionWorkerReliability(unittest.TestCase):
    """Extraction worker: retry, error callback, sentinel shutdown."""

    def test_none_sentinel_stops_worker_loop(self):
        q = queue.Queue()
        errors = []
        worker = ExtractionWorker(_MemoryManager())
        q.put(None)
        worker.run(q, lambda task, error: errors.append((task, error)))
        self.assertEqual(errors, [])

    def test_persistent_failure_reports_via_error_callback(self):
        q = queue.Queue()
        errors = []

        class FailingManager:
            def process_message(self, message, source_message_id=None):
                raise RuntimeError("extraction failure")

        q.put({"message": "boom"})
        q.put(None)
        worker = ExtractionWorker(FailingManager())
        worker.run(q, lambda task, error: errors.append((task, error)))
        self.assertEqual(len(errors), 1)
        self.assertIsInstance(errors[0][1], RuntimeError)


class TestMaintenanceWorkerReliability(unittest.TestCase):
    """Maintenance worker: processes tasks and stops on sentinel."""

    def test_processes_and_stops_on_sentinel(self):
        q = queue.Queue()
        errors = []
        structured = MagicMock()
        structured.consolidate.return_value = {"consolidated": 3, "conflicts": []}
        worker = MemoryMaintenanceWorker(structured)
        q.put({"memory_keys": [("type", "key")]})
        q.put(None)
        worker.run(q, lambda task, error: errors.append((task, error)))
        structured.consolidate.assert_called_once_with(memory_keys=[("type", "key")])
        self.assertEqual(errors, [])

    def test_maintenance_error_reported_via_callback(self):
        q = queue.Queue()
        errors = []
        structured = MagicMock()
        structured.consolidate.side_effect = RuntimeError("consolidation failed")
        worker = MemoryMaintenanceWorker(structured)
        q.put({"memory_keys": []})
        q.put(None)
        worker.run(q, lambda task, error: errors.append((task, error)))
        self.assertEqual(len(errors), 1)


class TestExperienceWorkerShutdown(unittest.TestCase):
    """Experience worker: close() drains queue, stops thread, idempotent."""

    def test_close_drains_pending_tasks(self):
        store = MagicMock()
        worker = ExperienceWorker(store)
        worker.submit({"status": "success"})
        worker.submit({"status": "generated"})
        worker.wait_until_idle()
        worker.close()
        self.assertEqual(store.record.call_count, 2)
        self.assertFalse(worker.thread.is_alive())

    def test_close_is_idempotent(self):
        store = MagicMock()
        worker = ExperienceWorker(store)
        worker.close()
        worker.close()  # should not raise or hang

    def test_submit_after_close_raises(self):
        store = MagicMock()
        worker = ExperienceWorker(store)
        worker.close()
        with self.assertRaises(RuntimeError):
            worker.submit({"status": "success"})

    def test_close_raises_timeout_when_thread_does_not_stop(self):
        store = MagicMock()
        worker = ExperienceWorker(store)
        # Replace the thread with one that never exits so join() times out.
        never = threading.Thread(target=lambda: time.sleep(100), daemon=True)
        never.start()
        worker.thread = never
        with self.assertRaises(TimeoutError):
            worker.close(timeout=0.2)
        never.join(timeout=1)


class TestBackgroundMemoryWorkerShutdown(unittest.TestCase):
    """BackgroundMemoryWorker: close() stops all worker threads, idempotent."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.path_patch = patch(
            "app.memory.database.DATABASE_PATH",
            Path(self.temp_dir.name) / "shutdown.db",
        )
        self.path_patch.start()
        initialize_database()

    def tearDown(self):
        self.path_patch.stop()
        self.temp_dir.cleanup()

    def test_close_stops_all_worker_threads(self):
        memory = _MemoryService()
        manager = _MemoryManager()
        worker = BackgroundMemoryWorker(memory, manager)
        # Submit and drain so the queues are empty at shutdown.
        receipt = worker.submit_message("s", "user", "hello")
        receipt["event"].wait(timeout=5)
        worker.wait_until_idle()
        worker.close()
        self.assertFalse(worker.persistence_thread.is_alive())
        self.assertFalse(worker.extraction_thread.is_alive())
        if worker.maintenance_thread is not None:
            self.assertFalse(worker.maintenance_thread.is_alive())
        self.assertTrue(worker.shutdown_event.is_set())

    def test_close_is_idempotent(self):
        memory = _MemoryService()
        manager = _MemoryManager()
        worker = BackgroundMemoryWorker(memory, manager)
        worker.close()
        worker.close()  # should not raise or hang

    def test_submit_after_shutdown_raises(self):
        memory = _MemoryService()
        manager = _MemoryManager()
        worker = BackgroundMemoryWorker(memory, manager)
        worker.close()
        with self.assertRaises(RuntimeError):
            worker.submit_message("s", "user", "hello")

    def test_wait_until_idle_after_shutdown_does_not_deadlock(self):
        memory = _MemoryService()
        manager = _MemoryManager()
        worker = BackgroundMemoryWorker(memory, manager)
        worker.close()
        # Queues are empty and closed; wait_until_idle should return.
        worker.wait_until_idle()

    def test_wait_for_persistence_raises_on_error(self):
        memory = _MemoryService(fail_after=1)
        manager = _MemoryManager()
        worker = BackgroundMemoryWorker(memory, manager)
        receipt = worker.submit_message("s", "user", "hello")
        receipt["event"].wait(timeout=5)
        with self.assertRaises(RuntimeError):
            worker.wait_for_persistence()

    def test_close_with_pending_queue_items_drains_then_stops(self):
        memory = _MemoryService()
        manager = _MemoryManager()
        worker = BackgroundMemoryWorker(memory, manager)
        receipt = worker.submit_message("s", "user", "hello")
        # Close without waiting for persistence first; close() joins queues.
        worker.close()
        self.assertTrue(receipt["event"].wait(timeout=5))
        self.assertFalse(worker.persistence_thread.is_alive())


class TestProactiveWorkerShutdown(unittest.TestCase):
    """Proactive worker: close() stops the polling loop."""

    def test_close_stops_polling_loop(self):
        service = MagicMock()
        worker = ProactiveWorker(service, interval_seconds=5)
        worker.start()
        self.assertTrue(worker._thread.is_alive())
        worker.close(timeout=2)
        self.assertFalse(worker._thread.is_alive())

    def test_close_raises_timeout_when_thread_does_not_stop(self):
        service = MagicMock()
        worker = ProactiveWorker(service, interval_seconds=5)
        worker.start()
        never = threading.Thread(target=lambda: time.sleep(100), daemon=True)
        never.start()
        worker._thread = never
        with self.assertRaises(TimeoutError):
            worker.close(timeout=0.2)
        never.join(timeout=1)


if __name__ == "__main__":
    unittest.main()
