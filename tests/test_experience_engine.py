import sqlite3
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from app.conversation.service import ConversationService
from app.core.assistant import VesperAssistant
from app.experience.store import ExperienceStore
from app.experience.worker import ExperienceWorker
from app.experience.learning import LearningEngine
from app.memory.database import SCHEMA_VERSION, get_connection, initialize_database
from app.memory.workers.worker_manager import BackgroundMemoryWorker


class _Memory:
    def store_message(self, session_id, role, content):
        with get_connection() as connection:
            cursor = connection.execute(
                "INSERT INTO messages(session_id, role, content) VALUES (?, ?, ?)",
                (session_id, role, content),
            )
            return cursor.lastrowid

    def get_context(self, _query):
        return ""


class _Manager:
    def process_message(self, _message, source_message_id=None):
        return []


class _LLM:
    def generate_stream(self, _messages, memory_context=""):
        yield "A response."


class _FailedLLM:
    def generate_stream(self, _messages, memory_context=""):
        raise RuntimeError("generation failed")
        yield "unreachable"


class ExperienceEngineTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.db_path = Path(self.temp_dir.name) / "experience.db"
        self.path_patch = patch(
            "app.memory.database.DATABASE_PATH", self.db_path
        )
        self.path_patch.start()
        self.connections = []
        from app.memory import database
        original_open_connection = database._open_connection

        def tracked_connection():
            connection = original_open_connection()
            self.connections.append(connection)
            return connection

        self.connection_patch = patch(
            "app.memory.database._open_connection",
            side_effect=tracked_connection,
        )
        self.connection_patch.start()
        initialize_database()

    def tearDown(self):
        self.connection_patch.stop()
        for connection in self.connections:
            try:
                connection.close()
            except sqlite3.Error:
                pass
        self.path_patch.stop()
        self.temp_dir.cleanup()

    def test_trace_store_links_turns_without_storing_raw_text(self):
        memory = _Memory()
        session = "trace-session"
        user_id = memory.store_message(session, "user", "private prompt")
        assistant_id = memory.store_message(session, "assistant", "private result")
        store = ExperienceStore()

        trace_id = store.record(
            session_id=session,
            user_message_id=user_id,
            assistant_message_id=assistant_id,
            started_at="2026-12-11T10:00:00+00:00",
            ended_at="2026-12-11T10:00:01+00:00",
            duration_ms=1000,
            status="success",
            tool_names=["search", "search"],
        )
        trace = store.get(trace_id)

        self.assertEqual(trace["user_message_id"], user_id)
        self.assertEqual(trace["assistant_message_id"], assistant_id)
        self.assertEqual(trace["tool_names"], ["search"])
        with get_connection() as connection:
            columns = {row["name"] for row in connection.execute(
                "PRAGMA table_info(experience_traces)"
            )}
            self.assertNotIn("prompt", columns)
            self.assertNotIn("response", columns)
            self.assertEqual(connection.execute(
                "SELECT COUNT(*) FROM experience_traces"
            ).fetchone()[0], 1)

    def test_assistant_records_success_in_background_worker(self):
        memory = _Memory()
        manager = _Manager()
        worker = BackgroundMemoryWorker(memory, manager)
        conversation = ConversationService(memory, worker)
        try:
            response = VesperAssistant().respond(
                conversation, _LLM(), manager, "private user request"
            )
            worker.wait_until_idle()
            trace = ExperienceStore().list_for_session(conversation.session_id)[0]
        finally:
            worker.close()

        self.assertEqual(response, "A response.")
        self.assertEqual(trace["response_status"], "generated")
        self.assertEqual(trace["task_outcome"], "unknown")
        self.assertEqual(trace["status"], "success")
        self.assertIsNotNone(trace["user_message_id"])
        self.assertIsNotNone(trace["assistant_message_id"])
        self.assertIsNone(trace["task_summary"])
        self.assertIsNone(trace["result_summary"])

    def test_assistant_records_verified_ia08_outcome_with_correlation(self):
        class Understanding:
            def understand(self, *_args):
                from app.environment.request_understanding import RequestUnderstanding
                return RequestUnderstanding("open test", "open test", steps=("open",), is_complex=True)

        class Engine:
            def handle_confirmation(self, _text):
                return None

            def run(self, _goal, *, task, **_kwargs):
                return {
                    "status": "completed", "task_id": task.task_id,
                    "task_outcome": "succeeded",
                    "outcome_evidence": {"source": "independent_step_verification", "verified": True},
                    "tool_names": ["inspect"], "recovery_attempts": 0,
                    "execution_evidence": [{"step_id": "s1", "tool_name": "inspect",
                        "status": "succeeded", "attempts": 1, "duration_ms": 3.0,
                        "verification_source": "read_only_tool_result",
                        "permission_decision": "allowed"}],
                }

        memory = _Memory()
        manager = _Manager()
        worker = BackgroundMemoryWorker(memory, manager)
        conversation = ConversationService(memory, worker)
        assistant = VesperAssistant(request_understanding_service=Understanding(), execution_engine=Engine())
        try:
            assistant.respond(conversation, _LLM(), manager, "open test")
            worker.wait_until_idle()
            trace = ExperienceStore().list_for_session(conversation.session_id)[0]
        finally:
            worker.close()
        self.assertEqual(trace["task_outcome"], "succeeded")
        self.assertEqual(trace["tool_names"], ["inspect"])
        self.assertEqual(trace["execution_evidence"][0]["verification_source"], "read_only_tool_result")
        self.assertEqual(trace["outcome_evidence"]["verified"], True)
        self.assertIsNotNone(trace["task_id"])

    def test_failed_response_keeps_task_outcome_unknown(self):
        memory = _Memory()
        manager = _Manager()
        worker = BackgroundMemoryWorker(memory, manager)
        conversation = ConversationService(memory, worker)
        try:
            with self.assertRaisesRegex(RuntimeError, "generation failed"):
                VesperAssistant().respond(
                    conversation, _FailedLLM(), manager, "request"
                )
            worker.wait_until_idle()
            trace = ExperienceStore().list_for_session(conversation.session_id)[0]
        finally:
            worker.close()

        self.assertEqual(trace["response_status"], "failed")
        self.assertEqual(trace["task_outcome"], "unknown")

    def test_explicit_task_outcomes_require_verified_source_and_persist(self):
        store = ExperienceStore()
        common = {
            "session_id": "verified-outcomes",
            "user_message_id": None,
            "assistant_message_id": None,
            "started_at": datetime.now(timezone.utc).isoformat(),
            "ended_at": datetime.now(timezone.utc).isoformat(),
            "duration_ms": 1,
            "response_status": "generated",
        }
        for outcome in ("succeeded", "failed", "partially_completed"):
            with self.subTest(outcome=outcome):
                trace_id = store.record(
                    **common,
                    task_outcome=outcome,
                    outcome_evidence={"source": "user_confirmation", "verified": True},
                )
                trace = store.get(trace_id)
                self.assertEqual(trace["response_status"], "generated")
                self.assertEqual(trace["task_outcome"], outcome)
                self.assertEqual(
                    trace["outcome_evidence"],
                    {"source": "user_confirmation", "verified": True},
                )

        with self.assertRaisesRegex(ValueError, "source and verified"):
            store.record(**common, task_outcome="succeeded")
        with self.assertRaisesRegex(ValueError, "source and verified"):
            store.record(
                **common,
                task_outcome="failed",
                outcome_evidence={"source": "model_inference", "verified": False},
            )

    def test_legacy_trace_migration_preserves_status_and_defaults_outcome(self):
        legacy_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        legacy_path = Path(legacy_dir.name) / "legacy.db"
        legacy_patch = patch("app.memory.database.DATABASE_PATH", legacy_path)
        legacy_patch.start()
        try:
            connection = sqlite3.connect(legacy_path)
            connection.execute("""CREATE TABLE messages (
                id INTEGER PRIMARY KEY, session_id TEXT, role TEXT NOT NULL,
                content TEXT NOT NULL, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )""")
            connection.execute("""CREATE TABLE experience_traces (
                id INTEGER PRIMARY KEY, session_id TEXT, user_message_id INTEGER,
                assistant_message_id INTEGER, started_at TEXT NOT NULL,
                ended_at TEXT NOT NULL, duration_ms REAL NOT NULL,
                status TEXT NOT NULL, error_type TEXT,
                tool_names TEXT NOT NULL DEFAULT '[]', user_feedback TEXT,
                task_summary TEXT, result_summary TEXT
            )""")
            connection.execute("""INSERT INTO experience_traces (
                id, started_at, ended_at, duration_ms, status
            ) VALUES (7, 'start', 'end', 1, 'success')""")
            connection.commit()
            connection.close()

            initialize_database()
            trace = ExperienceStore().get(7)
            self.assertEqual(trace["status"], "success")
            self.assertEqual(trace["response_status"], "generated")
            self.assertEqual(trace["task_outcome"], "unknown")
            self.assertIsNone(trace["outcome_evidence"])
            with get_connection() as connection:
                self.assertEqual(
                    connection.execute("PRAGMA user_version").fetchone()[0],
                    SCHEMA_VERSION,
                )
                tables = {
                    row["name"] for row in connection.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'"
                    )
                }
                self.assertIn("learning_candidates", tables)
                self.assertIn("learning_candidate_evidence", tables)
                self.assertEqual(
                    connection.execute(
                        "SELECT COUNT(*) FROM experience_traces WHERE id = 7"
                    ).fetchone()[0],
                    1,
                )
        finally:
            legacy_patch.stop()
            legacy_dir.cleanup()

    def test_experience_worker_persists_and_reports_store_failures(self):
        class Store:
            def __init__(self):
                self.items = []

            def record(self, **trace):
                self.items.append(trace)

        store = Store()
        worker = ExperienceWorker(store)
        worker.submit({"status": "success"})
        worker.wait_until_idle()
        worker.close()
        self.assertEqual(store.items, [{"status": "success"}])

    def test_learning_candidates_require_repeated_verified_success(self):
        store = ExperienceStore()
        learning = LearningEngine()
        common = {
            "user_message_id": None,
            "assistant_message_id": None,
            "started_at": datetime.now(timezone.utc).isoformat(),
            "ended_at": datetime.now(timezone.utc).isoformat(),
            "duration_ms": 1,
            "response_status": "generated",
            "tool_names": ["search", "open"],
        }
        unknown_id = store.record(
            **common, session_id="unknown", task_outcome="unknown"
        )
        failed_unknown_id = store.record(
            **{**common, "response_status": "failed"},
            session_id="failed-unknown",
            task_outcome="unknown",
        )
        store.record(
            **common, session_id="one", task_outcome="succeeded",
            outcome_evidence={"source": "test_signal", "verified": True},
        )
        self.assertEqual(learning.analyze(), [])

        success_ids = []
        for session in ("two", "three"):
            success_ids.append(store.record(
                **common, session_id=session, task_outcome="succeeded",
                outcome_evidence={"source": "test_signal", "verified": True},
            ))
        candidate, = learning.analyze()
        self.assertEqual(candidate["confidence"], 1.0)
        self.assertEqual(len(candidate["supporting_trace_ids"]), 3)
        self.assertTrue(set(success_ids).issubset(candidate["supporting_trace_ids"]))
        self.assertNotIn(unknown_id, candidate["supporting_trace_ids"])
        self.assertNotIn(failed_unknown_id, candidate["supporting_trace_ids"])
        self.assertTrue(candidate["created_at"])
        self.assertTrue(candidate["updated_at"])

        # Re-analysis is idempotent and cannot inflate confidence or evidence.
        replay, = learning.analyze()
        self.assertEqual(replay["confidence"], candidate["confidence"])
        self.assertEqual(replay["supporting_trace_ids"], candidate["supporting_trace_ids"])

    def test_learning_links_failures_as_contradictions_and_review_is_explicit(self):
        store = ExperienceStore()
        learning = LearningEngine()
        common = {
            "user_message_id": None,
            "assistant_message_id": None,
            "started_at": datetime.now(timezone.utc).isoformat(),
            "ended_at": datetime.now(timezone.utc).isoformat(),
            "duration_ms": 1,
            "response_status": "generated",
            "tool_names": ["search"],
        }
        success_ids = [store.record(
            **common, session_id=f"ok-{index}", task_outcome="succeeded",
            outcome_evidence={"source": "explicit_check", "verified": True},
        ) for index in range(3)]
        failure_id = store.record(
            **common, session_id="failed", task_outcome="failed",
            outcome_evidence={"source": "explicit_check", "verified": True},
        )
        candidate, = learning.analyze()
        self.assertEqual(candidate["confidence"], 0.75)
        self.assertEqual(candidate["supporting_trace_ids"], success_ids)
        self.assertEqual(candidate["contradictory_trace_ids"], [failure_id])
        rejected = learning.review(candidate["id"], "rejected")
        self.assertEqual(rejected["status"], "rejected")
        self.assertEqual(learning.list_candidates("candidate"), [])
        with self.assertRaisesRegex(ValueError, "already reviewed"):
            learning.review(candidate["id"], "accepted")

    def test_repeated_verified_failures_create_reviewable_failure_pattern(self):
        store = ExperienceStore()
        learning = LearningEngine()
        common = {
            "user_message_id": None, "assistant_message_id": None,
            "started_at": datetime.now(timezone.utc).isoformat(),
            "ended_at": datetime.now(timezone.utc).isoformat(), "duration_ms": 1,
            "response_status": "failed", "tool_names": ["inspect"],
            "task_outcome": "failed",
            "outcome_evidence": {"source": "independent_check", "verified": True},
        }
        failures = [store.record(**common, session_id=f"failed-{index}") for index in range(2)]
        candidate, = learning.analyze()
        self.assertEqual(candidate["candidate_type"], "repeated_failure_pattern")
        self.assertEqual(candidate["confidence"], 1.0)
        self.assertEqual(candidate["supporting_trace_ids"], failures)

    def test_reanalysis_preserves_reviewed_candidate_status(self):
        store = ExperienceStore()
        learning = LearningEngine()
        common = {
            "user_message_id": None,
            "assistant_message_id": None,
            "started_at": datetime.now(timezone.utc).isoformat(),
            "ended_at": datetime.now(timezone.utc).isoformat(),
            "duration_ms": 1,
            "response_status": "failed",
            "task_outcome": "succeeded",
            "tool_names": ["inspect"],
            "outcome_evidence": {"source": "verified_postcondition", "verified": True},
        }
        store.record(**common, session_id="one")
        store.record(**common, session_id="two")
        candidate, = learning.analyze()
        accepted = learning.review(candidate["id"], "accepted")
        again, = learning.analyze()
        self.assertEqual(again["status"], "accepted")
        self.assertEqual(again["confidence"], accepted["confidence"])


if __name__ == "__main__":
    unittest.main()
