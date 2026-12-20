import threading
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from app.conversation.service import ConversationService
from app.core.assistant import EdithAssistant
from app.llm.client import OllamaClient
from app.memory.database import get_connection, initialize_database
from app.memory.workers.worker_manager import BackgroundMemoryWorker


class _Vector:
    def tolist(self):
        return [0.0, 1.0]


class _Embeddings:
    def encode(self, text):
        return _Vector()


class _MemoryService:
    def __init__(self):
        self.embedding_service = _Embeddings()
        self.sync_writes = []

    def store_message(self, session_id, role, content):
        self.sync_writes.append((session_id, role, content))
        with get_connection() as connection:
            cursor = connection.execute(
                "INSERT INTO messages(session_id, role, content) VALUES (?, ?, ?)",
                (session_id, role, content),
            )
            return cursor.lastrowid

    def get_context(self, text):
        return "memory context"


class _MemoryManager:
    def __init__(self):
        self.messages = []
        self.source_message_ids = []

    def process_message(self, message, source_message_id=None):
        self.messages.append(message)
        self.source_message_ids.append(source_message_id)
        return []


class _LLM:
    def generate_stream(self, messages, memory_context=""):
        yield "Reply."


class BackgroundMemoryWorkerTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.path_patch = patch(
            "app.memory.database.DATABASE_PATH",
            Path(self.temp_dir.name) / "worker.db",
        )
        self.path_patch.start()
        initialize_database()

    def tearDown(self):
        self.path_patch.stop()
        self.temp_dir.cleanup()

    def test_synchronous_fallback_and_conversation_trimming_remain(self):
        memory = _MemoryService()
        manager = _MemoryManager()
        conversation = ConversationService(memory)

        for index in range(conversation.max_messages + 1):
            conversation.add_assistant_message(str(index))

        conversation.process_user_memory("remember me", manager)

        self.assertEqual(len(conversation.get_messages()), 20)
        self.assertEqual(len(memory.sync_writes), 21)
        self.assertEqual(manager.messages, ["remember me"])

    def test_assistant_routes_messages_and_extraction_to_worker(self):
        memory = _MemoryService()
        manager = _MemoryManager()
        worker = BackgroundMemoryWorker(memory, manager)
        conversation = ConversationService(memory, worker)

        try:
            response = EdithAssistant().respond(
                conversation,
                _LLM(),
                manager,
                "Remember this.",
            )
            worker.wait_until_idle()
        finally:
            worker.close()

        self.assertEqual(response, "Reply.")
        self.assertEqual(len(memory.sync_writes), 2)
        self.assertEqual(
            [write[1] for write in memory.sync_writes],
            ["user", "assistant"],
        )
        self.assertEqual(manager.messages, ["Remember this."])
        self.assertEqual(manager.source_message_ids, [1])

    def test_foreground_streams_share_worker_request_lock(self):
        class Vesper:
            def get_identity(self):
                return {
                    "name": "VESPER",
                    "creator": "Prayag",
                    "administrator": "Prayag",
                }

            def get_self_description(self):
                return "assistant"

        client = OllamaClient(Vesper())
        worker = BackgroundMemoryWorker(object(), object(), client)
        self.assertIs(
            worker.extraction_worker.llm_lock,
            client.request_lock,
        )
        worker.close()

        active = 0
        maximum_active = 0
        active_lock = threading.Lock()
        start = threading.Barrier(3)

        def fake_stream(messages, memory_context="", environment_context="", **kwargs):
            nonlocal active, maximum_active
            with active_lock:
                active += 1
                maximum_active = max(maximum_active, active)
            time.sleep(0.05)
            yield "ok"
            with active_lock:
                active -= 1

        client._generate_stream = fake_stream

        def generate():
            start.wait()
            self.assertEqual("".join(client.generate_stream([])), "ok")

        threads = [threading.Thread(target=generate) for _ in range(2)]
        for thread in threads:
            thread.start()

        start.wait()

        for thread in threads:
            thread.join()

        self.assertEqual(maximum_active, 1)


if __name__ == "__main__":
    unittest.main()
