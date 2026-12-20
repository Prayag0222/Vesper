from pathlib import Path
import sys
import threading
import unittest
from unittest.mock import MagicMock

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.memory.workers.worker_manager import BackgroundMemoryWorker


class ExperienceShutdownSafetyTests(unittest.TestCase):
    def test_background_memory_worker_close_logs_and_survives_experience_worker_error(self):
        worker = object.__new__(BackgroundMemoryWorker)
        worker.stop_event = MagicMock()
        worker.shutdown_event = threading.Event()
        worker._stop_signals_sent = False
        worker.submission_lock = threading.Lock()
        worker.error_lock = threading.Lock()
        worker.closed = False
        worker.persistence_queue = MagicMock()
        worker.extraction_queue = MagicMock()
        worker.maintenance_worker = None
        worker.persistence_thread = MagicMock()
        worker.persistence_thread.is_alive.return_value = False
        worker.extraction_thread = MagicMock()
        worker.extraction_thread.is_alive.return_value = False
        worker.maintenance_thread = None
        worker.persistence_errors = []
        worker.extraction_errors = []
        worker.maintenance_errors = []
        worker.experience_worker = MagicMock()
        worker.experience_worker.close.side_effect = ValueError(
            "A non-unknown task outcome requires a source and verified=true"
        )

        with self.assertLogs("app.memory.workers.worker_manager", level="ERROR") as cm:
            worker.close(timeout=1.0)

        self.assertTrue(any("Experience worker closed with historical error" in m for m in cm.output))


if __name__ == "__main__":
    unittest.main()
