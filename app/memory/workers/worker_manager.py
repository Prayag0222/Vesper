import logging
import queue
import threading
import time

from app.memory.workers.persistence_worker import PersistenceWorker
from app.memory.workers.extraction_worker import ExtractionWorker
from app.memory.workers.maintenance_worker import MemoryMaintenanceWorker
from app.experience.store import ExperienceStore
from app.experience.worker import ExperienceWorker

logger = logging.getLogger(__name__)


class BackgroundMemoryWorker:

    def __init__(self, memory_service, memory_manager, llm=None):

        self.persistence_queue = queue.Queue()
        self.extraction_queue = queue.Queue()
        self.maintenance_queue = queue.Queue(maxsize=100)

        self.shutdown_event = threading.Event()
        self.submission_lock = threading.Lock()
        self.error_lock = threading.Lock()

        self.persistence_errors = []
        self.extraction_errors = []
        self.maintenance_errors = []
        self.experience_worker = ExperienceWorker(ExperienceStore())

        self._stop_signals_sent = False

        # Workers delegate actual operations to existing services.
        self.persistence_worker = PersistenceWorker(
            memory_service
        )

        structured_memory = getattr(memory_manager, "structured_memory", None)
        self.maintenance_worker = (
            MemoryMaintenanceWorker(structured_memory)
            if structured_memory is not None
            else None
        )

        self.extraction_worker = ExtractionWorker(
            memory_manager,
            llm,
            maintenance_submitter=self._schedule_maintenance,
        )

        # Independent worker threads.
        self.persistence_thread = threading.Thread(
            target=self.persistence_worker.run,
            args=(
                self.persistence_queue,
                self._record_persistence_error,
            ),
            name="EDITH-Persistence-Worker",
            daemon=False,
        )

        self.extraction_thread = threading.Thread(
            target=self.extraction_worker.run,
            args=(
                self.extraction_queue,
                self._record_extraction_error,
            ),
            name="EDITH-Extraction-Worker",
            daemon=False,
        )

        self.maintenance_thread = None
        if self.maintenance_worker is not None:
            self.maintenance_thread = threading.Thread(
                target=self.maintenance_worker.run,
                args=(self.maintenance_queue, self._record_maintenance_error),
                name="EDITH-Memory-Maintenance-Worker",
                daemon=False,
            )

        self.persistence_thread.start()
        self.extraction_thread.start()
        if self.maintenance_thread is not None:
            self.maintenance_thread.start()

    # ================================================
    # ERROR MANAGEMENT
    # ================================================

    def _record_error(self, error_list, task, error):

        with self.error_lock:
            error_list.append({
                "task": task,
                "error": error,
            })

        task_kind = (
            task.get("kind")
            or task.get("role")
            or ("extraction" if "message" in task else "message")
            if isinstance(task, dict)
            else "extraction"
        )

        logger.error(
            "[MEMORY] Background task failed | kind=%s",
            task_kind,
            exc_info=(
                type(error),
                error,
                error.__traceback__,
            ),
        )

    def _record_persistence_error(self, task, error):
        self._record_error(
            self.persistence_errors,
            task,
            error,
        )

    def _record_extraction_error(self, task, error):
        self._record_error(
            self.extraction_errors,
            task,
            error,
        )

    def _record_maintenance_error(self, task, error):
        self._record_error(
            self.maintenance_errors,
            task,
            error,
        )

    def _schedule_maintenance(self, memory_keys):
        if self.maintenance_worker is None or not memory_keys:
            return
        task = {
            "kind": "maintenance",
            "memory_keys": list(dict.fromkeys(memory_keys)),
        }
        try:
            self.maintenance_queue.put_nowait(task)
        except queue.Full:
            logger.warning(
                "[MEMORY] Consolidation queue is full; this pass was skipped"
            )

    def _raise_errors(self, error_list, worker_name):

        with self.error_lock:
            errors = list(error_list)
            error_list.clear()

        if not errors:
            return

        # Log all errors before raising the first one to avoid masking.
        for item in errors:
            task = item.get("task")
            error = item.get("error")
            logger.error(
                "[MEMORY] %s historical failure | task=%s | error=%s",
                worker_name,
                task,
                error,
            )

        details = [
            str(item["error"])
            for item in errors
        ]

        raise RuntimeError(
            f"{worker_name} encountered "
            f"{len(errors)} failure(s): "
            + " | ".join(details)
        ) from errors[0]["error"]

    # ================================================
    # TASK SUBMISSION
    # ================================================

    def _ensure_running(self):

        if self.shutdown_event.is_set():
            raise RuntimeError(
                "Memory worker is shutting down"
            )

    def submit_message(self, session_id, role, content):

        if role not in {"user", "assistant"}:
            raise ValueError(
                f"Unsupported message role: {role}"
            )

        if not content or not content.strip():
            raise ValueError(
                "Cannot submit an empty message"
            )

        with self.submission_lock:

            self._ensure_running()

            receipt = {
                "event": threading.Event(),
                "message_id": None,
                "error": None,
            }
            self.persistence_queue.put({
                "session_id": session_id,
                "role": role,
                "content": content,
                "receipt": receipt,
            })
            return receipt

    def submit_extraction(self, user_message, source_reference=None):

        if not user_message or not user_message.strip():
            return

        with self.submission_lock:

            self._ensure_running()

            self.extraction_queue.put({
                "message": user_message,
                "queued_at": time.monotonic(),
                "source_reference": source_reference,
            })

    def submit_maintenance(self, memory_keys=None):
        if self.maintenance_worker is None:
            raise RuntimeError("Structured memory maintenance is unavailable")
        with self.submission_lock:
            self._ensure_running()
            try:
                self.maintenance_queue.put_nowait({
                    "kind": "maintenance",
                    "memory_keys": memory_keys,
                })
            except queue.Full as error:
                raise RuntimeError(
                    "Memory maintenance queue is full"
                ) from error

    def submit_experience(self, trace):
        with self.submission_lock:
            self._ensure_running()
            self.experience_worker.submit(trace)

    # ================================================
    # WAIT OPERATIONS
    # ================================================

    def wait_for_persistence(self):

        self.persistence_queue.join()

        self._raise_errors(
            self.persistence_errors,
            "Persistence worker",
        )

    def wait_for_extraction(self):

        self.extraction_queue.join()

        self._raise_errors(
            self.extraction_errors,
            "Extraction worker",
        )

    def wait_until_idle(self):

        self.persistence_queue.join()
        self.extraction_queue.join()
        if self.maintenance_worker is not None:
            self.maintenance_queue.join()
        self.experience_worker.wait_until_idle()

        self._raise_errors(
            self.persistence_errors,
            "Persistence worker",
        )

        self._raise_errors(
            self.extraction_errors,
            "Extraction worker",
        )

        self._raise_errors(
            self.maintenance_errors,
            "Memory maintenance worker",
        )

    # ================================================
    # STATUS
    # ================================================

    def get_status(self):

        return {
            "persistence_pending": self.persistence_queue.qsize(),
            "extraction_pending": self.extraction_queue.qsize(),
            "maintenance_pending": self.maintenance_queue.qsize(),
            "persistence_running": self.persistence_thread.is_alive(),
            "extraction_running": self.extraction_thread.is_alive(),
            "maintenance_running": (
                self.maintenance_thread is not None
                and self.maintenance_thread.is_alive()
            ),
            "experience_pending": self.experience_worker.tasks.qsize(),
            "experience_running": self.experience_worker.thread.is_alive(),
            "shutting_down": self.shutdown_event.is_set(),
        }

    # ================================================
    # SHUTDOWN
    # ================================================

    def close(self, timeout=30):

        with self.submission_lock:

            self.shutdown_event.set()

            if not self._stop_signals_sent:

                self._stop_signals_sent = True

                should_send_signals = True

            else:
                should_send_signals = False

        if should_send_signals:

            self.persistence_queue.join()
            self.extraction_queue.join()
            if self.maintenance_worker is not None:
                self.maintenance_queue.join()

            self.persistence_queue.put(None)
            self.extraction_queue.put(None)
            if self.maintenance_worker is not None:
                self.maintenance_queue.put(None)

        self.persistence_thread.join(timeout)
        self.extraction_thread.join(timeout)
        if self.maintenance_thread is not None:
            self.maintenance_thread.join(timeout)

        try:
            self.experience_worker.close(timeout)
        except Exception as exc:
            logger.error(
                "Experience worker closed with historical error (non-fatal): %s",
                exc,
            )

        if self.persistence_thread.is_alive():
            raise TimeoutError(
                "Persistence worker did not stop"
            )

        if self.extraction_thread.is_alive():
            raise TimeoutError(
                "Extraction worker did not stop"
            )

        if (
            self.maintenance_thread is not None
            and self.maintenance_thread.is_alive()
        ):
            raise TimeoutError("Memory maintenance worker did not stop")

        # Historical task errors are logged, not allowed to fail a clean shutdown.
        for error_list, worker_name in (
            (self.persistence_errors, "Persistence worker"),
            (self.extraction_errors, "Extraction worker"),
            (self.maintenance_errors, "Memory maintenance worker"),
        ):
            try:
                self._raise_errors(error_list, worker_name)
            except RuntimeError as error:
                logger.warning(
                    "[MEMORY] %s reported errors during shutdown: %s",
                    worker_name,
                    error,
                )
