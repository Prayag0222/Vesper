import logging

from app.memory.structured_store import (
    upsert_structured_memory,
    load_structured_memories,
    load_structured_memory_history,
    load_structured_memory_relations,
    consolidate_structured_memories,
    find_related_structured_memories,
    resolve_structured_memory_conflict,
    update_structured_memory,
    delete_structured_memory,
    find_structured_memory,
)
from app.memory.structured_vectors import (
    content_hash,
    delete_structured_embedding,
    embedding_text,
    load_structured_hashes,
    save_structured_embedding,
)


logger = logging.getLogger(__name__)


VALID_MEMORY_TYPES = {
    "fact",
    "preference",
    "project",
    "person",
    "goal",
    "habit",
}


class StructuredMemoryService:
    """Structured memory persistence with optional semantic indexing.

    An embedding service can be supplied so every write also maintains a
    vector used by semantic retrieval. Embedding failures never block the
    structured write: a memory that is saved without a vector is still found
    by lexical retrieval, exactly as before vectors existed.
    """

    def __init__(self, embedding_service=None):
        self.embedding_service = embedding_service

    def _index_embedding(self, memory_id, memory_type, key, value):
        if self.embedding_service is None or memory_id is None:
            return

        try:
            vector = self.embedding_service.encode(
                embedding_text(memory_type, key, value)
            )
            save_structured_embedding(
                memory_id,
                vector,
                content_hash(memory_type, key, value),
            )
        except Exception:
            logger.warning(
                "[MEMORY] Structured memory saved without an embedding | id=%s",
                memory_id,
                exc_info=True,
            )

    def remember(
        self,
        memory_type: str,
        key: str,
        value: str,
        *,
        confidence=None,
        importance=0.5,
        source_message_id=None,
        valid_from=None,
        valid_to=None,
        session_id=None,
    ):

        if not all(
            isinstance(item, str)
            for item in (memory_type, key, value)
        ):
            raise ValueError(
                "Memory fields must be strings."
            )

        memory_type = memory_type.strip().lower()
        key = key.strip()
        value = value.strip()

        if memory_type not in VALID_MEMORY_TYPES:
            raise ValueError(
                f"Unsupported memory type: {memory_type}"
            )

        if not key or not value:
            raise ValueError(
                "Memory key and value are required."
            )

        memory_id = upsert_structured_memory(
            memory_type,
            key,
            value,
            confidence=confidence,
            importance=importance,
            source_message_id=source_message_id,
            valid_from=valid_from,
            valid_to=valid_to,
            session_id=session_id,
        )

        self._index_embedding(memory_id, memory_type, key, value)

        return memory_id

    def get_all(self, *, include_history=False):
        return load_structured_memories(include_history=include_history)

    def update(
        self,
        memory_id: int,
        value: str,
    ):
        updated = update_structured_memory(
            memory_id,
            value,
        )
        if updated:
            current = self._current_by_id(memory_id)
            if current is not None:
                self._index_embedding(
                    current["id"],
                    current["type"],
                    current["key"],
                    current["value"],
                )
        return updated

    def _current_by_id(self, memory_id):
        for memory in self.get_all(include_history=False):
            if memory["id"] == memory_id:
                return memory
        # An update retires the old row and inserts a successor.
        history = load_structured_memories(include_history=True)
        for memory in reversed(history):
            if memory["id"] == memory_id:
                return memory
        return None

    def forget(
        self,
        memory_id: int,
    ):
        forgotten = delete_structured_memory(
            memory_id,
        )
        if forgotten:
            try:
                delete_structured_embedding(memory_id)
            except Exception:
                logger.warning(
                    "[MEMORY] Could not delete structured embedding | id=%s",
                    memory_id,
                    exc_info=True,
                )
        return forgotten

    def find(
        self,
        memory_type: str,
        key: str,
        session_id=None,
    ):
        return find_structured_memory(
            memory_type,
            key,
            session_id=session_id,
        )

    def consume(
        self,
        memory_type: str,
        key: str,
        session_id=None,
    ):
        """Mark a structured memory as consumed (for one-shot instructions)."""
        from app.memory.structured_store import consume_structured_memory
        return consume_structured_memory(
            memory_type,
            key,
            session_id=session_id,
        )

    def get_history(self, memory_type: str, key: str):
        return load_structured_memory_history(memory_type, key)

    def consolidate(self, memory_keys=None):
        return consolidate_structured_memories(memory_keys=memory_keys)

    def find_related(self, memory_id: int, limit: int = 10):
        return find_related_structured_memories(memory_id, limit=limit)

    def get_relations(self, memory_id: int):
        return load_structured_memory_relations(memory_id)

    def resolve_conflict(self, memory_type: str, key: str, memory_id: int):
        return resolve_structured_memory_conflict(
            memory_type,
            key,
            memory_id,
        )

    def get(
        self,
        memory_type: str,
        key: str,
    ):
        return self.find(
            memory_type,
            key,
        )

    def backfill_embeddings(self, limit: int = 5000):
        """Embed existing structured rows that predate the vector index.

        Safe to call repeatedly: rows whose text is unchanged are skipped by
        the content hash in `save_structured_embedding`.
        """
        if self.embedding_service is None:
            return {"embedded": 0, "failed": 0, "total": 0}

        embedded = 0
        failed = 0
        skipped = 0
        rows = self.get_all(include_history=True)[:limit]
        try:
            existing = load_structured_hashes()
        except Exception:
            logger.warning(
                "[MEMORY] Could not read structured embedding hashes",
                exc_info=True,
            )
            existing = {}

        for memory in rows:
            digest = content_hash(memory["type"], memory["key"], memory["value"])
            if existing.get(memory["id"]) == digest:
                skipped += 1
                continue
            try:
                vector = self.embedding_service.encode(
                    embedding_text(memory["type"], memory["key"], memory["value"])
                )
                save_structured_embedding(
                    memory["id"],
                    vector,
                    digest,
                )
                embedded += 1
            except Exception:
                failed += 1
                logger.warning(
                    "[MEMORY] Backfill embedding failed | id=%s",
                    memory["id"],
                    exc_info=True,
                )

        result = {
            "embedded": embedded,
            "failed": failed,
            "skipped": skipped,
            "total": len(rows),
        }
        logger.info(
            "[MEMORY] Structured embedding backfill | embedded=%d failed=%d "
            "skipped=%d total=%d",
            embedded,
            failed,
            skipped,
            len(rows),
        )
        return result