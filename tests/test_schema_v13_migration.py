"""Schema v12 -> current migration must be additive and preserve memory records.

The vectors-table change adds the optional ``structured_memory_vectors`` table
used for semantic structured retrieval. This test builds a database, seeds
messages, structured memories, evidence, and relations, then rolls it back to
a version-12 shape (no vectors table, ``user_version = 12``) and re-initializes.
It asserts the upgrade creates the vectors table and leaves every pre-existing
memory record byte-for-byte intact, with no fabricated embeddings.
"""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app.memory.database import SCHEMA_VERSION, get_connection, initialize_database
from app.memory.message_store import save_message
from app.memory.structured_store import (
    save_structured_memory,
    upsert_structured_memory,
)
from app.memory.structured_vectors import load_structured_embeddings


class SchemaV13MigrationTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.database_path = Path(self.temp_dir.name) / "memory.db"
        self.database_path_patch = patch(
            "app.memory.database.DATABASE_PATH",
            self.database_path,
        )
        self.database_path_patch.start()

    def tearDown(self):
        self.database_path_patch.stop()
        self.temp_dir.cleanup()

    def test_v13_upgrade_creates_vectors_table_and_preserves_records(self):
        # Seed a populated database using the current (v13) code path.
        message_id = save_message("s", "user", "I keep my telescope in the blue cabinet.")
        memory_id = upsert_structured_memory(
            "fact",
            "telescope_case_location",
            "Blue cabinet",
            confidence=0.9,
            importance=0.8,
            source_message_id=message_id,
            valid_from="2024-01-01",
        )
        # A same-key update creates a historical version + a superseded_by link.
        successor_id = upsert_structured_memory(
            "fact",
            "telescope_case_location",
            "Red cabinet",
            valid_from="2025-06-01",
        )
        # A second, unrelated current record.
        other_id = save_structured_memory("preference", "response_style", "Concise")

        with get_connection() as connection:
            evidence_before = connection.execute(
                "SELECT memory_id, source_message_id, evidence_kind FROM structured_memory_evidence"
            ).fetchall()
            relations_before = connection.execute(
                "SELECT source_memory_id, target_memory_id, relation_type FROM structured_memory_relations"
            ).fetchall()
            memories_before = connection.execute(
                "SELECT id, type, key, value, status FROM structured_memories ORDER BY id"
            ).fetchall()

            # Roll the database back to a genuine v12 shape: drop the vectors
            # table/index and mark the schema as version 12.
            connection.execute("DROP TABLE IF EXISTS structured_memory_vectors")
            connection.execute("DROP INDEX IF EXISTS idx_structured_memory_vectors_hash")
            connection.execute("PRAGMA user_version = 12")
            connection.commit()
            self.assertEqual(
                connection.execute("PRAGMA user_version").fetchone()[0], 12
            )
            self.assertIsNone(
                connection.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name='structured_memory_vectors'"
                ).fetchone()
            )

        # Re-run the additive migration.
        initialize_database()

        with get_connection() as connection:
            # Version advanced to the current schema version.
            self.assertEqual(
                connection.execute("PRAGMA user_version").fetchone()[0],
                SCHEMA_VERSION,
            )
            self.assertEqual(SCHEMA_VERSION, 16)

            # The vectors table now exists and is empty (no fabricated vectors).
            self.assertIsNotNone(
                connection.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name='structured_memory_vectors'"
                ).fetchone()
            )
            self.assertEqual(
                connection.execute(
                    "SELECT COUNT(*) FROM structured_memory_vectors"
                ).fetchone()[0],
                0,
            )

            # Every pre-existing memory record is preserved, unchanged.
            memories_after = connection.execute(
                "SELECT id, type, key, value, status FROM structured_memories ORDER BY id"
            ).fetchall()
            self.assertEqual(
                [tuple(row) for row in memories_after],
                [tuple(row) for row in memories_before],
            )

            # Evidence and relation rows are preserved.
            self.assertEqual(
                [
                    tuple(row)
                    for row in connection.execute(
                        "SELECT memory_id, source_message_id, evidence_kind FROM structured_memory_evidence"
                    ).fetchall()
                ],
                [tuple(row) for row in evidence_before],
            )
            self.assertEqual(
                [
                    tuple(row)
                    for row in connection.execute(
                        "SELECT source_memory_id, target_memory_id, relation_type FROM structured_memory_relations"
                    ).fetchall()
                ],
                [tuple(row) for row in relations_before],
            )

            # The seeded ids are still present and current/historical as expected.
            self.assertIn(memory_id, {row["id"] for row in memories_after})
            self.assertIn(successor_id, {row["id"] for row in memories_after})
            self.assertIn(other_id, {row["id"] for row in memories_after})

        # No embeddings were invented for the migrated records.
        self.assertEqual(load_structured_embeddings(), {})

    def test_backfill_after_upgrade_embeds_without_altering_memories(self):
        upsert_structured_memory(
            "preference", "response_style", "Concise technical answers"
        )
        with get_connection() as connection:
            connection.execute("DROP TABLE IF EXISTS structured_memory_vectors")
            connection.execute("PRAGMA user_version = 12")
            connection.commit()

        initialize_database()

        from app.memory.structured_service import StructuredMemoryService

        class _StubEmbeddings:
            def encode(self, text):
                return [float(len(text) % 7 + 1), 1.0, 0.0]

        service = StructuredMemoryService(embedding_service=_StubEmbeddings())
        result = service.backfill_embeddings()
        self.assertEqual(result["embedded"], 1)
        self.assertEqual(result["failed"], 0)

        # The memory value itself is unchanged after backfill.
        found = service.find("preference", "response_style")
        self.assertEqual(found["value"], "Concise technical answers")
        self.assertEqual(len(load_structured_embeddings()), 1)


if __name__ == "__main__":
    unittest.main()
