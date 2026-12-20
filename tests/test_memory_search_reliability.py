import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app.memory.database import SCHEMA_VERSION, get_connection
from app.memory.message_store import load_message, save_message
from app.memory.search import search_memory
from app.memory.service import (
    MAX_MEMORY_CONTEXT_TOKENS,
    MemoryService,
    _estimated_tokens,
    _fit_context_budget,
)
from app.memory.structured_service import StructuredMemoryService
from app.memory.vector_store import save_embedding


class MemorySearchReliabilityTests(unittest.TestCase):
    def test_unindexed_message_is_included_with_vector_matches(self):
        vector_match = {
            "message_id": 10,
            "score": 0.72,
            "similarity": 0.8,
            "lexical_score": 0.57,
            "role": "user",
            "content": "The widget guide is in the project notes.",
            "created_at": "2026-12-10 10:00:00",
            "session_id": "s1",
            "is_match": True,
        }
        unindexed_message = {
            "id": 11,
            "role": "user",
            "content": "I stored the rare widget in the blue cabinet.",
            "created_at": "2026-12-10 10:01:00",
            "session_id": "s1",
        }

        class Embeddings:
            def encode(self, _text):
                return [1.0, 0.0]

        with (
            patch(
                "app.memory.search.search_similar_memories",
                return_value=[vector_match],
            ),
            patch(
                "app.memory.search.load_unindexed_messages",
                return_value=[unindexed_message],
            ) as load_unindexed,
            patch("app.memory.search.search_messages_fts", return_value=[]),
        ):
            results = search_memory(
                "Where is the rare widget?",
                Embeddings(),
                top_k=5,
            )

        self.assertEqual(
            {item["message_id"] for item in results},
            {10, 11},
        )
        self.assertTrue(
            next(item for item in results if item["message_id"] == 11)["is_match"]
        )
        load_unindexed.assert_called_once_with(limit=1000)


class MemoryDurabilityTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database_path = Path(self.temp_dir.name) / "memory.db"
        self.database_path_patch = patch(
            "app.memory.database.DATABASE_PATH",
            self.database_path,
        )
        self.database_path_patch.start()

    def tearDown(self):
        self.database_path_patch.stop()
        self.temp_dir.cleanup()

    def test_failed_embedding_does_not_hide_saved_message(self):
        service = MemoryService.__new__(MemoryService)

        class BrokenEmbeddings:
            def encode(self, _text):
                raise RuntimeError("embedding model unavailable")

        service.embedding_service = BrokenEmbeddings()
        with self.assertLogs("app.memory.service", level="ERROR"):
            unindexed_id = service.store_message(
                "session-1",
                "user",
                "My red notebook is in the top drawer.",
            )

        self.assertEqual(load_message(unindexed_id)["content"],
                         "My red notebook is in the top drawer.")

        indexed_id = save_message(
            "session-1",
            "user",
            "The engineering archive contains reference material.",
        )
        save_embedding(indexed_id, [1.0, 0.0])

        class QueryEmbeddings:
            def encode(self, _text):
                return [1.0, 0.0]

        results = search_memory(
            "Where is my red notebook?",
            QueryEmbeddings(),
            top_k=5,
        )

        self.assertIn(unindexed_id, {item["message_id"] for item in results})

    def test_structured_memory_and_vector_foreign_key_survive_reopen(self):
        source_message_id = save_message(
            "session-2",
            "user",
            "My preferred editor is Visual Studio Code.",
        )
        structured = StructuredMemoryService()
        first_id = structured.remember(
            "preference",
            "preferred_editor",
            "Visual Studio Code",
            confidence=0.96,
            importance=0.8,
            source_message_id=source_message_id,
            valid_from="2026-12-01",
        )
        current_id = structured.remember(
            "preference",
            "preferred_editor",
            "VS Code",
            confidence=0.9,
            importance=0.9,
            source_message_id=source_message_id,
        )
        duplicate_id = structured.remember(
            "preference",
            "preferred_editor",
            "  vs   code ",
            confidence=0.95,
            importance=0.95,
            source_message_id=source_message_id,
        )
        message_id = save_message(
            "session-2",
            "user",
            "I use a local editor.",
        )
        save_embedding(message_id, [0.5, 0.5])

        reopened = StructuredMemoryService().find(
            "preference",
            "preferred_editor",
        )
        self.assertEqual(current_id, duplicate_id)
        self.assertNotEqual(first_id, current_id)
        self.assertEqual(reopened["id"], current_id)
        self.assertEqual(reopened["value"], "VS Code")
        self.assertEqual(reopened["confidence"], 0.95)
        self.assertEqual(reopened["importance"], 0.95)
        self.assertEqual(reopened["source_message_id"], source_message_id)
        history = StructuredMemoryService().get_history(
            "preference",
            "preferred_editor",
        )
        self.assertEqual(
            [(row["value"], row["status"]) for row in history],
            [
                ("Visual Studio Code", "historical"),
                ("VS Code", "current"),
            ],
        )
        self.assertEqual(history[0]["source_message_id"], source_message_id)
        self.assertIsNone(history[0]["valid_to"])

        connection = get_connection()
        try:
            connection.execute("DELETE FROM messages WHERE id = ?", (message_id,))
            connection.commit()
            remaining_vectors = connection.execute(
                "SELECT COUNT(*) FROM memory_vectors WHERE message_id = ?",
                (message_id,),
            ).fetchone()[0]
            integrity = connection.execute("PRAGMA integrity_check").fetchone()[0]
        finally:
            connection.close()

        self.assertEqual(remaining_vectors, 0)
        self.assertEqual(integrity, "ok")

    def test_schema_v1_migration_preserves_existing_structured_fact(self):
        connection = sqlite3.connect(self.database_path)
        connection.executescript(
            """
            CREATE TABLE messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE memory_vectors (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                message_id INTEGER NOT NULL,
                embedding TEXT NOT NULL
            );
            CREATE TABLE structured_memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                type TEXT NOT NULL,
                key TEXT NOT NULL,
                value TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            INSERT INTO structured_memories (type, key, value)
            VALUES ('preference', 'preferred_language', 'English');
            PRAGMA user_version = 1;
            """
        )
        connection.commit()
        connection.close()

        migrated = StructuredMemoryService().find(
            "preference",
            "preferred_language",
        )
        self.assertEqual(migrated["value"], "English")
        self.assertEqual(migrated["status"], "current")
        self.assertEqual(migrated["importance"], 0.5)
        self.assertIsNone(migrated["confidence"])
        self.assertIsNone(migrated["source_message_id"])

        connection = get_connection()
        try:
            self.assertEqual(
                connection.execute("PRAGMA user_version").fetchone()[0],
                SCHEMA_VERSION,
            )
        finally:
            connection.close()

    def test_fts_index_tracks_insert_update_and_delete(self):
        first_id = save_message(
            "fts-session", "user", "rare quasar cabinet location"
        )
        from app.memory.message_store import search_messages_fts
        self.assertEqual(
            [row["id"] for row in search_messages_fts({"quasar"})],
            [first_id],
        )

        connection = get_connection()
        try:
            connection.execute(
                "UPDATE messages SET content = ? WHERE id = ?",
                ("rare nebula cabinet location", first_id),
            )
            connection.commit()
        finally:
            connection.close()

        from app.memory.message_store import search_messages_fts
        self.assertEqual(search_messages_fts({"quasar"}), [])
        self.assertEqual(
            [row["id"] for row in search_messages_fts({"nebula"})],
            [first_id],
        )

        connection = get_connection()
        try:
            connection.execute("DELETE FROM messages WHERE id = ?", (first_id,))
            connection.commit()
        finally:
            connection.close()
        self.assertEqual(search_messages_fts({"nebula"}), [])

    def test_temporal_structured_retrieval_and_exact_key_priority(self):
        structured = StructuredMemoryService()
        structured.remember(
            "preference", "preferred_editor", "Vim",
            valid_from="2022-01-01", valid_to="2023-06-30",
        )
        structured.remember(
            "preference", "preferred_editor", "VS Code",
            valid_from="2023-07-01",
        )
        structured.remember("fact", "editor_theme", "dark")
        structured.remember(
            "preference", "future_editor", "Nova",
            valid_from="2999-01-01",
        )
        structured.remember(
            "preference", "expired_editor", "Atom",
            valid_from="1900-01-01", valid_to="1900-12-31",
        )

        service = MemoryService.__new__(MemoryService)
        service.structured_memory = structured
        past = service.search_structured_memories(
            "What was my preferred editor previously?"
        )
        editor_records = [row for row in past if row["key"] == "preferred_editor"]
        self.assertEqual(editor_records[0]["value"], "Vim")
        self.assertEqual(editor_records[0]["status"], "historical")

        as_of = service.search_structured_memories(
            "What was my preferred editor as of 2023-05-01?"
        )
        self.assertEqual([row["value"] for row in as_of], ["Vim"])

        current = service.search_structured_memories("preferred editor")
        self.assertEqual(current[0]["value"], "VS Code")
        self.assertNotIn(
            "future_editor",
            {row["key"] for row in service.search_structured_memories("future editor")},
        )
        self.assertNotIn(
            "expired_editor",
            {row["key"] for row in service.search_structured_memories("expired editor")},
        )

    def test_context_budget_keeps_complete_lines_under_estimate(self):
        context = "\n".join(
            ["MEMORY LOOKUP: MATCHES"]
            + [f"[MATCH] entry {index} " + "word " * 70 for index in range(20)]
        )
        bounded = _fit_context_budget(context)
        self.assertLessEqual(len(bounded), 6000)
        self.assertLessEqual(_estimated_tokens(bounded), MAX_MEMORY_CONTEXT_TOKENS)
        self.assertIn("[Memory context shortened", bounded)
        self.assertFalse(bounded.endswith("word"))

    def test_context_budget_preserves_later_match_before_neighbor_context(self):
        context = "\n".join(
            ["MEMORY LOOKUP: MATCHES", "RELEVANT MEMORIES"]
            + [f"[CONTEXT] old neighbor {index} " + "x" * 700 for index in range(10)]
            + ["[MATCH] exact late result " + "y" * 500]
        )
        bounded = _fit_context_budget(context)
        self.assertIn("[MATCH] exact late result", bounded)
        self.assertLessEqual(len(bounded), 6000)
        self.assertLessEqual(_estimated_tokens(bounded), MAX_MEMORY_CONTEXT_TOKENS)


class RetrievalBenchmarkTests(unittest.TestCase):
    """Small fixed retrieval benchmark protects ranking behavior and tie policy."""

    def test_rrf_combines_semantic_and_exact_keyword_rankings(self):
        from app.memory.search import _reciprocal_rank_fusion

        def result(message_id, content, score=0.0):
            return {
                "message_id": message_id,
                "score": score,
                "similarity": score,
                "lexical_score": 0.0,
                "role": "user",
                "content": content,
                "created_at": "2026-12-10 10:00:00",
                "session_id": "benchmark",
                "is_match": True,
            }

        # Query cases represent a paraphrase, a precise identifier, and a
        # lexical exact match. Expected relevant IDs are the union of both
        # retrieval channels; the unrelated item must not displace them.
        cases = [
            (
                [result(1, "A distractor about gardening", .91),
                 result(2, "The blue cabinet stores the rare widget", .72),
                 result(7, "General appliance storage", .68),
                 result(3, "Rare widget inventory notes", .55)],
                [result(2, "The blue cabinet stores the rare widget"),
                 result(8, "Garden cabinet paint color"),
                 result(3, "Rare widget inventory notes"),
                 result(9, "Widget purchasing list")],
                {2, 3},
            ),
            (
                [result(4, "A package configuration discussion", .85),
                 result(5, "Set the NIMBUS_CACHE_PATH variable", .61),
                 result(10, "Python dependency setup", .54),
                 result(6, "Cache cleanup guide", .4)],
                [result(5, "Set the NIMBUS_CACHE_PATH variable"),
                 result(11, "Runtime update note"),
                 result(6, "Cache cleanup guide"),
                 result(12, "Variable naming conventions")],
                {5, 6},
            ),
        ]
        reciprocal_ranks = []
        for semantic, lexical, relevant in cases:
            ranked = _reciprocal_rank_fusion(semantic, lexical, 2)
            ids = [item["message_id"] for item in ranked]
            self.assertTrue(relevant.issubset(set(ids)))
            first_relevant_rank = next(
                rank for rank, item in enumerate(ranked, start=1)
                if item["message_id"] in relevant
            )
            reciprocal_ranks.append(1 / first_relevant_rank)
        self.assertGreaterEqual(sum(reciprocal_ranks) / len(reciprocal_ranks), 0.75)

    def test_semantic_channel_retains_paraphrase_without_keyword_overlap(self):
        import numpy as np
        from app.memory.search import _rank_messages

        messages = [
            {
                "id": 21,
                "session_id": "semantic-benchmark",
                "role": "user",
                "content": "A ceramic cup rests beside the window.",
                "created_at": "2026-12-10 10:00:00",
            },
            {
                "id": 22,
                "session_id": "semantic-benchmark",
                "role": "user",
                "content": "The red mug was on the shelf.",
                "created_at": "2026-12-10 10:01:00",
            },
        ]
        ranked = _rank_messages(
            messages,
            [[0.98, 0.2], [0.2, 0.98]],
            np.asarray([1.0, 0.0]),
            top_k=2,
            min_score=0.5,
            query_terms={"mug"},
        )
        self.assertEqual([item["message_id"] for item in ranked], [21, 22])
        self.assertEqual(ranked[0]["lexical_score"], 0.0)


if __name__ == "__main__":
    unittest.main()
