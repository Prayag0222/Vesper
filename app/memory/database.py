import sqlite3
import threading
from pathlib import Path
from contextlib import contextmanager

from app.core.config import settings


DATABASE_PATH = Path(settings.EDITH_DB_PATH).expanduser()
SCHEMA_VERSION = 16

_INITIALIZATION_LOCK = threading.RLock()
_REQUIRED_TABLES = {
    "messages",
    "memory_vectors",
    "structured_memories",
    "structured_memory_relations",
    "experience_traces",
    "structured_memory_evidence",
    "structured_memory_vectors",
    "user_model_inferences",
    "user_model_inference_evidence",
    "learning_candidates",
    "learning_candidate_evidence",
    "knowledge_sources",
    "knowledge_chunks",
    "knowledge_entities",
    "knowledge_entity_evidence",
    "knowledge_claims",
    "knowledge_claim_evidence",
    "knowledge_memory_links",
    "reasoning_strategy_versions",
    "strategy_evaluations",
    "plans",
    "plan_tasks",
    "plan_task_dependencies",
    "plan_blockers",
    "planning_decisions",
    "planning_decision_options",
    "planning_decision_choices",
    "planning_evidence",
    "plan_proposals",
    "plan_proposal_tasks",
    "plan_proposal_dependencies",
    "planning_evidence_links",
    "plan_task_events",
    "execution_evidence",
    "proactive_policies",
    "capability_proposals",
}
_REQUIRED_INDEXES = {
    "idx_memory_vectors_message_id",
    "idx_messages_session_id",
    "idx_messages_created_at",
    "idx_messages_session_id_id",
    "idx_structured_memories_type_key",
    "idx_structured_memories_normalized_type_key",
    "idx_structured_relations_target",
    "idx_structured_evidence_memory",
    "idx_user_model_inferences_status",
    "idx_user_model_inference_evidence",
    "idx_learning_candidate_evidence_trace",
    "idx_knowledge_chunks_source",
    "idx_knowledge_claims_subject_predicate",
    "idx_knowledge_claim_evidence_claim",
    "idx_knowledge_memory_links_memory",
    "idx_strategy_evaluations_strategy",
    "idx_plan_tasks_plan",
    "idx_planning_decisions_plan",
    "idx_planning_evidence_plan",
    "idx_plan_proposals_status",
    "idx_plan_proposal_tasks_proposal",
    "idx_planning_evidence_links_targets",
    "idx_plan_task_events_task",
    "idx_plan_tasks_execution_key",
    "idx_plan_proposals_approval_message",
}


def _open_connection():
    database_path = Path(DATABASE_PATH).expanduser()
    database_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    connection = sqlite3.connect(
        database_path,
        timeout=5,
    )

    try:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout = 5000")
        connection.execute("PRAGMA foreign_keys = ON")

        journal_mode = connection.execute(
            "PRAGMA journal_mode = WAL"
        ).fetchone()
        if journal_mode is None or journal_mode[0].lower() != "wal":
            raise sqlite3.OperationalError(
                "SQLite could not enable WAL journal mode."
            )

        connection.execute("PRAGMA synchronous = NORMAL")
        return connection
    except Exception:
        connection.close()
        raise


def _schema_is_current(connection):
    version = connection.execute(
        "PRAGMA user_version"
    ).fetchone()[0]
    if version < SCHEMA_VERSION:
        return False

    objects = {
        row["name"]
        for row in connection.execute(
            """
            SELECT name
            FROM sqlite_master
            WHERE type IN ('table', 'index')
            """
        )
    }
    return (
        _REQUIRED_TABLES | _REQUIRED_INDEXES
    ).issubset(objects)


def _migrate_legacy_outcome_check(connection):
    """Rebuild experience_traces when it still carries the legacy four-value
    CHECK constraint on task_outcome. SQLite cannot ALTER a CHECK constraint,
    so we rebuild the table with the expanded eight-value constraint."""
    legacy_outcome_check = connection.execute(
        """
        SELECT sql FROM sqlite_master
        WHERE type='table' AND name='experience_traces'
        """
    ).fetchone()
    if (
        legacy_outcome_check is not None
        and "'partially_succeeded'" in legacy_outcome_check["sql"]
        and "'partially_completed'" not in legacy_outcome_check["sql"]
    ):
        connection.execute("""
            CREATE TABLE experience_traces_new (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT,
                user_message_id INTEGER REFERENCES messages(id)
                    ON DELETE SET NULL,
                assistant_message_id INTEGER REFERENCES messages(id)
                    ON DELETE SET NULL,
                started_at TEXT NOT NULL,
                ended_at TEXT NOT NULL,
                duration_ms REAL NOT NULL,
                status TEXT NOT NULL CHECK (
                    status IN ('success', 'empty', 'error')
                ),
                response_status TEXT CHECK (
                    response_status IN ('generated', 'failed')
                ),
                task_outcome TEXT NOT NULL DEFAULT 'unknown' CHECK (
                    task_outcome IN (
                        'unknown', 'succeeded', 'failed',
                        'partially_completed', 'awaiting_clarification',
                        'awaiting_authorization', 'cancelled',
                        'timed_out'
                    )
                ),
                outcome_evidence TEXT,
                error_type TEXT,
                tool_names TEXT NOT NULL DEFAULT '[]',
                user_feedback TEXT,
                task_summary TEXT,
                result_summary TEXT,
                task_id TEXT,
                model_provider TEXT,
                model_name TEXT,
                agent_name TEXT,
                strategy_name TEXT,
                recovery_attempts INTEGER NOT NULL DEFAULT 0,
                execution_evidence TEXT,
                resource_metrics TEXT
            )
        """)
        connection.execute("""
            INSERT INTO experience_traces_new (
                id, session_id, user_message_id, assistant_message_id,
                started_at, ended_at, duration_ms, status,
                response_status, task_outcome, outcome_evidence,
                error_type, tool_names, user_feedback, task_summary,
                result_summary, task_id, model_provider, model_name,
                agent_name, strategy_name, recovery_attempts,
                execution_evidence, resource_metrics
            )
            SELECT
                id, session_id, user_message_id, assistant_message_id,
                started_at, ended_at, duration_ms, status,
                response_status, task_outcome, outcome_evidence,
                error_type, tool_names, user_feedback, task_summary,
                result_summary, task_id, model_provider, model_name,
                agent_name, strategy_name, recovery_attempts,
                execution_evidence, resource_metrics
            FROM experience_traces
        """)
        connection.execute("DROP TABLE experience_traces")
        connection.execute(
            "ALTER TABLE experience_traces_new RENAME TO experience_traces"
        )
        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_experience_traces_session
            ON experience_traces(session_id, id)
        """)
        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_experience_traces_started_at
            ON experience_traces(started_at)
        """)
        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_experience_traces_task_id
            ON experience_traces(task_id, id)
        """)


def _initialize_schema(connection):
    with _INITIALIZATION_LOCK:
        # Always migrate legacy CHECK constraints, even on a schema that is
        # already current: an existing database may have user_version = 16 but
        # still carry the old four-value task_outcome CHECK constraint.
        if _schema_is_current(connection):
            _migrate_legacy_outcome_check(connection)
            return

        connection.execute("BEGIN IMMEDIATE")

        try:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)

            connection.execute("""
                CREATE TABLE IF NOT EXISTS memory_vectors (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    message_id INTEGER NOT NULL,
                    embedding TEXT NOT NULL,
                    FOREIGN KEY (message_id)
                        REFERENCES messages(id)
                        ON DELETE CASCADE
                )
            """)

            connection.execute("""
                CREATE TABLE IF NOT EXISTS structured_memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    type TEXT NOT NULL,
                    key TEXT NOT NULL,
                    value TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    importance REAL NOT NULL DEFAULT 0.5,
                    confidence REAL,
                    source_message_id INTEGER REFERENCES messages(id)
                        ON DELETE SET NULL,
                    valid_from TEXT,
                    valid_to TEXT,
                    session_id TEXT,
                    consumed_at TEXT,
                    status TEXT NOT NULL DEFAULT 'current'
                )
            """)

            connection.execute("""
                CREATE TABLE IF NOT EXISTS structured_memory_relations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source_memory_id INTEGER NOT NULL,
                    target_memory_id INTEGER NOT NULL,
                    relation_type TEXT NOT NULL CHECK (
                        relation_type IN (
                            'duplicate_of', 'superseded_by', 'resolved_to'
                        )
                    ),
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (source_memory_id)
                        REFERENCES structured_memories(id) ON DELETE CASCADE,
                    FOREIGN KEY (target_memory_id)
                        REFERENCES structured_memories(id) ON DELETE CASCADE,
                    CHECK (source_memory_id != target_memory_id),
                    UNIQUE (source_memory_id, target_memory_id, relation_type)
                )
            """)
            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_structured_relations_target
                ON structured_memory_relations(target_memory_id, relation_type)
            """)

            connection.execute("""
                CREATE TABLE IF NOT EXISTS structured_memory_evidence (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    memory_id INTEGER NOT NULL REFERENCES structured_memories(id)
                        ON DELETE CASCADE,
                    source_message_id INTEGER REFERENCES messages(id)
                        ON DELETE SET NULL,
                    evidence_kind TEXT NOT NULL DEFAULT 'explicit_statement'
                        CHECK (evidence_kind IN (
                            'explicit_statement', 'reaffirmation',
                            'legacy_source'
                        )),
                    confidence REAL,
                    observed_at TEXT NOT NULL,
                    UNIQUE (memory_id, source_message_id)
                )
            """)
            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_structured_evidence_memory
                ON structured_memory_evidence(memory_id, observed_at, id)
            """)

            # Semantic index for structured memories, mirroring memory_vectors.
            # Additive only: a database that never writes a row here keeps
            # working, and retrieval falls back to lexical matching.
            connection.execute("""
                CREATE TABLE IF NOT EXISTS structured_memory_vectors (
                    memory_id INTEGER PRIMARY KEY
                        REFERENCES structured_memories(id) ON DELETE CASCADE,
                    embedding TEXT NOT NULL,
                    content_hash TEXT NOT NULL
                )
            """)
            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_structured_memory_vectors_hash
                ON structured_memory_vectors(content_hash)
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS user_model_inferences (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    dimension TEXT NOT NULL,
                    key TEXT NOT NULL,
                    value TEXT NOT NULL,
                    confidence REAL NOT NULL CHECK (
                        confidence >= 0.0 AND confidence <= 1.0
                    ),
                    status TEXT NOT NULL DEFAULT 'candidate' CHECK (
                        status IN ('candidate', 'confirmed', 'rejected', 'historical')
                    ),
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    reviewed_by_message_id INTEGER REFERENCES messages(id)
                        ON DELETE SET NULL
                )
            """)
            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_user_model_inferences_status
                ON user_model_inferences(status, dimension, key)
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS user_model_inference_evidence (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    inference_id INTEGER NOT NULL REFERENCES user_model_inferences(id)
                        ON DELETE CASCADE,
                    evidence_id INTEGER NOT NULL REFERENCES structured_memory_evidence(id)
                        ON DELETE CASCADE,
                    evidence_role TEXT NOT NULL DEFAULT 'supporting'
                        CHECK (evidence_role IN ('supporting', 'contradictory')),
                    linked_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE (inference_id, evidence_id)
                )
            """)
            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_user_model_inference_evidence
                ON user_model_inference_evidence(inference_id, evidence_id)
            """)
            inference_evidence_columns = {
                row["name"]
                for row in connection.execute(
                    "PRAGMA table_info(user_model_inference_evidence)"
                )
            }
            if "evidence_role" not in inference_evidence_columns:
                connection.execute(
                    """ALTER TABLE user_model_inference_evidence
                       ADD COLUMN evidence_role TEXT NOT NULL DEFAULT 'supporting'
                       CHECK (evidence_role IN ('supporting', 'contradictory'))"""
                )

            # Phase T-06: structured memories gained session scoping and one-shot
            # consumption tracking. Additive columns keep existing databases
            # working — retrieval falls back gracefully when the columns are absent.
            structured_columns = {
                row["name"]
                for row in connection.execute(
                    "PRAGMA table_info(structured_memories)"
                )
            }
            if "session_id" not in structured_columns:
                connection.execute(
                    "ALTER TABLE structured_memories ADD COLUMN session_id TEXT"
                )
            if "consumed_at" not in structured_columns:
                connection.execute(
                    "ALTER TABLE structured_memories ADD COLUMN consumed_at TEXT"
                )

            # Agent execution traces are separate from user memory. By default
            # they retain operational metadata only; raw text capture is opt-in
            # at the ExperienceStore API boundary.
            connection.execute("""
                CREATE TABLE IF NOT EXISTS experience_traces (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT,
                    user_message_id INTEGER REFERENCES messages(id)
                        ON DELETE SET NULL,
                    assistant_message_id INTEGER REFERENCES messages(id)
                        ON DELETE SET NULL,
                    started_at TEXT NOT NULL,
                    ended_at TEXT NOT NULL,
                    duration_ms REAL NOT NULL,
                    status TEXT NOT NULL CHECK (
                        status IN ('success', 'empty', 'error')
                    ),
                    response_status TEXT CHECK (
                        response_status IN ('generated', 'failed')
                    ),
                    task_outcome TEXT NOT NULL DEFAULT 'unknown' CHECK (
                        task_outcome IN (
                            'unknown', 'succeeded', 'failed',
                            'partially_completed', 'awaiting_clarification',
                            'awaiting_authorization', 'cancelled',
                            'timed_out'
                        )
                    ),
                    outcome_evidence TEXT,
                    error_type TEXT,
                    tool_names TEXT NOT NULL DEFAULT '[]',
                    user_feedback TEXT,
                    task_summary TEXT,
                    result_summary TEXT
                )
            """)
            experience_columns = {
                row["name"]
                for row in connection.execute(
                    "PRAGMA table_info(experience_traces)"
                )
            }
            experience_migrations = {
                "response_status": (
                    "TEXT CHECK (response_status IN ('generated', 'failed'))"
                ),
                "task_outcome": (
                    "TEXT NOT NULL DEFAULT 'unknown' CHECK (task_outcome IN "
                    "('unknown', 'succeeded', 'failed', 'partially_succeeded'))"
                ),
                "outcome_evidence": "TEXT",
                "task_id": "TEXT",
                "model_provider": "TEXT",
                "model_name": "TEXT",
                "agent_name": "TEXT",
                "strategy_name": "TEXT",
                "recovery_attempts": "INTEGER NOT NULL DEFAULT 0",
                "execution_evidence": "TEXT",
                "resource_metrics": "TEXT",
            }
            for column, definition in experience_migrations.items():
                if column not in experience_columns:
                    connection.execute(
                        "ALTER TABLE experience_traces "
                        f"ADD COLUMN {column} {definition}"
                    )
            # Backfill only the observable response state from legacy status.
            # An old empty stream has no reliable generated/failed result.
            connection.execute("""
                UPDATE experience_traces
                SET response_status = CASE status
                    WHEN 'success' THEN 'generated'
                    WHEN 'error' THEN 'failed'
                    ELSE NULL
                END
                WHERE response_status IS NULL AND status IN ('success', 'error')
            """)

            # Migrate existing databases that still carry the legacy CHECK
            # constraint restricting task_outcome to the old four values.
            _migrate_legacy_outcome_check(connection)

            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_experience_traces_session
                ON experience_traces(session_id, id)
            """)
            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_experience_traces_started_at
                ON experience_traces(started_at)
            """)
            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_experience_traces_task_id
                ON experience_traces(task_id, id)
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS proactive_policies (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    kind TEXT NOT NULL CHECK (kind IN ('reminder', 'event_suggestion')),
                    title TEXT NOT NULL,
                    message TEXT NOT NULL,
                    event_type TEXT,
                    due_at TEXT,
                    cooldown_seconds INTEGER NOT NULL DEFAULT 3600
                        CHECK (cooldown_seconds BETWEEN 60 AND 2592000),
                    quiet_start TEXT,
                    quiet_end TEXT,
                    timezone_name TEXT NOT NULL DEFAULT 'Asia/Kolkata',
                    enabled INTEGER NOT NULL DEFAULT 0 CHECK (enabled IN (0, 1)),
                    consent_message_id INTEGER NOT NULL REFERENCES messages(id)
                        ON DELETE CASCADE,
                    last_triggered_at TEXT,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    CHECK ((kind = 'reminder' AND due_at IS NOT NULL AND event_type IS NULL)
                        OR (kind = 'event_suggestion' AND event_type IS NOT NULL AND due_at IS NULL))
                )
            """)
            proactive_columns = {
                row["name"] for row in connection.execute("PRAGMA table_info(proactive_policies)")
            }
            for column, definition in {
                "quiet_start": "TEXT", "quiet_end": "TEXT",
                "timezone_name": "TEXT NOT NULL DEFAULT 'Asia/Kolkata'",
            }.items():
                if column not in proactive_columns:
                    connection.execute(f"ALTER TABLE proactive_policies ADD COLUMN {column} {definition}")
            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_proactive_policies_due
                ON proactive_policies(enabled, due_at)
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS capability_proposals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    kind TEXT NOT NULL CHECK (kind IN ('tool', 'integration', 'extension', 'strategy')),
                    summary TEXT NOT NULL,
                    evidence_trace_ids TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'candidate'
                        CHECK (status IN ('candidate', 'approved', 'rejected')),
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    reviewed_at TEXT,
                    reviewed_by_message_id INTEGER REFERENCES messages(id) ON DELETE SET NULL
                )
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS learning_candidates (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    strategy_key TEXT NOT NULL UNIQUE,
                    candidate_type TEXT NOT NULL DEFAULT 'successful_strategy',
                    tool_names TEXT NOT NULL,
                    confidence REAL NOT NULL CHECK (
                        confidence >= 0.0 AND confidence <= 1.0
                    ),
                    status TEXT NOT NULL DEFAULT 'candidate' CHECK (
                        status IN ('candidate', 'accepted', 'rejected')
                    ),
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    reviewed_at TEXT
                )
            """)
            learning_columns = {
                row["name"] for row in connection.execute("PRAGMA table_info(learning_candidates)")
            }
            if "candidate_type" not in learning_columns:
                connection.execute(
                    "ALTER TABLE learning_candidates ADD COLUMN candidate_type "
                    "TEXT NOT NULL DEFAULT 'successful_strategy'"
                )
            connection.execute("""
                CREATE TABLE IF NOT EXISTS learning_candidate_evidence (
                    candidate_id INTEGER NOT NULL REFERENCES learning_candidates(id)
                        ON DELETE CASCADE,
                    trace_id INTEGER NOT NULL REFERENCES experience_traces(id)
                        ON DELETE CASCADE,
                    evidence_role TEXT NOT NULL CHECK (
                        evidence_role IN ('supporting', 'contradictory')
                    ),
                    PRIMARY KEY (candidate_id, trace_id)
                )
            """)
            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_learning_candidate_evidence_trace
                ON learning_candidate_evidence(trace_id)
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS knowledge_sources (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source_uri TEXT NOT NULL,
                    title TEXT NOT NULL,
                    source_type TEXT NOT NULL DEFAULT 'document',
                    publisher TEXT,
                    published_at TEXT,
                    retrieved_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    content_hash TEXT NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    status TEXT NOT NULL DEFAULT 'current' CHECK (
                        status IN ('current', 'superseded')
                    ),
                    supersedes_source_id INTEGER REFERENCES knowledge_sources(id)
                        ON DELETE SET NULL,
                    UNIQUE (source_uri, content_hash)
                )
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS knowledge_chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source_id INTEGER NOT NULL REFERENCES knowledge_sources(id)
                        ON DELETE CASCADE,
                    ordinal INTEGER NOT NULL,
                    locator TEXT,
                    content TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    UNIQUE (source_id, ordinal)
                )
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS knowledge_entities (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    normalized_name TEXT NOT NULL UNIQUE,
                    entity_type TEXT NOT NULL DEFAULT 'concept' CHECK (
                        entity_type IN (
                            'concept', 'person', 'organization', 'project',
                            'product', 'topic', 'place', 'other'
                        )
                    ),
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS knowledge_entity_evidence (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    entity_id INTEGER NOT NULL REFERENCES knowledge_entities(id)
                        ON DELETE CASCADE,
                    source_id INTEGER NOT NULL REFERENCES knowledge_sources(id)
                        ON DELETE CASCADE,
                    chunk_id INTEGER REFERENCES knowledge_chunks(id)
                        ON DELETE SET NULL,
                    locator TEXT,
                    UNIQUE (entity_id, source_id, locator)
                )
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS knowledge_claims (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    subject_entity_id INTEGER NOT NULL REFERENCES knowledge_entities(id),
                    predicate TEXT NOT NULL,
                    normalized_predicate TEXT NOT NULL,
                    object_value TEXT NOT NULL,
                    normalized_object_value TEXT NOT NULL,
                    object_entity_id INTEGER REFERENCES knowledge_entities(id),
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE (
                        subject_entity_id, normalized_predicate,
                        normalized_object_value
                    )
                )
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS knowledge_claim_evidence (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    claim_id INTEGER NOT NULL REFERENCES knowledge_claims(id)
                        ON DELETE CASCADE,
                    source_id INTEGER NOT NULL REFERENCES knowledge_sources(id)
                        ON DELETE CASCADE,
                    chunk_id INTEGER REFERENCES knowledge_chunks(id)
                        ON DELETE SET NULL,
                    locator TEXT,
                    UNIQUE (claim_id, source_id, locator)
                )
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS knowledge_memory_links (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source_id INTEGER NOT NULL REFERENCES knowledge_sources(id)
                        ON DELETE CASCADE,
                    memory_id INTEGER NOT NULL REFERENCES structured_memories(id)
                        ON DELETE CASCADE,
                    chunk_id INTEGER NOT NULL REFERENCES knowledge_chunks(id)
                        ON DELETE CASCADE,
                    relation_type TEXT NOT NULL CHECK (
                        relation_type IN ('context', 'supports', 'contradicts')
                    ),
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE (source_id, memory_id, chunk_id, relation_type)
                )
            """)
            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_knowledge_chunks_source
                ON knowledge_chunks(source_id, ordinal)
            """)
            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_knowledge_claims_subject_predicate
                ON knowledge_claims(subject_entity_id, normalized_predicate)
            """)
            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_knowledge_claim_evidence_claim
                ON knowledge_claim_evidence(claim_id, source_id)
            """)
            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_knowledge_memory_links_memory
                ON knowledge_memory_links(memory_id, source_id)
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS reasoning_strategy_versions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    strategy_type TEXT NOT NULL CHECK (
                        strategy_type IN ('memory_retrieval')
                    ),
                    version INTEGER NOT NULL CHECK (version > 0),
                    config_json TEXT NOT NULL,
                    config_hash TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'draft' CHECK (
                        status IN ('draft', 'evaluated', 'approved', 'rejected')
                    ),
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE (name, version),
                    UNIQUE (name, config_hash)
                )
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS strategy_evaluations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    strategy_version_id INTEGER NOT NULL
                        REFERENCES reasoning_strategy_versions(id)
                        ON DELETE CASCADE,
                    baseline_config_json TEXT NOT NULL,
                    evaluator_version TEXT NOT NULL,
                    dataset_name TEXT NOT NULL,
                    dataset_version INTEGER NOT NULL,
                    dataset_hash TEXT NOT NULL,
                    metrics_json TEXT NOT NULL,
                    passed INTEGER NOT NULL CHECK (passed IN (0, 1)),
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE (
                        strategy_version_id, evaluator_version,
                        dataset_name, dataset_version, dataset_hash
                    )
                )
            """)
            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_strategy_evaluations_strategy
                ON strategy_evaluations(strategy_version_id, created_at)
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS plans (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    description TEXT,
                    status TEXT NOT NULL DEFAULT 'active' CHECK (
                        status IN ('active', 'on_hold', 'completed', 'cancelled')
                    ),
                    target_date TEXT,
                    goal_memory_id INTEGER REFERENCES structured_memories(id)
                        ON DELETE SET NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    orchestration_task_id TEXT,
                    execution_status TEXT NOT NULL DEFAULT 'planned',
                    execution_progress REAL NOT NULL DEFAULT 0,
                    current_step_key TEXT,
                    execution_error TEXT
                )
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS plan_tasks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    plan_id INTEGER NOT NULL REFERENCES plans(id)
                        ON DELETE CASCADE,
                    title TEXT NOT NULL,
                    description TEXT,
                    status TEXT NOT NULL DEFAULT 'todo' CHECK (
                        status IN ('todo', 'doing', 'blocked', 'done', 'cancelled')
                    ),
                    priority INTEGER NOT NULL DEFAULT 0,
                    due_date TEXT,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    execution_step_key TEXT,
                    execution_state TEXT NOT NULL DEFAULT 'pending',
                    execution_attempts INTEGER NOT NULL DEFAULT 0,
                    execution_fingerprint TEXT,
                    last_tool_call_id TEXT,
                    execution_tool_name TEXT
                )
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS plan_task_dependencies (
                    task_id INTEGER NOT NULL REFERENCES plan_tasks(id)
                        ON DELETE CASCADE,
                    depends_on_task_id INTEGER NOT NULL REFERENCES plan_tasks(id)
                        ON DELETE CASCADE,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (task_id, depends_on_task_id),
                    CHECK (task_id != depends_on_task_id)
                )
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS plan_blockers (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id INTEGER NOT NULL REFERENCES plan_tasks(id)
                        ON DELETE CASCADE,
                    description TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'open' CHECK (
                        status IN ('open', 'resolved')
                    ),
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    resolved_at TEXT
                )
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS planning_decisions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    plan_id INTEGER NOT NULL REFERENCES plans(id)
                        ON DELETE CASCADE,
                    question TEXT NOT NULL,
                    criteria_json TEXT NOT NULL,
                    supersedes_decision_id INTEGER REFERENCES planning_decisions(id)
                        ON DELETE SET NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS planning_decision_options (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    decision_id INTEGER NOT NULL REFERENCES planning_decisions(id)
                        ON DELETE CASCADE,
                    title TEXT NOT NULL,
                    description TEXT,
                    scores_json TEXT NOT NULL,
                    risks_json TEXT NOT NULL DEFAULT '[]',
                    UNIQUE (decision_id, title)
                )
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS planning_decision_choices (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    decision_id INTEGER NOT NULL REFERENCES planning_decisions(id)
                        ON DELETE CASCADE,
                    selected_option_id INTEGER NOT NULL
                        REFERENCES planning_decision_options(id),
                    rationale TEXT,
                    chosen_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS planning_evidence (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    plan_id INTEGER REFERENCES plans(id) ON DELETE CASCADE,
                    decision_id INTEGER REFERENCES planning_decisions(id)
                        ON DELETE CASCADE,
                    memory_id INTEGER REFERENCES structured_memories(id)
                        ON DELETE SET NULL,
                    trace_id INTEGER REFERENCES experience_traces(id)
                        ON DELETE SET NULL,
                    note TEXT,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    CHECK ((plan_id IS NOT NULL) != (decision_id IS NOT NULL)),
                    CHECK ((memory_id IS NOT NULL) != (trace_id IS NOT NULL))
                )
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS plan_proposals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    goal_text TEXT NOT NULL,
                    title TEXT NOT NULL,
                    description TEXT,
                    generator TEXT NOT NULL DEFAULT 'user' CHECK (
                        generator IN ('user', 'llm')
                    ),
                    replaces_plan_id INTEGER REFERENCES plans(id)
                        ON DELETE SET NULL,
                    goal_memory_id INTEGER REFERENCES structured_memories(id)
                        ON DELETE SET NULL,
                    goal_source_message_id INTEGER REFERENCES messages(id)
                        ON DELETE SET NULL,
                    missing_information_json TEXT NOT NULL DEFAULT '[]',
                    uncertainties_json TEXT NOT NULL DEFAULT '[]',
                    known_blockers_json TEXT NOT NULL DEFAULT '[]',
                    status TEXT NOT NULL DEFAULT 'draft' CHECK (
                        status IN ('draft', 'approved', 'rejected')
                    ),
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    approved_at TEXT,
                    approval_message_id INTEGER REFERENCES messages(id)
                        ON DELETE SET NULL
                )
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS plan_proposal_tasks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    proposal_id INTEGER NOT NULL REFERENCES plan_proposals(id)
                        ON DELETE CASCADE,
                    ordinal INTEGER NOT NULL,
                    milestone TEXT NOT NULL,
                    title TEXT NOT NULL,
                    description TEXT,
                    priority INTEGER NOT NULL DEFAULT 0,
                    due_date TEXT,
                    UNIQUE (proposal_id, ordinal)
                )
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS plan_proposal_dependencies (
                    task_id INTEGER NOT NULL REFERENCES plan_proposal_tasks(id)
                        ON DELETE CASCADE,
                    depends_on_task_id INTEGER NOT NULL
                        REFERENCES plan_proposal_tasks(id) ON DELETE CASCADE,
                    PRIMARY KEY (task_id, depends_on_task_id),
                    CHECK (task_id != depends_on_task_id)
                )
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS planning_evidence_links (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    plan_id INTEGER REFERENCES plans(id) ON DELETE CASCADE,
                    decision_id INTEGER REFERENCES planning_decisions(id)
                        ON DELETE CASCADE,
                    proposal_id INTEGER REFERENCES plan_proposals(id)
                        ON DELETE CASCADE,
                    task_id INTEGER REFERENCES plan_tasks(id) ON DELETE CASCADE,
                    memory_id INTEGER REFERENCES structured_memories(id)
                        ON DELETE SET NULL,
                    trace_id INTEGER REFERENCES experience_traces(id)
                        ON DELETE SET NULL,
                    knowledge_claim_id INTEGER REFERENCES knowledge_claims(id)
                        ON DELETE SET NULL,
                    inference_id INTEGER REFERENCES user_model_inferences(id)
                        ON DELETE SET NULL,
                    learning_candidate_id INTEGER REFERENCES learning_candidates(id)
                        ON DELETE SET NULL,
                    note TEXT,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    CHECK (
                        (plan_id IS NOT NULL) + (decision_id IS NOT NULL) +
                        (proposal_id IS NOT NULL) + (task_id IS NOT NULL) = 1
                    ),
                    CHECK (
                        (memory_id IS NOT NULL) + (trace_id IS NOT NULL) +
                        (knowledge_claim_id IS NOT NULL) + (inference_id IS NOT NULL) +
                        (learning_candidate_id IS NOT NULL) = 1
                    )
                )
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS execution_evidence (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    plan_task_id INTEGER NOT NULL REFERENCES plan_tasks(id) ON DELETE CASCADE,
                    tool_name TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS plan_task_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id INTEGER NOT NULL REFERENCES plan_tasks(id)
                        ON DELETE CASCADE,
                    previous_status TEXT,
                    new_status TEXT NOT NULL,
                    reason TEXT,
                    evidence_link_id INTEGER REFERENCES planning_evidence_links(id)
                        ON DELETE SET NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    execution_evidence_id INTEGER REFERENCES execution_evidence(id) ON DELETE SET NULL
                )
            """)
            plan_columns = {
                row["name"] for row in connection.execute("PRAGMA table_info(plans)")
            }
            for column, definition in {
                "goal_text": "TEXT",
                "replaces_plan_id": "INTEGER REFERENCES plans(id) ON DELETE SET NULL",
                "superseded_by_plan_id": "INTEGER REFERENCES plans(id) ON DELETE SET NULL",
                "source_proposal_id": "INTEGER REFERENCES plan_proposals(id) ON DELETE SET NULL",
            }.items():
                if column not in plan_columns:
                    connection.execute(
                        f"ALTER TABLE plans ADD COLUMN {column} {definition}"
                    )
            execution_plan_columns = {
                row["name"] for row in connection.execute("PRAGMA table_info(plans)")
            }
            for column, definition in {
                "orchestration_task_id": "TEXT",
                "execution_status": "TEXT NOT NULL DEFAULT 'planned'",
                "execution_progress": "REAL NOT NULL DEFAULT 0",
                "current_step_key": "TEXT",
                "execution_error": "TEXT",
            }.items():
                if column not in execution_plan_columns:
                    connection.execute(f"ALTER TABLE plans ADD COLUMN {column} {definition}")
            execution_task_columns = {
                row["name"] for row in connection.execute("PRAGMA table_info(plan_tasks)")
            }
            for column, definition in {
                "execution_step_key": "TEXT",
                "execution_state": "TEXT NOT NULL DEFAULT 'pending'",
                "execution_attempts": "INTEGER NOT NULL DEFAULT 0",
                "execution_fingerprint": "TEXT",
                "last_tool_call_id": "TEXT",
                "execution_tool_name": "TEXT",
            }.items():
                if column not in execution_task_columns:
                    connection.execute(f"ALTER TABLE plan_tasks ADD COLUMN {column} {definition}")
            event_columns = {row["name"] for row in connection.execute("PRAGMA table_info(plan_task_events)")}
            if "execution_evidence_id" not in event_columns:
                connection.execute(
                    "ALTER TABLE plan_task_events ADD COLUMN execution_evidence_id INTEGER "
                    "REFERENCES execution_evidence(id) ON DELETE SET NULL"
                )
            task_columns = {
                row["name"] for row in connection.execute("PRAGMA table_info(plan_tasks)")
            }
            if "milestone" not in task_columns:
                connection.execute("ALTER TABLE plan_tasks ADD COLUMN milestone TEXT")
            blocker_columns = {
                row["name"] for row in connection.execute("PRAGMA table_info(plan_blockers)")
            }
            if "certainty" not in blocker_columns:
                connection.execute(
                    """ALTER TABLE plan_blockers ADD COLUMN certainty TEXT NOT NULL
                       DEFAULT 'uncertain' CHECK (certainty IN ('evidence', 'uncertain'))"""
                )
            if "evidence_link_id" not in blocker_columns:
                connection.execute(
                    """ALTER TABLE plan_blockers ADD COLUMN evidence_link_id INTEGER
                       REFERENCES planning_evidence_links(id) ON DELETE SET NULL"""
                )
            connection.execute(
                "UPDATE plans SET goal_text = title WHERE goal_text IS NULL"
            )
            connection.execute("""
                INSERT INTO plan_task_events (task_id, previous_status, new_status, reason)
                SELECT task.id, NULL, task.status, 'Status at Phase 12 migration'
                FROM plan_tasks AS task
                WHERE NOT EXISTS (
                    SELECT 1 FROM plan_task_events AS event WHERE event.task_id = task.id
                )
            """)
            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_plan_proposals_status
                ON plan_proposals(status, created_at)
            """)
            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_plan_proposal_tasks_proposal
                ON plan_proposal_tasks(proposal_id, ordinal)
            """)
            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_planning_evidence_links_targets
                ON planning_evidence_links(plan_id, decision_id, proposal_id, task_id)
            """)
            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_plan_task_events_task
                ON plan_task_events(task_id, created_at, id)
            """)
            connection.execute("""
                CREATE UNIQUE INDEX IF NOT EXISTS idx_plan_proposals_approval_message
                ON plan_proposals(approval_message_id)
                WHERE approval_message_id IS NOT NULL
            """)
            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_plan_tasks_plan
                ON plan_tasks(plan_id, status, priority)
            """)
            connection.execute("""
                CREATE UNIQUE INDEX IF NOT EXISTS idx_plan_tasks_execution_key
                ON plan_tasks(plan_id, execution_step_key)
                WHERE execution_step_key IS NOT NULL
            """)
            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_planning_decisions_plan
                ON planning_decisions(plan_id, created_at)
            """)
            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_planning_evidence_plan
                ON planning_evidence(plan_id, decision_id)
            """)
            # FTS5 is optional, matching the existing message-search fallback.
            fts_exists = connection.execute(
                "SELECT 1 FROM sqlite_master WHERE name = 'knowledge_chunk_fts'"
            ).fetchone() is not None
            try:
                connection.execute("""
                    CREATE VIRTUAL TABLE IF NOT EXISTS knowledge_chunk_fts
                    USING fts5(content, content='knowledge_chunks',
                              content_rowid='id', tokenize='unicode61')
                """)
                connection.execute("""
                    CREATE TRIGGER IF NOT EXISTS knowledge_chunks_fts_insert
                    AFTER INSERT ON knowledge_chunks BEGIN
                        INSERT INTO knowledge_chunk_fts(rowid, content)
                        VALUES (new.id, new.content);
                    END
                """)
                connection.execute("""
                    CREATE TRIGGER IF NOT EXISTS knowledge_chunks_fts_delete
                    AFTER DELETE ON knowledge_chunks BEGIN
                        INSERT INTO knowledge_chunk_fts(
                            knowledge_chunk_fts, rowid, content
                        ) VALUES ('delete', old.id, old.content);
                    END
                """)
                connection.execute("""
                    CREATE TRIGGER IF NOT EXISTS knowledge_chunks_fts_update
                    AFTER UPDATE OF content ON knowledge_chunks BEGIN
                        INSERT INTO knowledge_chunk_fts(
                            knowledge_chunk_fts, rowid, content
                        ) VALUES ('delete', old.id, old.content);
                        INSERT INTO knowledge_chunk_fts(rowid, content)
                        VALUES (new.id, new.content);
                    END
                """)
                if not fts_exists:
                    connection.execute(
                        "INSERT INTO knowledge_chunk_fts(knowledge_chunk_fts) "
                        "VALUES ('rebuild')"
                    )
            except sqlite3.OperationalError as error:
                if "fts5" not in str(error).casefold():
                    raise

            structured_columns = {
                row["name"]
                for row in connection.execute(
                    "PRAGMA table_info(structured_memories)"
                )
            }
            structured_migrations = {
                "importance": "REAL NOT NULL DEFAULT 0.5",
                "confidence": "REAL",
                "source_message_id": (
                    "INTEGER REFERENCES messages(id) ON DELETE SET NULL"
                ),
                "valid_from": "TEXT",
                "valid_to": "TEXT",
                "status": "TEXT NOT NULL DEFAULT 'current'",
            }
            for column, definition in structured_migrations.items():
                if column not in structured_columns:
                    connection.execute(
                        "ALTER TABLE structured_memories "
                        f"ADD COLUMN {column} {definition}"
                    )

            # Legacy structured rows only retain their latest source reference.
            # Backfill that surviving reference without fabricating older evidence.
            connection.execute("""
                INSERT OR IGNORE INTO structured_memory_evidence (
                    memory_id, source_message_id, evidence_kind, confidence,
                    observed_at
                )
                SELECT sm.id, sm.source_message_id, 'legacy_source',
                       sm.confidence, COALESCE(m.created_at, sm.created_at)
                FROM structured_memories AS sm
                JOIN messages AS m ON m.id = sm.source_message_id
                WHERE m.role = 'user'
            """)

            message_columns = {
                row["name"]
                for row in connection.execute(
                    "PRAGMA table_info(messages)"
                )
            }
            if "session_id" not in message_columns:
                connection.execute(
                    "ALTER TABLE messages ADD COLUMN session_id TEXT"
                )

            connection.execute("""
                CREATE UNIQUE INDEX IF NOT EXISTS
                idx_memory_vectors_message_id
                ON memory_vectors(message_id)
            """)
            connection.execute("""
                CREATE INDEX IF NOT EXISTS
                idx_messages_session_id
                ON messages(session_id)
            """)
            connection.execute("""
                CREATE INDEX IF NOT EXISTS
                idx_messages_created_at
                ON messages(created_at)
            """)
            connection.execute("""
                CREATE INDEX IF NOT EXISTS
                idx_messages_session_id_id
                ON messages(session_id, id)
            """)
            connection.execute("""
                CREATE INDEX IF NOT EXISTS
                idx_structured_memories_type_key
                ON structured_memories(type, key)
            """)
            connection.execute("""
                CREATE INDEX IF NOT EXISTS
                idx_structured_memories_normalized_type_key
                ON structured_memories(
                    LOWER(TRIM(type)),
                    LOWER(TRIM(key))
                )
            """)

            # FTS5 is an optional SQLite capability. Keep the existing
            # lexical scan available on builds that do not provide it.
            fts_exists = connection.execute(
                "SELECT 1 FROM sqlite_master WHERE name = 'message_fts'"
            ).fetchone() is not None
            try:
                connection.execute("""
                    CREATE VIRTUAL TABLE IF NOT EXISTS message_fts
                    USING fts5(content, content='messages', content_rowid='id',
                              tokenize='unicode61')
                """)
                connection.execute("""
                    CREATE TRIGGER IF NOT EXISTS messages_fts_insert
                    AFTER INSERT ON messages BEGIN
                        INSERT INTO message_fts(rowid, content)
                        VALUES (new.id, new.content);
                    END
                """)
                connection.execute("""
                    CREATE TRIGGER IF NOT EXISTS messages_fts_delete
                    AFTER DELETE ON messages BEGIN
                        INSERT INTO message_fts(message_fts, rowid, content)
                        VALUES ('delete', old.id, old.content);
                    END
                """)
                connection.execute("""
                    CREATE TRIGGER IF NOT EXISTS messages_fts_update
                    AFTER UPDATE OF content ON messages BEGIN
                        INSERT INTO message_fts(message_fts, rowid, content)
                        VALUES ('delete', old.id, old.content);
                        INSERT INTO message_fts(rowid, content)
                        VALUES (new.id, new.content);
                    END
                """)
                if not fts_exists:
                    connection.execute(
                        "INSERT INTO message_fts(message_fts) VALUES ('rebuild')"
                    )
            except sqlite3.OperationalError as error:
                if "fts5" not in str(error).casefold():
                    raise

            current_version = connection.execute(
                "PRAGMA user_version"
            ).fetchone()[0]
            if current_version < SCHEMA_VERSION:
                connection.execute(
                    f"PRAGMA user_version = {SCHEMA_VERSION}"
                )

            connection.commit()
        except Exception:
            connection.rollback()
            raise


def get_connection():
    connection = _open_connection()

    try:
        _initialize_schema(connection)
        return connection
    except Exception:
        connection.close()
        raise


def initialize_database():
    connection = _open_connection()

    try:
        _initialize_schema(connection)
    finally:
        connection.close()


@contextmanager
def connection_context():
    """Context manager for database connections to ensure proper cleanup."""
    connection = _open_connection()
    try:
        _initialize_schema(connection)
        yield connection
    finally:
        connection.close()
