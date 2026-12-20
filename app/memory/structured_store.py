import sqlite3
import math
import re
from datetime import datetime, timezone, timedelta

from app.memory.database import get_connection


def _validate_memory_fields(
    memory_type: str,
    key: str,
    value: str,
    confidence=None,
    importance=0.5,
    source_message_id=None,
    valid_from=None,
    valid_to=None,
):
    if not all(
        isinstance(item, str)
        for item in (memory_type, key, value)
    ):
        raise ValueError("Memory fields must be strings.")

    memory_type = memory_type.strip().lower()
    key = key.strip()
    value = value.strip()

    if not all((memory_type, key, value)):
        raise ValueError(
            "Memory type, key and value are required."
        )

    confidence = _validate_score("confidence", confidence, optional=True)
    importance = _validate_score("importance", importance)

    if source_message_id is not None and (
        isinstance(source_message_id, bool)
        or not isinstance(source_message_id, int)
        or source_message_id <= 0
    ):
        raise ValueError("Source message ID must be a positive integer.")

    valid_from = _validate_temporal_value("valid_from", valid_from)
    valid_to = _validate_temporal_value("valid_to", valid_to)
    if (
        valid_from
        and valid_to
        and _parse_temporal_value(valid_to) < _parse_temporal_value(valid_from)
    ):
        raise ValueError("valid_to cannot be earlier than valid_from.")

    return (
        memory_type,
        key,
        value,
        confidence,
        importance,
        source_message_id,
        valid_from,
        valid_to,
    )


def _validate_score(name, value, optional=False):
    if value is None and optional:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number between 0 and 1.")
    value = float(value)
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be a number between 0 and 1.")
    return value


def _validate_temporal_value(name, value):
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be an ISO date/time string or null.")
    value = value.strip()
    try:
        _parse_temporal_value(value)
    except ValueError as error:
        raise ValueError(
            f"{name} must be an ISO date/time string or null."
        ) from error
    return value


def _parse_temporal_value(value):
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is not None:
        parsed = parsed.astimezone(timezone.utc).replace(tzinfo=None)
    return parsed


def _normalized_value(value):
    return " ".join(value.casefold().split())


def _normalized_key(value):
    return " ".join(value.casefold().split())


def _previous_temporal_instant(value):
    boundary = _parse_temporal_value(value)
    return (boundary - timedelta(microseconds=1)).isoformat(sep="T")


def _relation_exists(connection, source_id, target_id, relation_type):
    connection.execute(
        """
        INSERT OR IGNORE INTO structured_memory_relations (
            source_memory_id, target_memory_id, relation_type
        ) VALUES (?, ?, ?)
        """,
        (source_id, target_id, relation_type),
    )


def _record_memory_evidence(
    connection,
    memory_id,
    source_message_id,
    confidence,
):
    if source_message_id is None:
        return False
    source = connection.execute(
        "SELECT role, created_at FROM messages WHERE id = ?",
        (source_message_id,),
    ).fetchone()
    if source is None or source["role"] != "user":
        return False
    existing = connection.execute(
        """SELECT 1 FROM structured_memory_evidence
           WHERE memory_id = ? AND source_message_id = ?""",
        (memory_id, source_message_id),
    ).fetchone()
    if existing is not None:
        return False
    count = connection.execute(
        "SELECT COUNT(*) FROM structured_memory_evidence WHERE memory_id = ?",
        (memory_id,),
    ).fetchone()[0]
    connection.execute(
        """INSERT INTO structured_memory_evidence (
            memory_id, source_message_id, evidence_kind, confidence, observed_at
        ) VALUES (?, ?, ?, ?, COALESCE(?, CURRENT_TIMESTAMP))""",
        (
            memory_id,
            source_message_id,
            "reaffirmation" if count else "explicit_statement",
            confidence,
            source["created_at"],
        ),
    )
    return True


def _row_to_dict(row: sqlite3.Row) -> dict:
    """Convert a guaranteed database row into a dictionary."""

    return {
        "id": row["id"],
        "type": row["type"],
        "key": row["key"],
        "value": row["value"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
        "importance": row["importance"],
        "confidence": row["confidence"],
        "source_message_id": row["source_message_id"],
        "valid_from": row["valid_from"],
        "valid_to": row["valid_to"],
        "session_id": row["session_id"],
        "consumed_at": row["consumed_at"],
        "status": row["status"],
    }


def save_structured_memory(
    memory_type: str,
    key: str,
    value: str,
):
    (
        memory_type,
        key,
        value,
        confidence,
        importance,
        source_message_id,
        valid_from,
        valid_to,
    ) = _validate_memory_fields(
        memory_type,
        key,
        value,
    )

    connection = get_connection()

    try:
        cursor = connection.execute(
            """
            INSERT INTO structured_memories (
                type, key, value, confidence, importance,
                source_message_id, valid_from, valid_to
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                memory_type,
                key,
                value,
                confidence,
                importance,
                source_message_id,
                valid_from,
                valid_to,
            ),
        )

        memory_id = cursor.lastrowid

        if memory_id is None:
            raise RuntimeError(
                "Failed to save structured memory."
            )

        connection.commit()
        return memory_id

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()


def upsert_structured_memory(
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
    (
        memory_type,
        key,
        value,
        confidence,
        importance,
        source_message_id,
        valid_from,
        valid_to,
    ) = _validate_memory_fields(
        memory_type,
        key,
        value,
        confidence,
        importance,
        source_message_id,
        valid_from,
        valid_to,
    )

    connection = get_connection()

    try:
        connection.execute("BEGIN IMMEDIATE")

        existing_rows = connection.execute(
            """
            SELECT id, value, confidence, importance, source_message_id,
                   valid_from, valid_to, session_id
            FROM structured_memories
            WHERE LOWER(TRIM(type)) = ?
              AND LOWER(TRIM(key)) = ?
              AND status = 'current'
              AND (? IS NULL OR session_id IS NULL OR session_id = ?)
            ORDER BY id DESC
            """,
            (
                memory_type,
                key.casefold(),
                session_id,
                session_id,
            ),
        ).fetchall()

        same_value_rows = [
            row for row in existing_rows
            if _normalized_value(row["value"]) == _normalized_value(value)
        ]

        if same_value_rows:
            canonical = max(
                same_value_rows,
                key=lambda row: (
                    row["confidence"] is not None,
                    row["confidence"] if row["confidence"] is not None else -1.0,
                    row["importance"],
                    row["source_message_id"] is not None,
                    row["id"],
                ),
            )
            memory_id = canonical["id"]
            for duplicate in same_value_rows:
                if duplicate["id"] == memory_id:
                    continue
                connection.execute(
                    """
                    UPDATE structured_memories
                    SET status = 'historical',
                        updated_at = CURRENT_TIMESTAMP
                    WHERE id = ?
                    """,
                    (duplicate["id"],),
                )
                _relation_exists(
                    connection,
                    duplicate["id"],
                    memory_id,
                    "duplicate_of",
                )
            confidence_values = [
                row["confidence"] for row in same_value_rows
                if row["confidence"] is not None
            ]
            if confidence is not None:
                confidence_values.append(confidence)
            merged_confidence = max(confidence_values) if confidence_values else None
            merged_importance = max(
                [row["importance"] for row in same_value_rows] + [importance]
            )
            connection.execute(
                """
                UPDATE structured_memories
                SET confidence = CASE
                        WHEN ? IS NULL THEN confidence
                        WHEN confidence IS NULL THEN ?
                        ELSE MAX(confidence, ?)
                    END,
                    importance = MAX(importance, ?),
                    source_message_id = COALESCE(?, source_message_id),
                    valid_from = COALESCE(?, valid_from),
                    valid_to = COALESCE(?, valid_to),
                    session_id = COALESCE(?, session_id),
                    updated_at = CURRENT_TIMESTAMP
                WHERE id = ?
                """,
                (
                    merged_confidence,
                    merged_confidence,
                    merged_confidence,
                    merged_importance,
                    source_message_id,
                    valid_from,
                    valid_to,
                    session_id,
                    memory_id,
                ),
            )
            _record_memory_evidence(
                connection,
                memory_id,
                source_message_id,
                confidence,
            )
        else:
            if existing_rows:
                for previous in existing_rows:
                    next_valid_to = None
                    if valid_from and not previous["valid_to"]:
                        previous_start = previous["valid_from"]
                        if (
                            not previous_start
                            or _parse_temporal_value(valid_from)
                            >= _parse_temporal_value(previous_start)
                        ):
                            next_valid_to = _previous_temporal_instant(valid_from)
                    connection.execute(
                        """
                        UPDATE structured_memories
                        SET status = 'historical',
                            valid_to = COALESCE(valid_to, ?),
                            updated_at = CURRENT_TIMESTAMP
                        WHERE id = ?
                        """,
                        (next_valid_to, previous["id"]),
                    )
            cursor = connection.execute(
                """
                INSERT INTO structured_memories (
                    type, key, value, confidence, importance,
                    source_message_id, valid_from, valid_to, session_id, status
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'current')
                """,
                (
                    memory_type,
                    key,
                    value,
                    confidence,
                    importance,
                    source_message_id,
                    valid_from,
                    valid_to,
                    session_id,
                ),
            )

            memory_id = cursor.lastrowid

            if memory_id is None:
                raise RuntimeError(
                    "Failed to save structured memory."
                )
            _record_memory_evidence(
                connection,
                memory_id,
                source_message_id,
                confidence,
            )
            for previous in existing_rows:
                _relation_exists(
                    connection,
                    previous["id"],
                    memory_id,
                    "superseded_by",
                )

        connection.commit()
        return memory_id

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()


def load_structured_memories(limit: int = 5000, include_history=False):
    if not isinstance(limit, int) or limit <= 0:
        raise ValueError("Limit must be a positive integer.")

    limit = min(limit, 5000)
    connection = get_connection()

    try:
        rows = connection.execute(
            """
            SELECT *
            FROM structured_memories
            WHERE (? = 1 OR status = 'current')
            ORDER BY id DESC
            LIMIT ?
            """,
            (int(bool(include_history)), limit),
        ).fetchall()

        return [
            _row_to_dict(row)
            for row in reversed(rows)
        ]

    finally:
        connection.close()


def load_structured_memory_history(memory_type: str, key: str):
    if not isinstance(memory_type, str) or not isinstance(key, str):
        raise ValueError("Memory type and key must be strings.")

    connection = get_connection()
    try:
        rows = connection.execute(
            """
            SELECT *
            FROM structured_memories
            WHERE LOWER(TRIM(type)) = ?
              AND LOWER(TRIM(key)) = ?
            ORDER BY id ASC
            """,
            (memory_type.strip().lower(), key.strip().casefold()),
        ).fetchall()
        return [_row_to_dict(row) for row in rows]
    finally:
        connection.close()


def consolidate_structured_memories(memory_keys=None, limit: int = 5000):
    """Collapse exact current duplicates while retaining every source row."""
    if not isinstance(limit, int) or limit <= 0:
        raise ValueError("Limit must be a positive integer.")
    limit = min(limit, 5000)
    normalized_keys = None
    if memory_keys is not None:
        normalized_keys = set()
        for item in memory_keys:
            if (
                not isinstance(item, (tuple, list))
                or len(item) != 2
                or not all(isinstance(value, str) and value.strip() for value in item)
            ):
                raise ValueError("memory_keys must contain (type, key) pairs.")
            normalized_keys.add((item[0].strip().casefold(), item[1].strip().casefold()))

    connection = get_connection()
    try:
        connection.execute("BEGIN IMMEDIATE")
        if normalized_keys is None:
            rows = connection.execute(
                """
                SELECT * FROM structured_memories
                WHERE status = 'current'
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        else:
            rows = []
            for memory_type, key in normalized_keys:
                rows.extend(connection.execute(
                    """
                    SELECT * FROM structured_memories
                    WHERE status = 'current'
                      AND LOWER(TRIM(type)) = ?
                      AND LOWER(TRIM(key)) = ?
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (memory_type, key, limit),
                ).fetchall())

        duplicate_groups = {}
        key_groups = {}
        for row in rows:
            identity = (
                row["type"].strip().casefold(),
                _normalized_key(row["key"]),
            )
            duplicate_identity = (*identity, _normalized_value(row["value"]))
            duplicate_groups.setdefault(duplicate_identity, []).append(row)
            key_groups.setdefault(identity, []).append(row)

        consolidated = 0
        for group in duplicate_groups.values():
            canonical = max(
                group,
                key=lambda row: (
                    row["confidence"] is not None,
                    row["confidence"] if row["confidence"] is not None else -1.0,
                    row["importance"],
                    row["source_message_id"] is not None,
                    row["id"],
                ),
            )
            if len(group) == 1:
                continue

            confidence_values = [
                row["confidence"] for row in group
                if row["confidence"] is not None
            ]
            connection.execute(
                """
                UPDATE structured_memories
                SET confidence = ?, importance = ?, updated_at = CURRENT_TIMESTAMP
                WHERE id = ?
                """,
                (
                    max(confidence_values) if confidence_values else None,
                    max(row["importance"] for row in group),
                    canonical["id"],
                ),
            )
            for duplicate in group:
                if duplicate["id"] == canonical["id"]:
                    continue
                connection.execute(
                    """
                    UPDATE structured_memories
                    SET status = 'historical', updated_at = CURRENT_TIMESTAMP
                    WHERE id = ? AND status = 'current'
                    """,
                    (duplicate["id"],),
                )
                _relation_exists(
                    connection,
                    duplicate["id"],
                    canonical["id"],
                    "duplicate_of",
                )
                consolidated += 1

        unresolved = {}
        for identity, group in key_groups.items():
            distinct_values = {}
            for row in group:
                distinct_values.setdefault(_normalized_value(row["value"]), row)
            if len(distinct_values) > 1:
                unresolved[identity] = [
                    {"id": row["id"], "value": row["value"]}
                    for row in distinct_values.values()
                ]

        connection.commit()
        return {
            "consolidated": consolidated,
            "conflicts": [
                {"type": identity[0], "key": identity[1], "records": records}
                for identity, records in unresolved.items()
            ],
        }
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def resolve_structured_memory_conflict(memory_type: str, key: str, memory_id: int):
    if not isinstance(memory_type, str) or not isinstance(key, str):
        raise ValueError("Memory type and key must be strings.")
    if isinstance(memory_id, bool) or not isinstance(memory_id, int) or memory_id <= 0:
        raise ValueError("memory_id must be a positive integer.")

    connection = get_connection()
    try:
        connection.execute("BEGIN IMMEDIATE")
        chosen = connection.execute(
            """
            SELECT id FROM structured_memories
            WHERE id = ? AND LOWER(TRIM(type)) = ? AND LOWER(TRIM(key)) = ?
            """,
            (memory_id, memory_type.strip().casefold(), key.strip().casefold()),
        ).fetchone()
        if chosen is None:
            connection.rollback()
            return False

        current_ids = [
            row["id"] for row in connection.execute(
                """
                SELECT id FROM structured_memories
                WHERE LOWER(TRIM(type)) = ? AND LOWER(TRIM(key)) = ?
                  AND status = 'current' AND id != ?
                """,
                (memory_type.strip().casefold(), key.strip().casefold(), memory_id),
            ).fetchall()
        ]
        connection.execute(
            """
            UPDATE structured_memories
            SET status = 'historical', updated_at = CURRENT_TIMESTAMP
            WHERE LOWER(TRIM(type)) = ? AND LOWER(TRIM(key)) = ?
              AND status = 'current'
            """,
            (memory_type.strip().casefold(), key.strip().casefold()),
        )
        connection.execute(
            """
            UPDATE structured_memories
            SET status = 'current', updated_at = CURRENT_TIMESTAMP
            WHERE id = ?
            """,
            (memory_id,),
        )
        for previous_id in current_ids:
            _relation_exists(connection, previous_id, memory_id, "resolved_to")

        connection.commit()
        return True
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def find_related_structured_memories(memory_id: int, limit: int = 10):
    if isinstance(memory_id, bool) or not isinstance(memory_id, int) or memory_id <= 0:
        raise ValueError("memory_id must be a positive integer.")
    if not isinstance(limit, int) or limit <= 0:
        raise ValueError("Limit must be a positive integer.")
    limit = min(limit, 50)

    memories = load_structured_memories(include_history=True)
    source = next((item for item in memories if item["id"] == memory_id), None)
    if source is None:
        return []

    connection = get_connection()
    try:
        duplicate_ids = {
            (
                row["target_memory_id"]
                if row["source_memory_id"] == memory_id
                else row["source_memory_id"]
            )
            for row in connection.execute(
                """
                SELECT source_memory_id, target_memory_id
                FROM structured_memory_relations
                WHERE relation_type = 'duplicate_of'
                  AND (source_memory_id = ? OR target_memory_id = ?)
                """,
                (memory_id, memory_id),
            ).fetchall()
        }
    finally:
        connection.close()

    stop_words = {
        "and", "for", "from", "have", "into", "that", "the", "this",
        "with", "your", "user", "prefer", "preferred", "fact", "project",
    }
    terms = lambda text: {
        token for token in re.findall(r"[\w]+", text.casefold())
        if len(token) > 2 and token not in stop_words
    }
    source_terms = terms(f"{source['key']} {source['value']}")
    related = []
    source_key = _normalized_key(source["key"])
    source_value = _normalized_value(source["value"])
    for candidate in memories:
        if candidate["id"] == memory_id or candidate["id"] in duplicate_ids:
            continue
        same_key = (
            candidate["type"].casefold() == source["type"].casefold()
            and _normalized_key(candidate["key"]) == source_key
        )
        shared = source_terms & terms(f"{candidate['key']} {candidate['value']}")
        if not same_key and len(shared) < 2:
            continue
        reason = (
            "same_key_conflict"
            if same_key and _normalized_value(candidate["value"]) != source_value
            else "shared_terms"
        )
        related.append({
            **candidate,
            "relatedness": reason,
            "shared_terms": sorted(shared),
        })
    related.sort(
        key=lambda item: (
            item["relatedness"] == "same_key_conflict",
            len(item["shared_terms"]),
            item.get("importance", 0.0),
            item["id"],
        ),
        reverse=True,
    )
    return related[:limit]


def load_structured_memory_relations(memory_id: int):
    if isinstance(memory_id, bool) or not isinstance(memory_id, int) or memory_id <= 0:
        raise ValueError("memory_id must be a positive integer.")
    connection = get_connection()
    try:
        rows = connection.execute(
            """
            SELECT r.id, r.source_memory_id, r.target_memory_id,
                   r.relation_type, r.created_at,
                   source.type AS source_type, source.key AS source_key,
                   source.value AS source_value,
                   target.type AS target_type, target.key AS target_key,
                   target.value AS target_value
            FROM structured_memory_relations AS r
            JOIN structured_memories AS source
              ON source.id = r.source_memory_id
            JOIN structured_memories AS target
              ON target.id = r.target_memory_id
            WHERE r.source_memory_id = ? OR r.target_memory_id = ?
            ORDER BY r.id
            """,
            (memory_id, memory_id),
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        connection.close()


def update_structured_memory(
    memory_id: int,
    value: str,
):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Memory value cannot be empty.")

    connection = get_connection()

    try:
        existing = connection.execute(
            """
            SELECT * FROM structured_memories
            WHERE id = ?
              AND status = 'current'
            """,
            (memory_id,),
        ).fetchone()

        if existing is None:
            return False

        if _normalized_value(existing["value"]) == _normalized_value(value.strip()):
            return True

        connection.execute(
            """
            UPDATE structured_memories
            SET status = 'historical',
                updated_at = CURRENT_TIMESTAMP
            WHERE id = ?
            """,
            (memory_id,),
        )
        cursor = connection.execute(
            """
            INSERT INTO structured_memories (
                type, key, value, confidence, importance, source_message_id,
                valid_from, valid_to, status
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, NULL, 'current')
            """,
            (
                existing["type"],
                existing["key"],
                value.strip(),
                existing["confidence"],
                existing["importance"],
                existing["source_message_id"],
                existing["valid_from"],
            ),
        )
        new_memory_id = cursor.lastrowid
        if new_memory_id is not None:
            _relation_exists(
                connection,
                memory_id,
                new_memory_id,
                "superseded_by",
            )

        connection.commit()
        return True

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()


def delete_structured_memory(memory_id: int):
    connection = get_connection()

    try:
        cursor = connection.execute(
            """
            DELETE FROM structured_memories
            WHERE id = ?
            """,
            (memory_id,),
        )

        connection.commit()
        return cursor.rowcount > 0

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()


def find_structured_memory(
    memory_type: str,
    key: str,
    session_id=None,
):
    if not isinstance(memory_type, str) or not isinstance(key, str):
        raise ValueError(
            "Memory type and key must be strings."
        )

    connection = get_connection()

    try:
        row = connection.execute(
            """
            SELECT *
            FROM structured_memories
            WHERE LOWER(TRIM(type)) = ?
              AND LOWER(TRIM(key)) = ?
              AND status = 'current'
              AND consumed_at IS NULL
              AND (? IS NULL OR session_id IS NULL OR session_id = ?)
            ORDER BY id DESC
            LIMIT 1
            """,
            (
                memory_type.strip().lower(),
                key.strip().casefold(),
                session_id,
                session_id,
            ),
        ).fetchone()

        if row is None:
            return None

        return _row_to_dict(row)

    finally:
        connection.close()


def consume_structured_memory(
    memory_type: str,
    key: str,
    session_id=None,
):
    """Mark all current structured memories matching (type, key) as consumed.

    Returns the number of rows marked consumed.
    """
    if not isinstance(memory_type, str) or not isinstance(key, str):
        raise ValueError(
            "Memory type and key must be strings."
        )

    connection = get_connection()

    try:
        connection.execute("BEGIN IMMEDIATE")
        cursor = connection.execute(
            """
            UPDATE structured_memories
            SET consumed_at = CURRENT_TIMESTAMP,
                updated_at = CURRENT_TIMESTAMP
            WHERE LOWER(TRIM(type)) = ?
              AND LOWER(TRIM(key)) = ?
              AND status = 'current'
              AND consumed_at IS NULL
              AND (? IS NULL OR session_id IS NULL OR session_id = ?)
            """,
            (
                memory_type.strip().lower(),
                key.strip().casefold(),
                session_id,
                session_id,
            ),
        )
        connection.commit()
        return cursor.rowcount or 0
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()
