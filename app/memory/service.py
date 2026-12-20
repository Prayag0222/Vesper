from datetime import datetime
import logging
import math
import re
import time
from datetime import date, datetime
from zoneinfo import ZoneInfo

import numpy as np

from app.memory.database import initialize_database
from app.memory.backup import schedule_backup
from app.memory.embeddings import EmbeddingService
from app.memory.search import (
    RRF_RANK_CONSTANT,
    index_messages as index_all_messages,
    search_memory,
    search_messages_in_range,
    expand_conversation_context,
)
from app.memory.structured_vectors import load_structured_embeddings
from app.memory.time_parser import get_time_range
from app.memory.message_store import save_message
from app.memory.vector_store import save_embedding
from app.memory.structured_service import StructuredMemoryService


logger = logging.getLogger(__name__)

MAX_MEMORY_CONTEXT_CHARS = 6000
MAX_MEMORY_CONTEXT_TOKENS = 1800
MAX_MEMORY_MESSAGE_CHARS = 800
MAX_STRUCTURED_MEMORY_LINE_CHARS = 500
MIN_STRUCTURED_SEMANTIC_SCORE = 0.30


# --------------------------------------------------
# STRUCTURED MEMORY QUERY PROCESSING
# --------------------------------------------------

_MEMORY_QUERY_STOP_WORDS = {
    "about", "and", "are", "did", "does", "for",
    "from", "have", "how", "into", "is", "me",
    "my", "of", "on", "or", "our", "please",
    "say", "tell", "the", "to", "was", "we",
    "were", "what", "when", "where", "which",
    "who", "why", "you", "your",
    "earlier", "previous", "previously", "recent", "recently",
    "latest", "last", "conversation", "conversations",
    "discuss", "discussed", "discussion", "discussions",
    "talk", "talked", "talking", "remember", "recall",
    "summarize", "summary", "yesterday", "today",
}
_HISTORICAL_MEMORY_QUERY = re.compile(
    r"\b(?:used to|previously|formerly|before|in the past|historical|"
    r"what was .* at the time)\b",
    re.IGNORECASE,
)
_AS_OF_DATE = re.compile(r"\bas of\s+(\d{4}-\d{2}-\d{2})\b", re.IGNORECASE)
_LOCAL_TIMEZONE = ZoneInfo("Asia/Kolkata")


def _memory_terms(text: str) -> set[str]:

    normalized = "".join(
        character.casefold() if character.isalnum() else " "
        for character in text
    )

    return {
        word
        for word in normalized.split()
        if len(word) > 2
        and word not in _MEMORY_QUERY_STOP_WORDS
    }


def _normalized_value(value: str) -> str:
    return " ".join(value.casefold().split())


def _estimated_tokens(text: str) -> int:
    """Conservative provider-neutral estimate; no tokenizer is shared by all providers."""
    return math.ceil(len(text.encode("utf-8")) / 3)


def _temporal_local_date(value: str) -> date:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is not None:
        parsed = parsed.astimezone(_LOCAL_TIMEZONE)
    return parsed.date()


def _fit_context_budget(context: str) -> str:
    """Trim context to the memory budget, keeping the most relevant lines.

    Direct matches outrank their surrounding conversation so a crowded history
    cannot push the actual retrieval hits out of the prompt.
    """
    if (
        len(context) <= MAX_MEMORY_CONTEXT_CHARS
        and _estimated_tokens(context) <= MAX_MEMORY_CONTEXT_TOKENS
    ):
        return context

    suffix = "[Memory context shortened to fit the memory budget]"
    lines = context.splitlines()

    def _line_priority(line: str) -> int:
        if line.startswith("[MATCH]"):
            return 4
        if line.startswith(("- ", "[CONFLICT] - ", "[HISTORICAL] - ")):
            return 4
        if line.startswith("[CONTEXT]"):
            return 2
        return 0

    priorities = [_line_priority(line) for line in lines]

    # Sections are separated by blank lines. Give each header/legend line the
    # priority of the strongest record in its section, so a heading survives
    # exactly as long as the records it introduces.
    section_start = 0
    for index in range(len(lines) + 1):
        if index < len(lines) and lines[index].strip():
            continue
        section = priorities[section_start:index]
        if section:
            best = max(section)
            for offset, priority in enumerate(section):
                if not lines[section_start + offset].strip():
                    continue
                if priority == 0:
                    priorities[section_start + offset] = best
        section_start = index + 1

    # Earlier lines win ties, so a section header precedes its records and the
    # original retrieval ranking is preserved inside each priority class.
    order = sorted(
        range(len(lines)),
        key=lambda index: (priorities[index], -index),
        reverse=True,
    )

    selected_indexes = set()
    used_chars = 0
    used_tokens = 0
    suffix_tokens = _estimated_tokens(suffix) + 1
    for index in order:
        if not lines[index].strip():
            continue
        line = lines[index]
        separator_chars = 1 if selected_indexes else 0
        candidate_chars = len(line) + separator_chars
        candidate_tokens = _estimated_tokens(line) + (1 if selected_indexes else 0)
        if (
            used_chars + candidate_chars + len(suffix) + 1 > MAX_MEMORY_CONTEXT_CHARS
            or used_tokens + candidate_tokens + suffix_tokens > MAX_MEMORY_CONTEXT_TOKENS
        ):
            # Skip an oversized line instead of stopping: a shorter line later
            # in the ranking can still use the remaining budget.
            continue
        selected_indexes.add(index)
        used_chars += candidate_chars
        used_tokens += candidate_tokens

    if not selected_indexes:
        return suffix[:MAX_MEMORY_CONTEXT_CHARS]
    selected = [
        line for index, line in enumerate(lines)
        if index in selected_indexes
    ]
    return "\n".join([*selected, suffix])


# --------------------------------------------------
# MEMORY SERVICE
# --------------------------------------------------

class MemoryService:

    def __init__(self):
        initialize_database()
        schedule_backup()
        self.embedding_service = EmbeddingService()
        self.structured_memory = StructuredMemoryService(
            embedding_service=self.embedding_service,
        )
        self._backfill_structured_embeddings()

    def _backfill_structured_embeddings(self):
        """Index structured memories saved before vectors existed.

        Idempotent: unchanged rows are skipped by content hash. Best-effort --
        a failure here never prevents startup, and lexical retrieval still
        works without vectors.
        """
        try:
            self.structured_memory.backfill_embeddings()
        except Exception:
            logger.warning(
                "[MEMORY] Structured embedding backfill skipped",
                exc_info=True,
            )

    # --------------------------------------------------
    # MESSAGE STORAGE
    # --------------------------------------------------

    def store_message(
        self,
        session_id: str,
        role: str,
        content: str,
    ):

        if role not in {"user", "assistant"}:
            raise ValueError(
                f"Unsupported message role: {role}"
            )

        if not isinstance(content, str) or not content.strip():
            raise ValueError(
                "Message content cannot be empty"
            )

        content = content.strip()

        message_id = save_message(
            session_id,
            role,
            content,
        )

        try:
            embedding = self.embedding_service.encode(content)
            save_embedding(message_id, embedding)
        except Exception:
            logger.exception(
                "[MEMORY] Message saved without an embedding | id=%s",
                message_id,
            )

        return message_id

    # --------------------------------------------------
    # SEMANTIC SEARCH
    # --------------------------------------------------

    def search(
        self,
        text: str,
        top_k: int = 20,
        min_score: float = 0.30,
    ):

        return search_memory(
            text,
            self.embedding_service,
            top_k=top_k,
            min_score=min_score,
        )

    # --------------------------------------------------
    # HISTORICAL SEARCH
    # --------------------------------------------------

    def search_in_time_range(
        self,
        text: str,
        start_time: str,
        end_time: str,
        top_k: int = 20,
        min_score: float = 0.30,
    ):

        return search_messages_in_range(
            text,
            start_time,
            end_time,
            self.embedding_service,
            top_k=top_k,
            min_score=min_score,
        )

    # --------------------------------------------------
    # RELEVANT MEMORY RETRIEVAL
    # --------------------------------------------------

    def _retrieve_memories(
        self,
        text: str,
        time_range,
        top_k: int,
        min_score: float,
    ):

        if time_range is not None:

            start_time, end_time = time_range

            results = self.search_in_time_range(
                text,
                start_time,
                end_time,
                top_k=top_k,
                min_score=min_score,
            )

        else:

            results = self.search(
                text,
                top_k=top_k,
                min_score=min_score,
            )

        return expand_conversation_context(
            results,
            window=1,
            max_messages=30,
            max_anchors=5,
        )

    def get_relevant_memories(
        self,
        text: str,
        top_k: int = 10,
        min_score: float = 0.30,
    ):

        time_range = get_time_range(text)

        return self._retrieve_memories(
            text,
            time_range,
            top_k,
            min_score,
        )

    # --------------------------------------------------
    # STRUCTURED MEMORY
    # --------------------------------------------------

    def search_structured_memories(self, text: str, session_id=None):

        query_words = _memory_terms(text)

        as_of_match = _AS_OF_DATE.search(text)
        historical_query = bool(
            _HISTORICAL_MEMORY_QUERY.search(text) or as_of_match
        )
        if not query_words and not historical_query:
            return []

        memories = self.structured_memory.get_all(
            include_history=historical_query,
        )
        as_of = date.fromisoformat(as_of_match.group(1)) if as_of_match else None
        effective_date = as_of or datetime.now(_LOCAL_TIMEZONE).date()

        candidates = []
        for memory in memories:

            # Session isolation: only return instructions stored for this session
            # (or global instructions with no session_id).
            memory_session = memory.get("session_id")
            if session_id is not None and memory_session is not None and memory_session != session_id:
                continue

            # Skip one-shot instructions that have already been consumed.
            if memory.get("consumed_at"):
                continue

            valid_from = memory.get("valid_from")
            valid_to = memory.get("valid_to")
            if as_of is not None and not valid_from:
                # An undated record cannot safely answer a date-specific query.
                continue
            try:
                from_date = (
                    _temporal_local_date(str(valid_from))
                    if valid_from else None
                )
                to_date = (
                    _temporal_local_date(str(valid_to))
                    if valid_to else None
                )
            except ValueError:
                continue
            if (
                (from_date and from_date > effective_date)
                or (
                    to_date
                    and to_date < effective_date
                    and (as_of is not None or not historical_query)
                )
            ):
                continue
            candidates.append(memory)

        normalized_query = " ".join(text.casefold().split())
        lexical_ranked = []
        relevant = {}

        for memory in candidates:
            memory_words = _memory_terms(
                f"{memory['key']} {memory['value']}"
            )

            matching_count = len(query_words & memory_words)
            key_words = _memory_terms(memory["key"])
            key_matching_count = len(query_words & key_words)

            if not matching_count:
                continue

            normalized_key = " ".join(
                memory["key"].replace("_", " ").casefold().split()
            )
            normalized_value = " ".join(memory["value"].casefold().split())
            exact_key_match = int(
                len(normalized_key) > 2 and normalized_key in normalized_query
            )
            exact_value_match = int(
                len(normalized_value) > 2 and normalized_value in normalized_query
            )
            current_match = int(memory.get("status") == "current")
            rank = (
                exact_key_match,
                exact_value_match,
                current_match if not historical_query else 1 - current_match,
                matching_count,
                key_matching_count,
                str(memory.get("updated_at") or ""),
                int(memory.get("id") or 0),
            )
            lexical_ranked.append((rank, memory))

            identity = (
                memory["type"].casefold(),
                memory["key"].casefold(),
            )
            if (
                not historical_query
                and memory.get("status") == "current"
            ):
                identity = (*identity, _normalized_value(memory["value"]))
            existing = relevant.get(identity)

            if existing is None or rank > existing[0]:
                candidate = dict(memory)
                if memory.get("status") == "historical":
                    candidate["retrieval_temporal_status"] = "historical"
                relevant[identity] = (rank, candidate)

        # Semantic channel: recovers records whose wording does not overlap the
        # query at all, e.g. "gym" against "prefers working out in the morning".
        semantic_scores = self._structured_semantic_scores(text, candidates)
        semantic_ranked = sorted(
            (
                (score, memory_id)
                for memory_id, score in semantic_scores.items()
                if score >= MIN_STRUCTURED_SEMANTIC_SCORE
            ),
            key=lambda item: (item[0], item[1]),
            reverse=True,
        )

        lexical_ranked.sort(key=lambda item: item[0], reverse=True)
        candidates_by_id = {
            memory["id"]: memory
            for memory in candidates
            if memory.get("id") is not None
        }
        semantic_only = self._semantic_only_memories(
            lexical=[memory for _, memory in lexical_ranked],
            semantic=[
                candidates_by_id[memory_id]
                for _, memory_id in semantic_ranked
                if memory_id in candidates_by_id
            ],
        )

        identity_counts = {}
        for _, memory in relevant.values():
            if memory.get("status") == "current":
                identity = (
                    memory["type"].casefold(),
                    memory["key"].casefold(),
                )
                identity_counts[identity] = identity_counts.get(identity, 0) + 1

        ordered = sorted(
            (
                (
                    rank,
                    {
                        **memory,
                        **(
                            {"retrieval_conflict": True}
                            if memory.get("status") == "current"
                            and identity_counts.get((
                                memory["type"].casefold(),
                                memory["key"].casefold(),
                            ), 0) > 1
                            else {}
                        ),
                    },
                )
                for rank, memory in relevant.values()
            ),
            key=lambda item: item[0],
            reverse=True,
        )

        # Semantic-only hits never entered the lexical set; append them below
        # the exact matches and mark any historical records for the formatter.
        for memory in semantic_only:
            memory["semantic_score"] = semantic_scores.get(memory["id"])
            if memory.get("status") == "historical":
                memory["retrieval_temporal_status"] = "historical"

        lexical_output = [item[1] for item in ordered]
        for memory in lexical_output:
            memory["semantic_score"] = semantic_scores.get(memory.get("id"))

        return (lexical_output + semantic_only)[:8]

    # --------------------------------------------------
    # STRUCTURED SEMANTIC CHANNEL
    # --------------------------------------------------

    def _structured_semantic_scores(self, text: str, candidates):
        """Cosine similarity between the query and structured-memory vectors.

        Returns an empty mapping when the model, the vectors, or the query
        embedding is unavailable, which leaves lexical retrieval untouched.
        """
        if not candidates or not text or not text.strip():
            return {}

        embedding_service = getattr(self, "embedding_service", None)
        if embedding_service is None:
            return {}

        try:
            embeddings = load_structured_embeddings()
        except Exception:
            logger.warning(
                "[MEMORY] Structured embeddings unavailable; lexical only",
                exc_info=True,
            )
            return {}

        usable = [
            memory for memory in candidates
            if embeddings.get(memory["id"]) is not None
        ]
        if not usable:
            return {}

        try:
            query_embedding = embedding_service.encode(text)
            query_vector = np.asarray(
                query_embedding, dtype=np.float32
            ).reshape(-1)
            norm = np.linalg.norm(query_vector)
            if query_vector.size == 0 or not np.isfinite(query_vector).all():
                return {}
            if norm == 0:
                return {}
            query_vector = query_vector / norm
        except Exception:
            logger.warning(
                "[MEMORY] Structured query embedding failed; lexical only",
                exc_info=True,
            )
            return {}

        scores = {}
        for memory in usable:
            try:
                vector = np.asarray(
                    embeddings[memory["id"]], dtype=np.float32
                ).reshape(-1)
                if (
                    vector.shape != query_vector.shape
                    or not np.isfinite(vector).all()
                ):
                    continue
                vector_norm = np.linalg.norm(vector)
                if vector_norm == 0:
                    continue
                scores[memory["id"]] = float(
                    (vector / vector_norm) @ query_vector
                )
            except (TypeError, ValueError):
                continue
        return scores

    @staticmethod
    def _semantic_only_memories(lexical, semantic):
        """Order semantic hits that lexical matching never surfaced.

        Lexical results keep their own ranking. These extras are ranked by
        reciprocal rank fusion contribution so that a record appearing in both
        channels is never duplicated and the strongest semantic hits come first.
        """
        contributions = {}
        for rank, memory in enumerate(semantic, start=1):
            mem_id = memory.get("id")
            if mem_id is not None:
                contributions[mem_id] = contributions.get(
                    mem_id, 0.0
                ) + 1.0 / (RRF_RANK_CONSTANT + rank)

        lexical_ids = {memory.get("id") for memory in lexical if memory.get("id") is not None}
        semantic_only = [
            dict(memory) for memory in semantic
            if memory.get("id") not in lexical_ids
        ]
        semantic_only.sort(
            key=lambda memory: (contributions.get(memory.get("id"), 0.0), memory.get("id") or 0),
            reverse=True,
        )
        return semantic_only

    def get_structured_memories(self):
        return self.structured_memory.get_all()

    # --------------------------------------------------
    # CONTEXT FORMATTING
    # --------------------------------------------------

    @staticmethod
    def _format_conversation_memories(memories, utc_label=False):

        lines = []

        for memory in memories:

            content = memory.get("content", "").strip()

            if not content:
                continue

            content = " ".join(content.split())

            if len(content) > MAX_MEMORY_MESSAGE_CHARS:
                content = (
                    content[:MAX_MEMORY_MESSAGE_CHARS].rstrip()
                    + " … [truncated]"
                )

            role = memory.get("role")

            speaker = "Prayag" if role == "user" else "VESPER"

            marker = (
                "MATCH"
                if memory.get("is_match")
                else "CONTEXT"
            )

            timestamp = memory.get(
                "created_at",
                "Unknown time",
            )

            timestamp_label = (
                f"[{timestamp} UTC]"
                if utc_label
                else f"[{timestamp}]"
            )

            lines.append(
                f"[{marker}] {timestamp_label} "
                f"{speaker}: {content}"
            )

        return lines

    # --------------------------------------------------
    # MEMORY CONTEXT BUILDER
    # --------------------------------------------------

    def build_memory_context(
        self,
        text: str,
        top_k: int = 20,
        min_score: float = 0.30,
        session_id=None,
    ):

        started_at = time.perf_counter()
        time_range = get_time_range(text)
        retrieval_errors = []

        try:
            memories = self._retrieve_memories(
                text,
                time_range,
                top_k,
                min_score,
            )
        except Exception:
            logger.exception(
                "[MEMORY] Conversation retrieval failed"
            )
            memories = []
            retrieval_errors.append("conversation")

        try:
            structured_memories = self.search_structured_memories(text, session_id=session_id)
        except Exception:
            logger.exception(
                "[MEMORY] Structured retrieval failed"
            )
            structured_memories = []
            retrieval_errors.append("structured")

        has_matches = bool(memories or structured_memories)
        if has_matches:
            memory_status = "MEMORY LOOKUP: MATCHES"
            if retrieval_errors:
                memory_status += (
                    "\nOne or more memory sources were unavailable; "
                    "use only the records below."
                )
        elif retrieval_errors:
            memory_status = (
                "MEMORY LOOKUP: PARTIAL\n"
                "No match was found in the available sources, but some "
                "memory sources could not be checked."
            )
        else:
            memory_status = (
                "MEMORY LOOKUP: NO MATCH\n"
                "Saved conversation and structured-memory records were "
                "checked; no matching entry was found."
            )

        sections = [memory_status]

        # Durable facts take precedence over episodic records when context is
        # bounded. Keep each structured entry on one short line so it survives
        # the final context limit before older conversation snippets.
        structured_lines = []
        if structured_memories:
            structured_lines = ["STRUCTURED MEMORY RECORDS"]
            for memory in structured_memories:
                memory_type = " ".join(str(memory["type"]).split())
                key = " ".join(str(memory["key"]).split())
                value = " ".join(str(memory["value"]).split())
                line = (
                    f"- {memory_type}: {key} = {value}"
                )
                if memory.get("retrieval_temporal_status") == "historical":
                    line = "[HISTORICAL] " + line
                elif memory.get("retrieval_conflict"):
                    line = "[CONFLICT] " + line
                metadata = []
                if memory.get("confidence") is not None:
                    metadata.append(
                        f"confidence={float(memory['confidence']):.2f}"
                    )
                if memory.get("valid_from"):
                    metadata.append(f"valid from {memory['valid_from']}")
                if memory.get("valid_to"):
                    metadata.append(f"valid through {memory['valid_to']}")
                if memory.get("source_message_id") is not None:
                    metadata.append(
                        f"source message #{memory['source_message_id']}"
                    )
                if memory.get("updated_at"):
                    metadata.append(f"updated {memory['updated_at']} UTC")
                if metadata:
                    line += " (" + "; ".join(metadata) + ")"
                if len(line) > MAX_STRUCTURED_MEMORY_LINE_CHARS:
                    line = (
                        line[:MAX_STRUCTURED_MEMORY_LINE_CHARS - 3].rstrip()
                        + "..."
                    )
                structured_lines.append(line)
            sections.append("\n".join(structured_lines))

        # Historical conversation context
        if time_range is not None:

            start_utc = datetime.strptime(
                time_range[0],
                "%Y-%m-%d %H:%M:%S",
            ).replace(
                tzinfo=ZoneInfo("UTC")
            )

            local_date = start_utc.astimezone(
                ZoneInfo("Asia/Kolkata")
            ).date()

            sections.append(
                "HISTORICAL CONVERSATION RECORDS\n"
                f"Requested date: {local_date.isoformat()} "
                "(India Standard Time)\n"
                "The following messages were retrieved from "
                "the requested period.\n"
                "MATCH means the message directly matched the query.\n"
                "CONTEXT means it is surrounding conversation."
            )

            if "conversation" in retrieval_errors:
                sections.append(
                    "Conversation records could not be retrieved."
                )
            else:
                history_lines = self._format_conversation_memories(
                    memories,
                    utc_label=True,
                )

                if history_lines:
                    sections.append("\n".join(history_lines))
                else:
                    sections.append(
                        "No matching conversation messages were found "
                        "in the requested period."
                    )

        # Conversation records are useful for both general and dated queries.
        if time_range is None:
            semantic_lines = self._format_conversation_memories(
                memories,
                utc_label=True,
            )

            if semantic_lines:

                sections.append(
                    "RELEVANT MEMORIES FROM PREVIOUS CONVERSATIONS\n"
                    "MATCH means a direct retrieval result.\n"
                    "CONTEXT means surrounding conversation.\n"
                    + "\n".join(semantic_lines)
                )

        context = (
            "\n\n".join(sections)
            if sections
            else "No relevant memory was found."
        )

        context = _fit_context_budget(context)

        matching_memories = [
            memory
            for memory in memories
            if memory.get("is_match")
        ]
        top_sources = [
            f"{memory.get('message_id')}:{memory.get('score', 0.0):.2f}"
            for memory in matching_memories[:3]
        ]

        injected_episodic = sum(
            line.startswith(("[MATCH] ", "[CONTEXT] "))
            for line in context.splitlines()
        )
        injected_structured = 0
        if "STRUCTURED MEMORY RECORDS\n" in context:
            structured_section = context.split(
                "STRUCTURED MEMORY RECORDS\n",
                1,
            )[1].split("\n\n", 1)[0]
            injected_structured = sum(
                line.startswith("- ") for line in structured_section.splitlines()
            )

        logger.info(
            "[MEMORY] retrieval=%.1fms episodic=%d structured=%d "
            "injected=%d errors=%s top=%s query_tokens=%d",
            (time.perf_counter() - started_at) * 1000,
            len(memories),
            len(structured_memories),
            injected_episodic + injected_structured,
            ",".join(retrieval_errors) or "none",
            ",".join(top_sources) or "none",
            len(text.split()),
        )

        return context

    # --------------------------------------------------
    # PUBLIC CONTEXT API
    # --------------------------------------------------

    def get_context(
        self,
        text: str,
        top_k: int = 20,
        min_score: float = 0.30,
        session_id=None,
    ):

        return self.build_memory_context(
            text,
            top_k=top_k,
            min_score=min_score,
            session_id=session_id,
        )

    # --------------------------------------------------
    # MEMORY INDEXING
    # --------------------------------------------------

    def index_messages(self):
        return index_all_messages(self.embedding_service)
