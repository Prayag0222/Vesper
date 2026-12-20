import json
import logging
import math
import re
from datetime import datetime, timezone
from typing import Optional


logger = logging.getLogger(__name__)


class MemoryExtractor:
    def __init__(
        self,
        ollama_client,
        *,
        extraction_model: Optional[str] = None,
        extraction_timeout_seconds: Optional[int] = None,
    ):
        self.ollama_client = ollama_client
        self.extraction_model = extraction_model
        self.extraction_timeout_seconds = extraction_timeout_seconds

    def extract(self, user_message: str):
        prompt = f"""
        You are a strict structured-memory classifier for VESPER.

        Your task is NOT to answer the user's message.

        Your ONLY task is to identify information that the user explicitly
        states about themselves or their long-term projects/relationships
        that is worth remembering across future conversations.

        The user message may contain:
        - a statement
        - a question
        - a request
        - temporary information
        - casual conversation
        - technical discussion
        - multiple statements

        ==================================================
        CORE RULE
        ==================================================

        Only create a memory when ALL of these are true:

        1. The information is explicitly stated by the user.
        2. It describes the user, a stable preference, durable goal or habit,
        long-term project, technical fact, or important person/relationship.
        3. It is likely to remain useful beyond the current conversation.
        4. It is not merely temporary, current, or conversational.

        If these conditions are not satisfied, return:

        {{"memories": []}}

        ==================================================
        NEVER STORE
        ==================================================

        NEVER create memory from:

        - Questions
        - Requests for information
        - Requests for advice
        - General knowledge
        - Explanations
        - Hypothetical statements
        - Greetings
        - Jokes
        - Casual conversation
        - Current mood
        - Current feelings
        - Current time
        - Current battery percentage
        - Today's activities
        - Tomorrow's activities
        - One-time events
        - Temporary plans
        - What the user ate today
        - What the user is doing right now
        - What the user is currently testing
        - A technical concept merely being discussed
        - Information that comes from the assistant rather than the user

        IMPORTANT:

        A technical conversation is NOT automatically a memory.

        For example, discussing JWT does NOT mean the user prefers JWT,
        uses JWT, or has a JWT project.

        Similarly, discussing Python does NOT mean Python is the user's
        preferred language.

        Only explicit user statements about themselves count.

        Explicitly stated details of the user's own project are durable
        project memories. For example, "My project uses Next.js, Express and
        PostgreSQL" describes the user's project and should be stored;
        merely discussing those technologies should not be stored.

        A request to remember something is not automatically excluded. If it
        contains an explicit durable fact or preference, store that fact. For
        example, "Remember that I prefer concise technical explanations"
        should store the stated preference. Do not store a request itself or
        infer facts that the user did not explicitly state.

        CLASSIFICATION EXAMPLES

        User: "I'm building VESPER, a local-first personal AI assistant using Ollama."
        Output: {{"memories": [{{"type": "project", "key": "vesper_project", "value": "Building VESPER, a local-first personal AI assistant using Ollama.", "confidence": 0.98, "importance": 0.9, "valid_from": null, "valid_to": null}}]}}

        User: "I prefer offline and open-source software."
        Output: {{"memories": [{{"type": "preference", "key": "software_preference", "value": "Prefers offline and open-source software.", "confidence": 0.98, "importance": 0.8, "valid_from": null, "valid_to": null}}]}}

        User: "My project uses Next.js, Express and PostgreSQL."
        Output: {{"memories": [{{"type": "project", "key": "project_technology_stack", "value": "Uses Next.js, Express and PostgreSQL.", "confidence": 0.98, "importance": 0.8, "valid_from": null, "valid_to": null}}]}}

        User: "What is the weather today?"
        Output: {{"memories": []}}

        User: "Remember that I prefer concise technical explanations."
        Output: {{"memories": [{{"type": "preference", "key": "response_style", "value": "Prefers concise technical explanations.", "confidence": 0.98, "importance": 0.8, "valid_from": null, "valid_to": null}}]}}

        ==================================================
        WHAT SHOULD BE STORED
        ==================================================

        Store stable information such as:

        - User identity facts
        - Stable preferences
        - Explicit long-term response-language preferences
        - Long-term projects
        - Durable goals and recurring habits
        - Stable technology choices for the user's projects
        - Important people and relationships
        - Persistent choices or configurations
        - Ongoing health information only when explicitly stated as durable

        Do not infer a diagnosis or retain a one-time symptom as a long-term
        health memory.

        ==================================================
        TEMPORAL RULE
        ==================================================

        If the information contains words such as:

        today
        tonight
        tomorrow
        currently
        right now
        this morning
        this evening
        at the moment

        treat it as temporary and DO NOT store it,

        UNLESS the message clearly establishes a durable fact that remains
        useful beyond that time reference.

        ==================================================
        QUESTION RULE
        ==================================================

        If the message is asking a question, return:

        {{"memories": []}}

        Do NOT turn the subject of a question into a memory.

        ==================================================
        MULTIPLE MEMORIES
        ==================================================

        One message can contain multiple independent durable facts.

        Create one memory object for each independent fact.

        Do not combine unrelated facts into one memory.

        ==================================================
        MEMORY TYPES
        ==================================================

        The type MUST be exactly one of:

        fact
        preference
        project
        person
        goal
        habit

        Do not invent other types.

        ==================================================
        KEY RULE
        ==================================================

        The key must:

        - be short
        - be lowercase
        - use snake_case
        - describe the actual fact
        - be stable enough to identify the same memory later

        ==================================================
        CONFIDENCE AND IMPORTANCE

        Include a confidence score from 0.0 to 1.0 based on how explicitly
        and unambiguously the user stated the information. Do not assign high
        confidence to an inference; this classifier should only store explicit
        statements.

        Include an importance score from 0.0 to 1.0 based on expected durable
        usefulness to future assistance. Do not use importance as confidence.

        TEMPORAL VALIDITY

        Include valid_from and valid_to. Use an ISO 8601 date or timestamp only
        when the user explicitly supplied a validity boundary; otherwise use
        null. Do not guess dates from relative language.

        ==================================================
        VALUE RULE
        ==================================================

        The value must contain ONLY the information explicitly stated
        by the user.

        NEVER invent information.

        NEVER infer a preference.

        NEVER answer the user's question yourself.

        ==================================================
        OUTPUT FORMAT
        ==================================================

        Return ONLY valid JSON.

        The root object MUST contain exactly one field:

        memories

        memories MUST always be an array.

        Each memory MUST contain exactly:

        type
        key
        value
        confidence
        importance
        valid_from
        valid_to

        If nothing qualifies as durable memory:

        {{"memories": []}}

        USER MESSAGE:

        {user_message}
        """

        try:
            messages = [
                {
                    "role": "user",
                    "content": prompt,
                }
            ]
            generate_for_task = getattr(
                self.ollama_client,
                "generate_for_task",
                None,
            )
            if callable(generate_for_task):
                response = generate_for_task(
                    messages=messages,
                    task="memory_extraction",
                    explicit_model=self.extraction_model,
                    timeout_seconds=self.extraction_timeout_seconds,
                )
            else:
                response = self.ollama_client.generate(messages=messages)
        except Exception as e:
            logger.error("[MEMORY] Extraction request failed with exception: %s", e)
            return {"memories": [], "error": "provider_failure"}

        try:
            # Clean up response: remove markdown code fences and trim whitespace
            if not isinstance(response, str):
                logger.warning("[MEMORY] Provider returned non-string response type: %s", type(response))
                return {"memories": [], "error": "invalid_format"}

            cleaned_response = self._clean_json_response(response)

            # Check if response looks like a provider error message instead of JSON
            if not cleaned_response.startswith("{"):
                logger.warning("[MEMORY] Received non-JSON response from provider: %s", cleaned_response[:100])
                return {"memories": [], "error": "invalid_format"}

            result = json.loads(cleaned_response)

            if not isinstance(result, dict):
                logger.warning(
                    "[MEMORY] Extraction returned an invalid JSON object"
                )
                raise ValueError("Extraction response must be a JSON object")

            # Relaxed validation: allow extra fields in response but require memories
            if "memories" not in result:
                raise ValueError(
                    "Extraction response must contain a memories field"
                )

            memories = result.get("memories")

            if not isinstance(memories, list):
                logger.warning(
                    "[MEMORY] Extraction response has no memories list"
                )
                raise ValueError(
                    "Extraction response must include a memories list"
                )

            valid_memories = []
            rejected_count = 0

            for memory in memories:
                if not isinstance(memory, dict):
                    logger.warning(
                        "[MEMORY] Extraction candidate skipped: expected an object"
                    )
                    rejected_count += 1
                    continue

                # Per-candidate validation: isolate failures to individual memories
                try:
                    validated_memory = self._validate_memory_candidate(memory)
                    if validated_memory is not None:
                        valid_memories.append(validated_memory)
                    else:
                        rejected_count += 1
                except ValueError as error:
                    logger.warning(
                        "[MEMORY] Extraction candidate rejected: %s | candidate=%s",
                        str(error),
                        memory
                    )
                    rejected_count += 1
                    continue

            if rejected_count > 0:
                logger.info(
                    "[MEMORY] Extraction completed: %d valid, %d rejected candidates",
                    len(valid_memories),
                    rejected_count
                )

            return {
                "memories": valid_memories,
            }

        except json.JSONDecodeError as error:
            response_str = response if isinstance(response, str) else str(response)
            logger.warning(
                "[MEMORY] Extraction returned malformed JSON | response=%s",
                response_str[:200] if len(response_str) > 200 else response_str
            )
            raise ValueError("Extraction response was not valid JSON") from error

    @staticmethod
    def _clean_json_response(response: str) -> str:
        """Clean LLM response to extract JSON from markdown or other formatting."""
        if not isinstance(response, str):
            raise ValueError("Response must be a string")

        # Remove markdown code fences (```json ... ``` or ``` ... ```)
        cleaned = re.sub(r'^```(?:json)?\s*\n?', '', response.strip())
        cleaned = re.sub(r'\n?```\s*$', '', cleaned.strip())

        # Remove leading/trailing whitespace
        cleaned = cleaned.strip()

        return cleaned

    def _validate_memory_candidate(self, memory: dict) -> dict | None:
        """
        Validate a single memory candidate independently.

        Returns validated memory dict or None if candidate should be skipped.
        Raises ValueError for invalid candidates that should be rejected.
        """
        memory_type = memory.get("type")
        key = memory.get("key")
        value = memory.get("value")

        if isinstance(memory_type, str):
            memory_type = memory_type.strip().lower()

        if memory_type not in {
            "fact",
            "preference",
            "project",
            "person",
            "goal",
            "habit",
        }:
            raise ValueError(f"Unsupported type: {memory_type}")

        if not isinstance(key, str) or not key.strip():
            raise ValueError("Invalid key")

        if not isinstance(value, str) or not value.strip():
            raise ValueError("Invalid value")

        # Validate scores - these should be per-candidate errors
        confidence = self._score(
            memory.get("confidence"),
            optional=True,
        )
        importance = self._score(memory.get("importance", 0.5))

        # Validate temporal values - these should be per-candidate errors
        valid_from = self._temporal_value(
            memory.get("valid_from"),
            "valid_from",
        )
        valid_to = self._temporal_value(
            memory.get("valid_to"),
            "valid_to",
        )

        if (
            valid_from
            and valid_to
            and self._parse_temporal_value(valid_to)
            < self._parse_temporal_value(valid_from)
        ):
            raise ValueError("valid_to precedes valid_from")

        return {
            "type": memory_type,
            "key": key.strip(),
            "value": value.strip(),
            "confidence": confidence,
            "importance": importance,
            "valid_from": valid_from,
            "valid_to": valid_to,
        }

    @staticmethod
    def _score(value, optional=False):
        if value is None and optional:
            return None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("Extraction scores must be numbers from 0 to 1")
        value = float(value)
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError("Extraction scores must be numbers from 0 to 1")
        return value

    @staticmethod
    def _temporal_value(value, field_name):
        if value is None:
            return None
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field_name} must be an ISO date/time or null")
        value = value.strip()
        try:
            MemoryExtractor._parse_temporal_value(value)
        except ValueError as error:
            raise ValueError(
                f"{field_name} must be an ISO date/time or null"
            ) from error
        return value

    @staticmethod
    def _parse_temporal_value(value):
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if parsed.tzinfo is not None:
            parsed = parsed.astimezone(timezone.utc).replace(tzinfo=None)
        return parsed
