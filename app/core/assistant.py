from app.core.personality.identity import VESPER_IDENTITY
from app.core.runtime_state import runtime_state
from app.core.orchestration_controller import OrchestrationController
from app.core.lifecycle_models import TaskStatus
from datetime import datetime, timezone
import time
import logging
import re
from app.agents.execution_engine import ExecutionEngine
from app.environment import (
    ContextAssembler, EnvironmentInventory, RequestUnderstandingService,
)

logger = logging.getLogger(__name__)


def _sample_resource_metrics():
    try:
        import psutil
        return {
            "vesper_process_rss_bytes": psutil.Process().memory_info().rss,
            "system_available_memory_bytes": psutil.virtual_memory().available,
        }
    except (ImportError, OSError):
        return None


class VesperAssistant:
    """VESPER's core conversational interface.

    Integrates memory, runtime state, and inference while enforcing
    security boundaries and component isolation.
    """

    def __init__(
        self,
        extension_manager=None,
        capability_engine=None,
        memory_service=None,
        runtime_state_manager=None,
        orchestration_controller=None,
        request_understanding_service=None,
        environment_inventory=None,
        context_assembler=None,
        execution_engine=None,
    ):
        self.name = "VESPER"
        self.creator = "Prayag"
        self.administrator = "Prayag"
        self.identity = VESPER_IDENTITY
        self.extension_manager = extension_manager
        self.capability_engine = capability_engine
        # Injected dependencies for testability and explicit integration
        self.memory_service = memory_service
        self.runtime_state = runtime_state_manager or runtime_state
        self.orchestration_controller = orchestration_controller or OrchestrationController()
        self.request_understanding_service = request_understanding_service or RequestUnderstandingService()
        self.environment_inventory = environment_inventory or EnvironmentInventory()
        self.context_assembler = context_assembler or ContextAssembler()
        self.execution_engine = execution_engine or ExecutionEngine(
            orchestration_controller=self.orchestration_controller
        )

    def get_identity(self):
        return {
            "name": self.name,
            "creator": self.creator,
            "administrator": self.administrator,
        }

    def get_memory_context(self, user_input: str, memory_service=None, session_id=None) -> str:
        """Centralized and secured memory context retrieval."""
        service = self.memory_service or memory_service
        if not service:
            return "Memory service unavailable."
        try:
            if session_id is not None:
                return service.get_context(user_input, session_id=session_id)
            return service.get_context(user_input)
        except TypeError:
            # Injected/test services may not accept session_id yet.
            return service.get_context(user_input)
        except Exception as e:
            logger.warning(f"Memory retrieval failed: {e}")
            return "Memory lookup temporarily unavailable."

    def _process_memory_instruction(
        self, user_input, memory_content, memory_manager, conversation,
        source_reference=None,
    ) -> bool:
        """Store a conversational memory instruction; return True only on confirmed persistence."""
        if memory_manager is None:
            logger.warning("Memory instruction ignored: no memory_manager available")
            return False
        service = getattr(memory_manager, "structured_memory", None)
        if service is None:
            logger.warning("Memory instruction ignored: structured_memory unavailable")
            return False
        content = str(memory_content or "").strip()[:500] or str(user_input).strip()[:500]
        # Derive a stable key from the instruction so a repeated instruction updates
        # in place instead of accumulating duplicates.
        key = "instruction_" + "".join(
            character if character.isalnum() else "_"
            for character in content.casefold()[:80]
        ).strip("_")
        lifetime_low = str(user_input).casefold()
        is_one_shot = (
            "next turn" in lifetime_low
            or "one shot" in lifetime_low
            or "one-shot" in lifetime_low
        )
        session_id = getattr(conversation, "session_id", None)
        try:
            memory_id = service.remember(
                "preference", key, content,
                importance=0.8, confidence=0.9,
                source_message_id=source_reference if isinstance(source_reference, int) else None,
                valid_from=datetime.now(timezone.utc).date().isoformat(),
                valid_to=datetime.now(timezone.utc).date().isoformat() if is_one_shot else None,
                session_id=session_id,
            )
        except Exception as error:
            sanitized = self._sanitize_error_for_logging(error)
            logger.error(f"Memory instruction storage failed: {sanitized}")
            return False
        # Confirm persistence with an independent read before acknowledging success.
        try:
            found = service.find("preference", key, session_id=session_id)
        except Exception:
            found = None
        return bool(memory_id and found)

    def get_self_description(self):
        """Dynamically include active model info in self-description."""
        active_model = self.runtime_state.active_model()
        return (
            f"I am {self.name}, a personal AI assistant "
            f"powered by {active_model}. "
            f"I was created and administered by {self.creator}."
        )

    def get_runtime_info(self) -> dict:
        """Structured runtime view from the authoritative state manager."""
        return self.runtime_state.describe()

    def check_capability(self, capability: str) -> bool:
        """Check if VESPER has the requested capability."""
        if self.capability_engine:
            return self.capability_engine.check_capability_exists(capability)
        return False

    def _sanitize_error_for_logging(self, error: Exception) -> str:
        """Remove sensitive data from error messages before logging."""
        error_str = str(error)
        # Redact common credential patterns
        error_str = re.sub(r'(api[_-]?key|token|secret|password)["\']?\s*[:=]\s*["\']?\w+',
                          r'\1="[REDACTED]"', error_str, flags=re.IGNORECASE)
        error_str = re.sub(r'Bearer\s+\w+', 'Bearer [REDACTED]', error_str)
        return error_str

    def _instruction_key(self, content: str) -> str:
        """Derive a stable key for a memory instruction so repeats update in place."""
        return "instruction_" + "".join(
            character if character.isalnum() else "_"
            for character in content.casefold()[:80]
        ).strip("_")

    def _consume_instruction(self, memory_content: str, memory_manager, conversation) -> bool:
        """Mark a one-shot memory instruction as consumed after successful use."""
        if memory_manager is None:
            return False
        service = getattr(memory_manager, "structured_memory", None)
        if service is None:
            return False
        key = self._instruction_key(str(memory_content or "").strip())
        session_id = getattr(conversation, "session_id", None)
        try:
            count = service.consume("preference", key, session_id=session_id)
        except Exception as error:
            logger.warning(f"One-shot memory consumption failed: {error}")
            return False
        return count > 0

    def _instruction_key_from_context_line(self, line: str) -> str | None:
        """Extract an instruction key from a structured-memory context line if present."""
        if not line or "instruction_" not in line.lower():
            return None
        import re as _re
        match = _re.search(r"instruction_[a-z0-9_]+", line, _re.IGNORECASE)
        if match:
            return match.group(0).casefold()
        return None

    def _is_trivial_turn(self, user_input: str, understanding) -> bool:
        """Return True for short conversational turns that should skip extraction.

        Trivial turns are greetings, acknowledgements, and other brief
        conversational exchanges with no explicit memory instruction, no steps,
        and no complexity — i.e. ordinary chit-chat that doesn't create durable
        facts (directive §Workstream 1 §2.6, §2.11).
        """
        if understanding.is_memory_instruction:
            return False
        if understanding.ambiguous or understanding.is_complex:
            return False
        words = len(str(user_input or "").split())
        return words <= 6

    def respond_stream(
        self,
        conversation,
        llm,
        memory_manager,
        user_input,
        *,
        cancel_event=None,
    ):
        started_monotonic = time.perf_counter()
        started_at = datetime.now(timezone.utc).isoformat()
        resource_before = _sample_resource_metrics()
        conversation.wait_for_persistence()

        pending_result = self.execution_engine.handle_confirmation(user_input)
        if pending_result is not None:
            response = pending_result.get("message") or pending_result.get("detail") or pending_result.get("status", "Request processed")
            yield str(response)
            return
        resume_match = re.fullmatch(r"\s*resume\s+task\s+([A-Za-z0-9-]{1,64})\s*", str(user_input), re.I)
        if resume_match:
            result = self.execution_engine.resume(resume_match.group(1), llm=llm)
            if result.get("status") == "awaiting_authorization":
                command = result.get("confirmation_command", f"confirm {result.get('confirmation_id')}")
                response = f"Approval required. Reply `{command}` to continue, or `reject {result.get('confirmation_id')}`."
            else:
                response = result.get("detail", "Task resume attempt finished.")
            yield str(response)
            return

        # Use injected memory service for consistent context retrieval
        memory_context = self.get_memory_context(
            user_input,
            getattr(conversation, "memory_service", None),
            session_id=getattr(conversation, "session_id", None),
        )
        understanding = self.request_understanding_service.understand(user_input, llm)

        # Start orchestration task
        task = self.orchestration_controller.start_task(user_input)
        self.orchestration_controller.update_task_status(task, TaskStatus.RUNNING)
        logger.info(f"Orchestration task {task.task_id} initiated.")

        source_reference = conversation.add_user_message(user_input)
        messages = conversation.build_messages()
        assistant_reference = None

        response_parts = []
        response_status = "failed"
        task_outcome = "unknown"
        error_type = None
        managed_execution = False

        try:
            if understanding.ambiguous and understanding.clarification_question:
                response = understanding.clarification_question
                response_status = "generated"
                task_outcome = "awaiting_clarification"
                response_parts.append(response)
                self.orchestration_controller.update_task_status(task, TaskStatus.AWAITING_CLARIFICATION)
                yield response
                return

            # Process conversational memory instructions (remember/always/never/etc.)
            # before any action or Planner routing so they are stored, not executed.
            if understanding.is_memory_instruction and understanding.memory_content:
                saved = self._process_memory_instruction(
                    user_input, understanding.memory_content, memory_manager,
                    conversation, source_reference,
                )
                if saved:
                    response = "Got it. I'll remember that."
                else:
                    response = "I couldn't store that instruction right now."
                response_status = "generated"
                task_outcome = "completed"
                response_parts.append(response)
                self.orchestration_controller.update_task_status(task, TaskStatus.COMPLETED)
                yield response
                return

            environment_context = ""
            if understanding.context_kind != "general":
                snapshot = self.environment_inventory.snapshot()
                environment_context = self.context_assembler.assemble(understanding, snapshot)
            # Routing decision (T07-1):
            # - Ordinary conversation (no steps) → direct LLM response via
            #   generate_stream. generate_stream may still use native tool
            #   calling if the model returns tool calls.
            # - Simple action or bounded dependent sequence (steps present,
            #   with or without dependencies) → native tool calling via
            #   generate_stream. The model's observation loop inside
            #   OllamaClient handles multi-turn tool execution, including
            #   dependent sequences such as "open Notepad, create a file,
            #   write Hello World".
            # - Complex/open-ended task (is_complex set by request
            #   understanding) → Planner / ExecutionEngine with verification
            #   and checkpoints. Step count, dependency presence, and regex
            #   matching alone do not trigger Planner (T-07 plan §3.2, §5.2).
            # Dependencies describe execution order, not task complexity.
            if understanding.is_complex:
                managed_execution = True
                result = self.execution_engine.run(
                    understanding.goal, llm=llm, context=environment_context,
                    task=task,
                )
                task_outcome = result.get("task_outcome", "unknown")
                task.metadata["experience"] = result
                response = result.get("detail", "")
                if result.get("status") == "awaiting_authorization":
                    token = result.get("confirmation_id")
                    command = result.get("confirmation_command", f"confirm {token}")
                    response = f"Approval required. Reply `{command}` to continue, or `reject {token}`."
                response = response or "Task finished."
                response_status = "generated"
                response_parts.append(response)
                yield response
                return
            try:
                if cancel_event is not None:
                    stream = llm.generate_stream(
                        messages,
                        memory_context=memory_context,
                        environment_context=environment_context,
                        task="response",
                        cancel_event=cancel_event,
                    )
                else:
                    stream = llm.generate_stream(
                        messages,
                        memory_context=memory_context,
                        environment_context=environment_context,
                        task="response",
                    )
            except TypeError as error:
                # Existing injected/test clients may implement the legacy interface.
                if not any(
                    name in str(error)
                    for name in ("environment_context", "task", "cancel_event")
                ):
                    raise
                try:
                    stream = llm.generate_stream(messages, memory_context=memory_context,
                                                 environment_context=environment_context)
                except TypeError as legacy_error:
                    if "environment_context" not in str(legacy_error):
                        raise
                    stream = llm.generate_stream(messages, memory_context=memory_context)
            try:
                for chunk in stream:
                    if cancel_event is not None and cancel_event.is_set():
                        response_status = "cancelled"
                        break
                    if chunk:
                        response_status = "generated"
                        response_parts.append(chunk)
                        yield chunk
                if cancel_event is not None and cancel_event.is_set():
                    response_status = "cancelled"
            finally:
                if hasattr(stream, "close"):
                    try:
                        stream.close()
                    except Exception:
                        pass
        except Exception as error:
            response_status = "failed"
            error_type = type(error).__name__
            sanitized = self._sanitize_error_for_logging(error)
            logger.error(f"LLM generation failed: {sanitized}")
            raise
        finally:
            ended_at = datetime.now(timezone.utc).isoformat()
            resource_after = _sample_resource_metrics()
            resource_metrics = None
            if resource_before is not None and resource_after is not None:
                resource_metrics = {
                    "vesper_process_rss_delta_bytes": resource_after["vesper_process_rss_bytes"] - resource_before["vesper_process_rss_bytes"],
                    "system_available_memory_delta_bytes": resource_after["system_available_memory_bytes"] - resource_before["system_available_memory_bytes"],
                }

            # Handle orchestration status completion
            if managed_execution:
                pass
            elif task.status in {TaskStatus.AWAITING_CLARIFICATION, TaskStatus.AWAITING_AUTHORIZATION,
                                 TaskStatus.PAUSED, TaskStatus.PARTIALLY_COMPLETED,
                                 TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.CANCELLED}:
                pass
            elif response_status == "cancelled":
                self.orchestration_controller.update_task_status(task, TaskStatus.CANCELLED)
            elif response_status == "generated":
                self.orchestration_controller.update_task_status(task, TaskStatus.COMPLETED)
            else:
                self.orchestration_controller.update_task_status(task, TaskStatus.FAILED, error=error_type)

            response = "".join(response_parts).strip()
            # Consume one-shot instructions that were successfully used in this turn.
            if response_status == "generated" and response:
                try:
                    session_id = getattr(conversation, "session_id", None)
                    service = getattr(memory_manager, "structured_memory", None)
                    if service is not None and memory_context:
                        for line in memory_context.splitlines():
                            key = self._instruction_key_from_context_line(line)
                            if key:
                                service.consume("preference", key, session_id=session_id)
                except Exception as error:
                    logger.warning(f"One-shot memory consumption failed: {error}")
            if response and response_status != "cancelled":
                assistant_reference = conversation.add_assistant_message(response)
            # Directive §Workstream 1 §2.6/§2.11: do not run expensive memory
            # extraction on trivial conversational turns (greetings, short
            # acknowledgements). Extraction only runs for substantive turns or
            # when a memory instruction was explicitly processed (those return
            # early above, so reaching here means is_memory_instruction is False).
            if not self._is_trivial_turn(user_input, understanding):
                conversation.process_user_memory(
                    user_input,
                    memory_manager,
                    source_reference=source_reference,
                )
            record = getattr(conversation, "record_experience", None)
            if callable(record):
                try:
                    try:
                        model_provider = self.runtime_state.active_provider()
                        model_name = self.runtime_state.active_model()
                    except Exception:
                        model_provider = model_name = None
                    outcome_evidence = None
                    if task_outcome in {"succeeded", "failed", "partially_succeeded"}:
                        outcome_evidence = getattr(task, "metadata", {}).get("experience", {}).get("outcome_evidence")
                    if (
                        task_outcome != "unknown"
                        and (
                            not isinstance(outcome_evidence, dict)
                            or not str(outcome_evidence.get("source", "")).strip()
                            or outcome_evidence.get("verified") is not True
                        )
                    ):
                        # ExperienceStore requires verified outcome_evidence for
                        # non-unknown outcomes; downgrade unverified turns to
                        # "unknown" so valid records are persisted without error.
                        task_outcome = "unknown"
                        outcome_evidence = None
                    record({
                        "session_id": conversation.session_id,
                        "user_message_id": source_reference,
                        "assistant_message_id": assistant_reference,
                        "started_at": started_at,
                        "ended_at": ended_at,
                        "duration_ms": (time.perf_counter() - started_monotonic) * 1000,
                        "response_status": response_status,
                        "task_outcome": task_outcome,
                        "error_type": error_type,
                        "task_id": task.task_id,
                        "model_provider": model_provider,
                        "model_name": model_name,
                        "agent_name": "execution_engine" if managed_execution else None,
                        "strategy_name": "sequential_plan" if managed_execution else None,
                        "tool_names": getattr(task, "metadata", {}).get("experience", {}).get("tool_names", []),
                        "execution_evidence": getattr(task, "metadata", {}).get("experience", {}).get("execution_evidence"),
                        "recovery_attempts": getattr(task, "metadata", {}).get("experience", {}).get("recovery_attempts", 0),
                        "outcome_evidence": outcome_evidence,
                        "resource_metrics": resource_metrics,
                    })
                except Exception:
                    pass

    def respond(
        self,
        conversation,
        llm,
        memory_manager,
        user_input,
    ):
        return "".join(
            self.respond_stream(
                conversation,
                llm,
                memory_manager,
                user_input,
            )
        ).strip()


EdithAssistant = VesperAssistant
