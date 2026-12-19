import re
import queue
import threading
import logging
from contextlib import ExitStack
from pathlib import Path
import psutil

import webview

from app.core.commands import (
    is_hibernate_command,
    is_shutdown_command,
    is_sleep_command,
)
from app.core.config import Settings
from app.core.lifecycle import ApplicationLifecycle, SingleInstanceGuard
from app.core.personality.manager import PersonalityManager
from app.core.runtime_state import runtime_state
from app.llm.model_manager import get_manager
from app.ui.system_tray import EdithSystemTray
from app.llm.client import OllamaClient
from app.conversation.service import ConversationService
from app.core.assistant import EdithAssistant
from app.extensions.registry.manager import ExtensionManager
from app.extensions.registry.capability_engine import CapabilityDiscoveryEngine
from app.memory.service import MemoryService
from app.memory.manager import MemoryManager
from app.memory.workers.worker_manager import BackgroundMemoryWorker
from app.tools.registry import registry as tool_registry, orchestrator as tool_orchestrator
from app.proactive import ProactiveService, ProactiveWorker
from app.proactive.service import validate_user_consent_message
from app.core.events import EventType, event_bus

from app.voice.providers.registry import (
    build_default_stt_registry,
    build_default_tts_registry,
)
from app.voice.tts import SpeechChunk, TextToSpeech
from app.voice_v2.engine import VoiceEngine

from app.ui.desktop_window import EdithDesktopWindow
from app.ui.state_manager import EdithUIController


# --------------------------------------------------
# LOGGING
# --------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

logger = logging.getLogger(__name__)

SPEECH_MAX_BUFFER_CHARS = 120


# --------------------------------------------------
# TEXT-TO-SPEECH CHUNKING
# --------------------------------------------------

def extract_speech_chunks(buffer: str, final: bool = False):
    """
    Split streamed LLM output into manageable TTS chunks.
    """

    chunks = []

    if final:

        if buffer.strip():
            chunks.append(buffer.strip())

        return chunks, ""

    while buffer:

        match = re.search(
            r"""[.!?]["')\]]*\s+""",
            buffer,
        )

        if match:

            chunk = buffer[:match.end()].strip()
            buffer = buffer[match.end():]

            if chunk:
                chunks.append(chunk)

            continue

        # Split long text at a word boundary to avoid
        # excessive delay before Piper receives text.
        if len(buffer) >= SPEECH_MAX_BUFFER_CHARS:

            split_at = buffer.rfind(" ", 0, SPEECH_MAX_BUFFER_CHARS)

            if split_at > 0:

                chunks.append(
                    buffer[:split_at].strip()
                )

                buffer = buffer[split_at + 1:]

                continue

        break

    return chunks, buffer


# --------------------------------------------------
# TTS WORKER
# --------------------------------------------------

def speech_worker(tts, speech_queue, on_speech_progress=None, cancel_event=None):

    """
    Run Piper in a separate thread.

    This keeps speech synthesis and playback independent
    of the main LLM generation loop.
    """

    try:

        tts.speak_stream(
            speech_queue,
            on_speech_progress=on_speech_progress,
            cancel_event=cancel_event,
        )

    except Exception:

        logger.exception("TTS worker failed")


def play_startup_greeting_once(
    tts,
    voice,
    desktop,
    tray,
    greeting,
    greeting_played,
):
    if greeting_played.is_set():
        return False

    if not voice.get_stats().get("running"):
        raise RuntimeError("Microphone is not ready for the startup greeting.")

    if not tray.is_ready:
        raise RuntimeError("VESPER tray icon is not ready for the startup greeting.")

    if not desktop._ready.wait(timeout=desktop.BRIDGE_TIMEOUT):
        greeting_played.set()
        logger.warning(
            "Startup greeting skipped because the VESPER UI bridge is not ready"
        )
        return False

    if not str(greeting).strip():
        greeting_played.set()
        logger.info("VESPER startup greeting is disabled")
        return False

    greeting_played.set()
    try:
        tts.speak(greeting)
    except Exception:
        logger.exception("VESPER startup greeting failed")
        return False

    return True


def system_monitor(extension_manager, capability_engine, lifecycle, stop_event=None):
    stop_event = stop_event or threading.Event()
    while not stop_event.is_set() and not lifecycle.is_shutting_down:
        try:
            cpu = psutil.cpu_percent(interval=1)
            mem = psutil.virtual_memory().percent
            runtime_state.update_resource_status(cpu, mem)
            for ext_id in extension_manager.registry.keys():
                runtime_state.update_extension_status(
                    ext_id, {"active": ext_id in extension_manager.loaded_extensions}
                )
        except Exception:
            logger.exception("VESPER system monitor iteration failed")
        if stop_event.wait(10):
            break

def run_assistant(
    edith,
    llm,
    conversation,
    voice,
    tts,
    memory_manager,
    ui,
    lifecycle,
    request_shutdown,
):

    while not lifecycle.is_shutting_down:

        # ----------------------------------------------
        # SLEEP / WAKE MODE
        # ----------------------------------------------

        print("\n[READY] Waiting for wake word...")

        if not voice.wait_for_wake_word():
            continue

        if not lifecycle.activate():
            return

        print("[WAKE] Wake word detected.")

        # Show the popup and enter listening state.
        ui.activate("LISTENING")

        # ----------------------------------------------
        # CONTINUOUS CONVERSATION MODE
        # ----------------------------------------------

        while True:

            result = voice.listen()

            # ------------------------------------------
            # IDLE TIMEOUT
            # ------------------------------------------

            if result is None:

                print(
                    "[SLEEP] Conversation ended. "
                    "Waiting for wake word.\n"
                )

                # Hide the popup without stopping VESPER.
                ui.sleep()
                lifecycle.sleep()

                break

            user_input = result.get("text", "").strip()

            if not user_input:

                print(
                    "[LISTEN] No usable transcription. "
                    "Listening again."
                )

                voice.prepare_for_next_turn()

                ui.set_state("LISTENING")

                continue

            print(f"You: {user_input}")
            lifecycle.note_interaction()

            # ------------------------------------------
            # SLEEP COMMAND
            # ------------------------------------------

            if is_sleep_command(user_input):

                print(
                    "[SLEEP] VESPER is waiting for the wake word."
                )

                voice.return_to_wake_word_mode()
                lifecycle.sleep()
                ui.sleep()

                break

            # ------------------------------------------
            # HIBERNATE COMMAND
            # ------------------------------------------

            if is_hibernate_command(user_input):

                print("[HIBERNATE] Releasing the Whisper model cache.")

                voice.return_to_wake_word_mode()
                lifecycle.sleep()
                ui.sleep()
                try:
                    lifecycle.hibernate_now()
                except Exception:
                    logger.warning(
                        "Manual hibernation failed; VESPER remains in wake-word mode."
                    )

                break

            # ------------------------------------------
            # SHUTDOWN COMMAND
            # ------------------------------------------

            if is_shutdown_command(user_input):

                print("VESPER: Goodbye.")

                ui.activate("SPEAKING")

                try:
                    tts.speak("Goodbye.")

                finally:
                    request_shutdown()

                return

            # ------------------------------------------
            # THINKING
            # ------------------------------------------

            print("[THINK] Thinking...")

            ui.set_state("THINKING")

            speech_queue = queue.Queue()

            turn_cancel_event = threading.Event()
            worker = threading.Thread(
                target=speech_worker,
                args=(
                    tts,
                    speech_queue,
                    ui.desktop.set_speech_progress,
                    turn_cancel_event,
                ),
                name="EDITH-TTS-Worker",
                daemon=True,
            )

            worker.start()

            print("VESPER: ", end="", flush=True)

            ui.desktop.clear_response()

            speech_buffer = ""
            response_text = ""
            speech_cursor = 0
            speaking_started = False

            try:

                # Generate LLM response incrementally.
                for chunk in edith.respond_stream(
                    conversation,
                    llm,
                    memory_manager,
                    user_input,
                    cancel_event=turn_cancel_event,
                ):
                    if turn_cancel_event.is_set():
                        break

                    print(chunk, end="", flush=True)
                    response_text += chunk

                    ui.desktop.append_response(chunk)

                    speech_buffer += chunk

                    ready_chunks, speech_buffer = extract_speech_chunks(
                        speech_buffer
                    )

                    for speech_chunk in ready_chunks:

                        # Change to SPEAKING when the first
                        # speech chunk is ready for Piper.
                        if not speaking_started:

                            ui.set_state("SPEAKING")
                            speaking_started = True

                        speech_start = response_text.find(
                            speech_chunk,
                            speech_cursor,
                        )
                        if speech_start < 0:
                            speech_start = speech_cursor
                        speech_end = speech_start + len(speech_chunk)
                        speech_queue.put(
                            SpeechChunk(
                                speech_chunk,
                                speech_start,
                                speech_end,
                            )
                        )
                        speech_cursor = speech_end

                # Send remaining response text to Piper.
                remaining_chunks, _ = extract_speech_chunks(
                    speech_buffer,
                    final=True,
                )

                for speech_chunk in remaining_chunks:

                    if not speaking_started:

                        ui.set_state("SPEAKING")
                        speaking_started = True

                    speech_start = response_text.find(
                        speech_chunk,
                        speech_cursor,
                    )
                    if speech_start < 0:
                        speech_start = speech_cursor
                    speech_end = speech_start + len(speech_chunk)
                    speech_queue.put(
                        SpeechChunk(
                            speech_chunk,
                            speech_start,
                            speech_end,
                        )
                    )
                    speech_cursor = speech_end

                print("\n")

            finally:
                # Tell Piper that response generation is complete.
                speech_queue.put(None)

                # Wait until queued speech is processed.
                speech_queue.join()

                worker.join()

            # ------------------------------------------
            # PREPARE NEXT TURN
            # ------------------------------------------

            voice.prepare_for_next_turn()

            # VESPER is ready for another user utterance.
            ui.set_state("LISTENING")


# --------------------------------------------------
# APPLICATION RUNTIME
# --------------------------------------------------

def assistant_runtime(
    edith,
    llm,
    conversation,
    voice,
    tts,
    memory_manager,
    ui,
    lifecycle,
    desktop,
    tray,
    startup_greeting,
    greeting_played,
    request_shutdown,
):

    """
    Runs EDITH's backend independently of the GUI event loop.

    pywebview owns the main thread.
    The assistant runs in a background thread.
    """

    try:
        play_startup_greeting_once(
            tts,
            voice,
            desktop,
            tray,
            startup_greeting,
            greeting_played,
        )

        run_assistant(
            edith,
            llm,
            conversation,
            voice,
            tts,
            memory_manager,
            ui,
            lifecycle,
            request_shutdown,
        )

    except Exception:

        logger.exception("EDITH encountered an unexpected error")

    finally:
        request_shutdown()


# --------------------------------------------------
# APPLICATION ENTRY POINT
# --------------------------------------------------

def create_voice_subsystems():
    """Construct production TTS and STT subsystems backed by provider registries."""

    tts_registry = build_default_tts_registry()
    tts = TextToSpeech(tts_registry=tts_registry)
    stt_registry = build_default_stt_registry()
    voice = VoiceEngine(stt_registry=stt_registry)
    return tts, voice, tts_registry, stt_registry


def main():

    instance_guard = SingleInstanceGuard()
    if not instance_guard.acquire():
        logger.warning("EDITH is already running; ignoring duplicate launch.")
        print("VESPER is already running.")
        return

    with ExitStack() as cleanup:
        cleanup.callback(instance_guard.close)

        extension_manager = ExtensionManager(
            str(Path(__file__).resolve().parent / "extensions"),
            str(
                Path(Settings.EDITH_DB_PATH).parent
                / "extension_registry.json"
            ),
        )

        capability_engine = CapabilityDiscoveryEngine(
            tool_registry,
            extension_manager,
            permission_manager=tool_orchestrator.permissions,
        )

        edith = EdithAssistant(
            extension_manager=extension_manager,
            capability_engine=capability_engine,
        )
        model_manager = get_manager()
        # Ensure failover is initialized within the manager context
        model_manager.state.inventory # Accessing inventory to trigger any potential lazy-init if needed

        memory = MemoryService()
        llm = OllamaClient(edith, memory_service=memory)
        personality = PersonalityManager(structured_memory_service=memory.structured_memory)

        memory_manager = MemoryManager(
            llm,
            embedding_service=memory.embedding_service,
        )

        memory_worker = BackgroundMemoryWorker(
            memory,
            memory_manager,
            llm,
        )
        cleanup.callback(memory_worker.close)

        proactive_worker = ProactiveWorker(ProactiveService(
            orchestrator=tool_orchestrator,
            consent_validator=validate_user_consent_message,
            subscribe_events=True,
        ))
        proactive_worker.start()
        cleanup.callback(proactive_worker.close)

        conversation = ConversationService(
            memory,
            memory_worker,
        )

        desktop = EdithDesktopWindow()
        cleanup.callback(desktop.close)
        desktop.create()

        ui = EdithUIController(desktop)
        cleanup.callback(ui.close)

        tray = None

        def update_tray_status(mode):
            if tray is not None:
                tray.set_status(mode)

        tts, voice, tts_registry, stt_registry = create_voice_subsystems()
        cleanup.callback(tts.close)
        cleanup.callback(voice.close)

        lifecycle = ApplicationLifecycle(
            Settings.HIBERNATE_AFTER_SECONDS,
            voice.hibernate,
            on_mode_change=update_tray_status,
        )
        cleanup.callback(lifecycle.shutdown)
        system_monitor_stop = threading.Event()

        def request_shutdown():
            system_monitor_stop.set()
            lifecycle.shutdown()
            ui.close()

        cleanup.callback(request_shutdown)

        tray = EdithSystemTray(
            Settings.TRAY_ICON_PATH,
            open_ui=desktop.show,
            hide_ui=desktop.hide,
            exit_application=request_shutdown,
            initial_status=lifecycle.mode,
        )
        cleanup.callback(tray.stop)

        def show_proactive_suggestion(event):
            if tray is not None:
                tray.notify(event.data.get("title", "VESPER suggestion"),
                            event.data.get("message", "A scheduled suggestion is ready."))

        event_bus.subscribe(EventType.PROACTIVE_SUGGESTION, show_proactive_suggestion)

        voice.start()
        if not voice.get_stats().get("running"):
            raise RuntimeError("VESPER microphone stream did not start.")
        lifecycle.start()
        tray.start()

        # ----------------------------------------------
        # STARTUP STATUS
        # ----------------------------------------------

        greeting = personality.get_startup_greeting()
        print(f"VESPER startup greeting: {greeting}")

        if llm.is_available():

            print("VESPER is ready — Local AI: Online\n")

        else:

            print("VESPER is ready — Local AI: Offline\n")

        print("Continuous Conversation Mode enabled.")
        print("Say 'Hey VESPER' to start.")
        print("Say 'sleep', 'stop', or 'go to sleep' to wait.")
        print("Say 'hibernate' to release the Whisper model.")
        print("Say 'exit' to stop VESPER.\n")

        greeting_played = threading.Event()

        # ----------------------------------------------
        # START SYSTEM MONITOR
        # ----------------------------------------------

        system_monitor_thread = threading.Thread(
            target=system_monitor,
            args=(
                extension_manager,
                capability_engine,
                lifecycle,
                system_monitor_stop,
            ),
            name="EDITH-System-Monitor",
            daemon=True,
        )
        system_monitor_thread.start()

        def stop_system_monitor():
            system_monitor_stop.set()
            if system_monitor_thread.is_alive():
                system_monitor_thread.join(timeout=3)

        cleanup.callback(stop_system_monitor)

        # ----------------------------------------------
        # START ASSISTANT THREAD
        # ----------------------------------------------

        assistant_thread = threading.Thread(
            target=assistant_runtime,
            args=(
                edith,
                llm,
                conversation,
                voice,
                tts,
                memory_manager,
                ui,
                lifecycle,
                desktop,
                tray,
                greeting,
                greeting_played,
                request_shutdown,
            ),
            name="EDITH-Assistant",
            daemon=True,
        )

        assistant_started = False
        try:
            assistant_thread.start()
            assistant_started = True

            # pywebview manages the main GUI thread.
            webview.start()

        finally:
            request_shutdown()
            if assistant_started:
                try:
                    if assistant_thread.is_alive():
                        voice.close()
                finally:
                    assistant_thread.join()


# --------------------------------------------------
# ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":
    main()
