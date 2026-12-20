"""VESPER Live Terminal Chat — terminal interface to chat with VESPER.

Usage:
    python -m app.cli_terminal_chat

Provides a live REPL where you can type orders/prompts and VESPER responds
in real time. Type 'help' for commands, 'exit' or 'quit' to leave.
"""

from __future__ import annotations

import cmd
import logging
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from app.core.assistant import VesperAssistant
from app.core.lifecycle import SingleInstanceGuard
from app.core.runtime_state import runtime_state
from app.llm.client import OllamaClient
from app.memory.service import MemoryService
from app.memory.manager import MemoryManager
from app.conversation.service import ConversationService
from app.tools.registry import registry as tool_registry, orchestrator as tool_orchestrator
from app.extensions.registry.manager import ExtensionManager
from app.extensions.registry.capability_engine import CapabilityDiscoveryEngine
from app.core.config import Settings
from app.core.personality.manager import PersonalityManager

logger = logging.getLogger("vesper.terminal_chat")


class VesperTerminalChat(cmd.Cmd):
    """Interactive terminal chat with VESPER."""

    intro = (
        "\n"
        "╔═══════════════════════════════════════════════════════════════════╗\n"
        "║                    VESPER LIVE TERMINAL CHAT                      ║\n"
        "║  Talk to VESPER directly. Type orders, questions, or prompts.    ║\n"
        "║  Commands: help | status | memory | model | tools | exit/quit    ║\n"
        "╚═══════════════════════════════════════════════════════════════════╝\n"
    )
    prompt = "You > "

    def __init__(self):
        super().__init__()
        self.edith = None
        self.llm = None
        self.memory = None
        self.memory_manager = None
        self.conversation = None
        self.personality = None
        self._initialized = False
        self._lock = threading.Lock()

    # -- lifecycle -----------------------------------------------------------

    def _ensure_initialized(self):
        if self._initialized:
            return
        try:
            guard = SingleInstanceGuard()
            if not guard.acquire():
                print("[WARN] VESPER already running; chat will connect to existing instance.")
                guard.close()

            self.memory = MemoryService()
            self.edith = VesperAssistant(
                extension_manager=None,
                capability_engine=None,
            )
            self.llm = OllamaClient(self.edith, memory_service=self.memory)
            self.memory_manager = MemoryManager(
                self.llm,
                embedding_service=self.memory.embedding_service,
            )
            self.conversation = ConversationService(self.memory, None)
            self.personality = PersonalityManager(
                structured_memory_service=self.memory.structured_memory
            )
            self._initialized = True
            print("[OK] VESPER terminal chat initialized.\n")
        except Exception as exc:
            logger.exception("Terminal chat init failed")
            print(f"[ERR] Could not initialize VESPER: {exc}")
            raise

    # -- commands ------------------------------------------------------------

    def do_help(self, arg):
        """Show available commands."""
        print(
            "\n"
            "  help          - Show this help\n"
            "  status        - Show VESPER runtime status (model, memory, tools)\n"
            "  memory        - Show recent structured memory\n"
            "  model         - Show active model and provider\n"
            "  tools         - List authorized tools\n"
            "  greet         - Play/print startup greeting\n"
            "  exit|quit     - Leave the terminal chat\n"
            "\n"
            "  Anything else is sent directly to VESPER as a prompt/order.\n"
        )

    def do_status(self, arg):
        """Show VESPER runtime status."""
        self._ensure_initialized()
        try:
            rt = runtime_state.describe()
            print("\n--- VESPER Runtime Status ---")
            print(f"  Mode: {rt.get('mode', 'unknown')}")
            print(f"  Active model: {rt.get('active_model', 'none')}")
            print(f"  Active provider: {rt.get('active_provider', 'none')}")
            print(f"  LLM available: {self.llm.is_available() if self.llm else 'unknown'}")
            print(f"  Personality: {self.personality.identity.name if self.personality else 'unknown'}")
            print("---------------------------\n")
        except Exception as exc:
            print(f"[ERR] Status check failed: {exc}")

    def do_memory(self, arg):
        """Show recent structured memory."""
        self._ensure_initialized()
        try:
            memories = self.memory.structured_memory.get_all(include_history=False)
            print("\n--- Recent Structured Memory ---")
            if not memories:
                print("  (none)")
            for m in memories[:10]:
                print(f"  [{m.get('type')}] {m.get('key')} = {m.get('value')[:100]}")
                if m.get('confidence') is not None:
                    print(f"      confidence={m['confidence']:.2f} importance={m.get('importance', 0):.2f}")
            print("-------------------------------\n")
        except Exception as exc:
            print(f"[ERR] Memory read failed: {exc}")

    def do_model(self, arg):
        """Show active model and provider."""
        self._ensure_initialized()
        try:
            print("\n--- Active Model ---")
            try:
                provider = runtime_state.active_provider()
                model = runtime_state.active_model()
            except Exception:
                provider = model = "unknown"
            print(f"  Provider: {provider}")
            print(f"  Model: {model}")
            print(f"  LLM available: {self.llm.is_available() if self.llm else 'unknown'}")
            print("--------------------\n")
        except Exception as exc:
            print(f"[ERR] Model info failed: {exc}")

    def do_tools(self, arg):
        """List authorized tools."""
        self._ensure_initialized()
        try:
            schemas = tool_orchestrator.authorized_schemas("", limit=50)
            print(f"\n--- Authorized Tools ({len(schemas)}) ---")
            for s in schemas:
                fn = s.get("function", {})
                name = fn.get("name", "?")
                desc = fn.get("description", "")[:80]
                print(f"  {name}: {desc}")
            print("----------------------------\n")
        except Exception as exc:
            print(f"[ERR] Tool list failed: {exc}")

    def do_greet(self, arg):
        """Print the startup greeting."""
        self._ensure_initialized()
        try:
            greeting = self.personality.get_startup_greeting()
            print(f"\nVESPER: {greeting}\n")
        except Exception as exc:
            print(f"[ERR] Greeting failed: {exc}")

    def do_exit(self, arg):
        """Leave the terminal chat."""
        print("\nGoodbye, Sir. VESPER terminal chat ending.\n")
        return True

    do_quit = do_exit

    # -- default: send prompt to VESPER -------------------------------------

    def default(self, line):
        """Send any non-command input to VESPER as a prompt."""
        text = str(line or "").strip()
        if not text:
            return
        self._ensure_initialized()
        print("\nVESPER > ", end="", flush=True)
        try:
            start = time.perf_counter()
            response = self.edith.respond(
                self.conversation,
                self.llm,
                self.memory_manager,
                text,
            )
            elapsed = (time.perf_counter() - start) * 1000
            print(response.strip())
            print(f"[responded in {elapsed:.0f} ms]\n")
        except Exception as exc:
            logger.exception("Terminal chat response failed")
            print(f"[ERR] VESPER response failed: {exc}\n")

    def postloop(self):
        print("\n[VESPER terminal chat closed.]")


def main():
    logging.basicConfig(
        level=logging.WARNING,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    try:
        chat = VesperTerminalChat()
        chat.cmdloop()
    except KeyboardInterrupt:
        print("\n\nInterrupted by user. Goodbye, Sir.\n")
    except Exception as exc:
        logger.exception("Terminal chat fatal error")
        print(f"\n[FATAL] {exc}\n")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
