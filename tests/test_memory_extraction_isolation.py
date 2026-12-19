from pathlib import Path

import sys
import unittest
from unittest.mock import Mock, patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import json

from app.core.config import settings
from app.memory.extractor import MemoryExtractor
from app.memory.manager import MemoryManager


class _StubLLM:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def generate_for_task(self, messages, task, **kwargs):
        self.calls.append({"task": task, **kwargs})
        return self.response

    def generate(self, messages):
        return self.response


class MemoryExtractionIsolationTests(unittest.TestCase):
    def test_extraction_uses_explicit_model_not_active_provider(self):
        llm = _StubLLM(json.dumps({"memories": []}))
        extractor = MemoryExtractor(
            llm,
            extraction_model="edith:extract",
            extraction_timeout_seconds=25,
        )
        extractor.extract("I prefer concise technical explanations.")

        self.assertEqual(len(llm.calls), 1)
        kwargs = llm.calls[0]
        self.assertEqual(kwargs["task"], "memory_extraction")
        self.assertEqual(kwargs["explicit_model"], "edith:extract")
        self.assertEqual(kwargs["timeout_seconds"], 25)

    def test_extraction_defaults_to_configured_model_and_timeout(self):
        with patch.object(settings, "EDITH_EXTRACTION_MODEL", "edith:default"), \
             patch.object(settings, "EDITH_EXTRACTION_TIMEOUT_SECONDS", 30):
            manager = MemoryManager.__new__(MemoryManager)
            manager.extractor = MemoryExtractor.__new__(MemoryExtractor)
            manager.extractor.__init__(
                Mock(),
                extraction_model=settings.EDITH_EXTRACTION_MODEL,
                extraction_timeout_seconds=settings.EDITH_EXTRACTION_TIMEOUT_SECONDS,
            )
            self.assertEqual(manager.extractor.extraction_model, "edith:default")
            self.assertEqual(manager.extractor.extraction_timeout_seconds, 30)

    def test_manager_uses_settings_for_extraction(self):
        llm = _StubLLM(json.dumps({"memories": []}))
        manager = MemoryManager.__new__(MemoryManager)
        manager.extractor = MemoryExtractor(
            llm,
            extraction_model=settings.EDITH_EXTRACTION_MODEL,
            extraction_timeout_seconds=settings.EDITH_EXTRACTION_TIMEOUT_SECONDS,
        )
        manager.structured_memory = Mock()
        manager.process_message("I prefer concise technical explanations.")
        self.assertEqual(manager.extractor.extraction_model, settings.EDITH_EXTRACTION_MODEL)
        self.assertEqual(
            manager.extractor.extraction_timeout_seconds,
            settings.EDITH_EXTRACTION_TIMEOUT_SECONDS,
        )


if __name__ == "__main__":
    from pathlib import Path

    unittest.main()
