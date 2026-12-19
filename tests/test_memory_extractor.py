import json
import unittest
from unittest.mock import Mock

from app.memory.extractor import MemoryExtractor
from app.memory.manager import MemoryManager


class _StubLLM:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.prompts = []
        self.tasks = []

    def generate(self, messages):
        self.prompts.append(messages[0]["content"])
        return next(self.responses)

    def generate_for_task(self, messages, task, **kwargs):
        self.tasks.append(task)
        return self.generate(messages)


class MemoryExtractorTests(unittest.TestCase):
    def test_five_cases_are_prompted_and_valid_json_is_parsed(self):
        cases = [
            (
                "I'm building VESPER, a local-first personal AI assistant using Ollama.",
                {
                    "memories": [{
                        "type": "project",
                        "key": "vesper_project",
                        "value": "Building VESPER, a local-first personal AI assistant using Ollama.",
                    }]
                },
            ),
            (
                "I prefer offline and open-source software.",
                {
                    "memories": [{
                        "type": "preference",
                        "key": "software_preference",
                        "value": "Prefers offline and open-source software.",
                    }]
                },
            ),
            (
                "My project uses Next.js, Express and PostgreSQL.",
                {
                    "memories": [{
                        "type": "project",
                        "key": "project_technology_stack",
                        "value": "Uses Next.js, Express and PostgreSQL.",
                    }]
                },
            ),
            (
                "What is the weather today?",
                {"memories": []},
            ),
            (
                "Remember that I prefer concise technical explanations.",
                {
                    "memories": [{
                        "type": "preference",
                        "key": "response_style",
                        "value": "Prefers concise technical explanations.",
                    }]
                },
            ),
        ]
        llm = _StubLLM(
            [json.dumps(expected) for _, expected in cases]
        )
        extractor = MemoryExtractor(llm)

        for message, expected in cases:
            result = extractor.extract(message)
            self.assertEqual(
                [
                    {field: memory[field] for field in ("type", "key", "value")}
                    for memory in result["memories"]
                ],
                expected["memories"],
            )
            for memory in result["memories"]:
                self.assertIsNone(memory["confidence"])
                self.assertEqual(memory["importance"], 0.5)
                self.assertIsNone(memory["valid_from"])
                self.assertIsNone(memory["valid_to"])

        self.assertEqual(len(llm.prompts), len(cases))
        self.assertEqual(llm.tasks, ["memory_extraction"] * len(cases))
        for (message, _), prompt in zip(cases, llm.prompts):
            self.assertIn(message, prompt)
            self.assertIn("CLASSIFICATION EXAMPLES", prompt)
            self.assertIn("VESPER", prompt)

        prompt = llm.prompts[0]
        self.assertIn("explicitly stated by the user", prompt)
        self.assertIn("likely to remain useful beyond the current conversation", prompt)
        self.assertIn("- Questions", prompt)
        self.assertIn("treat it as temporary and DO NOT store it", prompt)
        self.assertIn('User: "What is the weather today?"', prompt)
        self.assertIn('Output: {"memories": []}', prompt)
        self.assertIn("confidence", prompt)
        self.assertIn("importance", prompt)
        self.assertIn("valid_from", prompt)

    def test_manager_persists_extracted_memories(self):
        manager = MemoryManager.__new__(MemoryManager)
        manager.extractor = Mock(
            extract=Mock(return_value={
                "memories": [{
                    "type": "preference",
                    "key": "response_style",
                    "value": "Prefers concise technical explanations.",
                }]
            })
        )
        manager.structured_memory = Mock()
        manager.structured_memory.remember.return_value = 27

        saved = manager.process_message(
            "Remember that I prefer concise technical explanations."
        )

        manager.structured_memory.remember.assert_called_once_with(
            "preference",
            "response_style",
            "Prefers concise technical explanations.",
            confidence=None,
            importance=0.5,
            source_message_id=None,
            valid_from=None,
            valid_to=None,
        )
        self.assertEqual(saved[0]["id"], 27)
        self.assertEqual(saved[0]["importance"], 0.5)
        self.assertIsNone(saved[0]["source_message_id"])

    def test_metadata_is_validated_and_returned(self):
        llm = _StubLLM([json.dumps({
            "memories": [{
                "type": "goal",
                "key": "vesper_goal",
                "value": "Build a local-first assistant.",
                "confidence": 0.93,
                "importance": 0.88,
                "valid_from": "2026-01-01",
                "valid_to": None,
            }]
        })])

        memory = MemoryExtractor(llm).extract("My goal is building VESPER.")["memories"][0]
        self.assertEqual(memory["type"], "goal")
        self.assertEqual(memory["confidence"], 0.93)
        self.assertEqual(memory["importance"], 0.88)
        self.assertEqual(memory["valid_from"], "2026-01-01")

    def test_invalid_candidate_is_rejected_without_discarding_valid_ones(self):
        """A single malformed candidate must not lose the rest of the batch."""
        llm = _StubLLM([json.dumps({
            "memories": [
                {
                    "type": "fact",
                    "key": "x",
                    "value": "y",
                    "confidence": 1.4,
                    "importance": 0.5,
                },
                {
                    "type": "preference",
                    "key": "response_style",
                    "value": "Prefers concise technical explanations.",
                    "confidence": 0.9,
                    "importance": 0.8,
                },
                {
                    "type": "unsupported_type",
                    "key": "nope",
                    "value": "nope",
                },
            ]
        })])

        with self.assertLogs("app.memory.extractor", level="WARNING"):
            result = MemoryExtractor(llm).extract("A durable fact")

        self.assertEqual(
            [(item["type"], item["key"]) for item in result["memories"]],
            [("preference", "response_style")],
        )

    def test_markdown_fenced_json_is_recovered(self):
        """LLM code fences must not turn a usable response into a failure."""
        llm = _StubLLM([
            "```json\n"
            + json.dumps({"memories": [{
                "type": "preference",
                "key": "software_preference",
                "value": "Prefers offline and open-source software.",
            }]})
            + "\n```"
        ])

        memories = MemoryExtractor(llm).extract(
            "I prefer offline and open-source software."
        )["memories"]
        self.assertEqual(memories[0]["key"], "software_preference")

    def test_reversed_validity_interval_is_rejected(self):
        llm = _StubLLM([json.dumps({
            "memories": [{
                "type": "fact",
                "key": "gym_schedule",
                "value": "Gym at 9 AM.",
                "valid_from": "2026-06-01",
                "valid_to": "2026-01-01",
            }]
        })])

        with self.assertLogs("app.memory.extractor", level="WARNING"):
            result = MemoryExtractor(llm).extract("I moved my gym slot.")
        self.assertEqual(result["memories"], [])

    def test_non_json_provider_response_is_reported_as_invalid_format(self):
        llm = _StubLLM(["not json at all"])
        result = MemoryExtractor(llm).extract("I prefer tea.")
        self.assertEqual(result, {"memories": [], "error": "invalid_format"})


if __name__ == "__main__":
    unittest.main()
