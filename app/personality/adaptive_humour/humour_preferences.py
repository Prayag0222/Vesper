"""
Humour preferences storage and management.
"""

from dataclasses import dataclass, field
import json
import logging

logger = logging.getLogger(__name__)

@dataclass
class HumourPreferences:
    # Intensity: 0.0 (no humour) to 1.0 (highly playful)
    intensity: float = 0.5
    # Styles: list of preferred humour styles (e.g., dry, sarcastic, witty)
    preferred_styles: list[str] = field(default_factory=lambda: ["dry"])
    # Disliked patterns: list of patterns/topics to avoid
    disliked_patterns: list[str] = field(default_factory=list)
    # Style affinity scores
    style_affinity: dict[str, int] = field(default_factory=dict)
    # Track serious event count
    serious_event_count: int = 0
    # Track explicit rejections
    explicit_rejections: int = 0

class HumourPreferenceManager:
    def __init__(self, structured_memory_service):
        self.structured_memory_service = structured_memory_service
        self.preferences = HumourPreferences()
        self._load()

    def _load(self):
        if self.structured_memory_service is None:
            logger.info("No structured memory service available, using humour defaults.")
            return
        memory = self.structured_memory_service.find("preference", "humour_preferences")
        if memory:
            try:
                data = json.loads(memory["value"])
                self.preferences = HumourPreferences(**data)
            except (json.JSONDecodeError, TypeError):
                logger.error("Failed to load humour preferences from memory.")
        else:
            logger.info("No humour preferences found in memory, using defaults.")
            self._save()

    def _save(self):
        self.structured_memory_service.remember(
            "preference",
            "humour_preferences",
            json.dumps(self.preferences.__dict__),
            importance=1.0,
        )

    def add_disliked_patterns(self, patterns: list[str]):
        for pattern in patterns:
            if pattern not in self.preferences.disliked_patterns:
                self.preferences.disliked_patterns.append(pattern)
        self._save()

    def save_preferences(self):
        self._save()

    def get_preferences(self) -> HumourPreferences:
        return self.preferences
