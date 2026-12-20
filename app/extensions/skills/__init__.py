"""Skills marketplace for VESPER.

Declarative skill system — import skills from public registries
(agentskills.io, OpenClaw, Hermes) or local SKILL.md files. Skills are
enabled/disabled through the ExtensionManager and referenced by agents
via ``allowed_skills``.
"""

from __future__ import annotations

from app.extensions.skills.marketplace import (
    REGISTRIES,
    SkillManifest,
    SkillsMarketplace,
    default_marketplace,
)

__all__ = [
    "REGISTRIES",
    "SkillManifest",
    "SkillsMarketplace",
    "default_marketplace",
]
