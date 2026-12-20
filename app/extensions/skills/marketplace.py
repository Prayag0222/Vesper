"""Skills marketplace — import declarative skills from public registries.

Supports importing skill manifests from:
  * agentskills.io open standard (any GitHub repo)
  * OpenClaw (~13,700 skills)
  * Hermes Agent (~150 skills)
  * Local SKILL.md files

Skills are stored as declarative manifests (no executable code) and can be
enabled/disabled through the ExtensionManager. Each skill declares its
permissions and capabilities; agents reference skills by id in
``allowed_skills``.
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import threading
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx

logger = logging.getLogger(__name__)

_SKILL_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")

# Public skill registries
REGISTRIES = {
    "agentskills": "https://agentskills.io/api/skills",
    "openclaw": "https://raw.githubusercontent.com/OpenClaw/skills/main/index.json",
    "hermes": "https://raw.githubusercontent.com/HermesAgent/skills/main/index.json",
}


@dataclass
class SkillManifest:
    id: str
    name: str
    version: str
    description: str
    capabilities: list[str]
    permissions: list[str]
    instructions: str
    source: str  # registry name or local path
    enabled: bool = False


class SkillsMarketplace:
    """Import, list, enable, and disable declarative skills."""

    def __init__(self, extensions_dir: str = "app/extensions"):
        self.extensions_dir = Path(extensions_dir)
        self.skills_dir = self.extensions_dir / "skills"
        self.skills_dir.mkdir(parents=True, exist_ok=True)
        self._client = httpx.Client(timeout=15.0)
        self._lock = threading.Lock()

    # -- listing ----------------------------------------------------------

    def list_installed(self) -> list[dict]:
        """List all installed skills (enabled + disabled)."""
        items = []
        if not self.skills_dir.exists():
            return items
        for skill_dir in sorted(self.skills_dir.iterdir()):
            manifest_path = skill_dir / "manifest.json"
            if manifest_path.is_file():
                try:
                    data = json.loads(manifest_path.read_text(encoding="utf-8"))
                    items.append(data)
                except Exception:
                    logger.warning("Invalid skill manifest: %s", manifest_path)
        return items

    def get_installed(self, skill_id: str) -> Optional[dict]:
        path = self.skills_dir / skill_id / "manifest.json"
        if not path.is_file():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None

    # -- installation -----------------------------------------------------

    def install_from_manifest(self, manifest: dict, source: str = "local") -> dict:
        """Install a skill from a manifest dict."""
        skill_id = str(manifest.get("id", "")).strip()
        if not _SKILL_ID_RE.fullmatch(skill_id):
            return {"ok": False, "error": "Invalid skill id in manifest"}

        skill_dir = self.skills_dir / skill_id
        skill_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = skill_dir / "manifest.json"

        # Ensure required fields
        record = {
            "id": skill_id,
            "name": str(manifest.get("name", skill_id)),
            "version": str(manifest.get("version", "1.0.0")),
            "description": str(manifest.get("description", "")),
            "capabilities": manifest.get("capabilities", []),
            "permissions": manifest.get("permissions", []),
            "instructions": str(manifest.get("instructions", "")),
            "source": source,
            "enabled": bool(manifest.get("enabled", False)),
        }
        manifest_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
        return {"ok": True, "skill_id": skill_id, "path": str(skill_dir), "enabled": record["enabled"]}

    def install_from_skill_md(self, file_path: str) -> dict:
        """Install from a local SKILL.md file (frontmatter + body)."""
        path = Path(file_path)
        if not path.is_file():
            return {"ok": False, "error": f"SKILL.md not found: {file_path}"}
        try:
            text = path.read_text(encoding="utf-8")
        except Exception as exc:
            return {"ok": False, "error": f"Cannot read file: {exc}"}

        manifest = self._parse_skill_md(text)
        if "error" in manifest:
            return manifest
        return self.install_from_manifest(manifest, source=f"local:{path.name}")

    def install_from_registry(self, registry_name: str, skill_id: str) -> dict:
        """Import a skill from a public registry (agentskills/OpenClaw/Hermes)."""
        if registry_name not in REGISTRIES:
            return {"ok": False, "error": f"Unknown registry: {registry_name}"}

        try:
            resp = self._client.get(f"{REGISTRIES[registry_name]}/{skill_id}")
            if resp.status_code == 404:
                return {"ok": False, "error": f"Skill '{skill_id}' not found in {registry_name}"}
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            return {"ok": False, "error": f"Registry fetch failed: {exc}"}

        # Normalize registry response into our manifest shape
        manifest = {
            "id": str(data.get("id", skill_id)),
            "name": str(data.get("name", skill_id)),
            "version": str(data.get("version", "1.0.0")),
            "description": str(data.get("description", "")),
            "capabilities": data.get("capabilities", []),
            "permissions": data.get("permissions", []),
            "instructions": str(data.get("instructions", data.get("description", ""))),
        }
        manifest["id"] = str(manifest["id"]).replace(" ", "_").lower()
        if not _SKILL_ID_RE.fullmatch(manifest["id"]):
            return {"ok": False, "error": f"Registry skill id invalid: {manifest['id']}"}

        return self.install_from_manifest(manifest, source=f"{registry_name}:{skill_id}")

    def install_from_github(self, repo_url: str, skill_path: str = "skill.json") -> dict:
        """Import a skill from any GitHub repo (agentskills.io open standard)."""
        # Normalize GitHub URL to raw content
        raw_url = self._github_raw_url(repo_url, skill_path)
        try:
            resp = self._client.get(raw_url)
            if resp.status_code == 404:
                return {"ok": False, "error": f"Skill file not found at {raw_url}"}
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            return {"ok": False, "error": f"GitHub fetch failed: {exc}"}

        return self.install_from_manifest(data, source=f"github:{repo_url}")

    # -- enable/disable ---------------------------------------------------

    def enable(self, skill_id: str) -> dict:
        record = self.get_installed(skill_id)
        if record is None:
            return {"ok": False, "error": f"Skill not installed: {skill_id}"}
        record["enabled"] = True
        path = self.skills_dir / skill_id / "manifest.json"
        path.write_text(json.dumps(record, indent=2), encoding="utf-8")
        return {"ok": True, "skill_id": skill_id, "enabled": True}

    def disable(self, skill_id: str) -> dict:
        record = self.get_installed(skill_id)
        if record is None:
            return {"ok": False, "error": f"Skill not installed: {skill_id}"}
        record["enabled"] = False
        path = self.skills_dir / skill_id / "manifest.json"
        path.write_text(json.dumps(record, indent=2), encoding="utf-8")
        return {"ok": True, "skill_id": skill_id, "enabled": False}

    def uninstall(self, skill_id: str) -> dict:
        path = self.skills_dir / skill_id
        if not path.exists():
            return {"ok": False, "error": f"Skill not installed: {skill_id}"}
        shutil.rmtree(path, ignore_errors=True)
        return {"ok": True, "skill_id": skill_id, "removed": True}

    # -- registry browsing ------------------------------------------------

    def list_registry_skills(self, registry_name: str, limit: int = 50) -> dict:
        """Browse skills available in a public registry."""
        if registry_name not in REGISTRIES:
            return {"ok": False, "error": f"Unknown registry: {registry_name}"}
        try:
            resp = self._client.get(REGISTRIES[registry_name], params={"limit": limit})
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            return {"ok": False, "error": f"Registry fetch failed: {exc}"}

        skills = []
        if isinstance(data, list):
            for item in data[:limit]:
                skills.append({
                    "id": str(item.get("id", "")),
                    "name": str(item.get("name", "")),
                    "description": str(item.get("description", "")),
                    "capabilities": item.get("capabilities", []),
                    "registry": registry_name,
                })
        elif isinstance(data, dict):
            for key, item in list(data.items())[:limit]:
                skills.append({
                    "id": str(item.get("id", key)),
                    "name": str(item.get("name", key)),
                    "description": str(item.get("description", "")),
                    "capabilities": item.get("capabilities", []),
                    "registry": registry_name,
                })
        return {"ok": True, "registry": registry_name, "skills": skills, "count": len(skills)}

    # -- helpers ----------------------------------------------------------

    def _parse_skill_md(self, text: str) -> dict:
        """Parse frontmatter YAML + body from a SKILL.md file."""
        manifest = {}
        if text.startswith("---\n"):
            parts = text.split("---\n", 2)
            if len(parts) >= 3:
                front = parts[1]
                body = parts[2]
                for line in front.splitlines():
                    if ":" in line:
                        key, val = line.split(":", 1)
                        manifest[key.strip()] = val.strip().strip('"')
                manifest["instructions"] = body.strip()
        else:
            manifest["instructions"] = text.strip()
        manifest["id"] = manifest.get("name", "skill").replace(" ", "_").lower()
        manifest["capabilities"] = manifest.get("capabilities", "").split(",") if manifest.get("capabilities") else []
        manifest["permissions"] = manifest.get("permissions", "").split(",") if manifest.get("permissions") else []
        manifest["version"] = manifest.get("version", "1.0.0")
        return manifest

    @staticmethod
    def _github_raw_url(repo_url: str, path: str) -> str:
        url = repo_url.strip().rstrip("/")
        if "github.com/" in url and "/blob/" in url:
            url = url.replace("github.com/", "raw.githubusercontent.com/").replace("/blob/", "/")
        elif "github.com/" in url:
            url = url + "/raw/main/" + path
        else:
            url = url + "/raw/main/" + path
        return url

    def close(self) -> None:
        self._client.close()


# Module-level default
_default_marketplace: Optional[SkillsMarketplace] = None


def default_marketplace() -> SkillsMarketplace:
    global _default_marketplace
    if _default_marketplace is None:
        _default_marketplace = SkillsMarketplace()
    return _default_marketplace
