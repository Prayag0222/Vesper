import json
import re
from pathlib import Path
from typing import Dict, Any, List


def _slug(value: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "-", str(value or "").strip().lower()).strip("-")
    return cleaned or "custom"


class SkillBuilder:
    def __init__(self, extensions_dir: str = "app/extensions", llm_client=None):
        self.extensions_dir = Path(extensions_dir)
        self.llm_client = llm_client

    def generate_skill(self, capability: str, instructions: str) -> Dict[str, Any]:
        """Generates a declarative skill definition (disabled by default)."""
        if self.llm_client:
            refined_instructions = f"Refined instructions for {capability}: {instructions}"
        else:
            refined_instructions = instructions

        slug = _slug(capability)
        return {
            "id": f"skill-{slug}",
            "name": f"{capability.strip().capitalize()} Skill",
            "version": "1.0.0",
            "type": "skill",
            "description": f"Provides capability: {capability}",
            "capabilities": [capability],
            "permissions": [],
            "instructions": refined_instructions,
            "enabled": False,
        }

    def save_skill(self, skill_definition: Dict[str, Any]) -> str:
        """Saves a declarative skill manifest."""
        skill_dir = self.extensions_dir / "skills" / skill_definition["id"]
        skill_dir.mkdir(parents=True, exist_ok=True)
        with open(skill_dir / "manifest.json", "w", encoding="utf-8") as f:
            json.dump(skill_definition, f, indent=4)
        return str(skill_dir)

    def generate_agent_profile(
        self,
        name: str,
        role: str,
        goal: str,
        allowed_tools: List[str] | None = None,
    ) -> Dict[str, Any]:
        """Generates a declarative agent profile (zero executable code, disabled by default)."""
        slug = _slug(name)
        return {
            "id": f"agent-{slug}",
            "name": name.strip() or f"Agent {slug}",
            "version": "1.0.0",
            "type": "agent_profile",
            "description": role.strip(),
            "goal": goal.strip(),
            "allowed_tools": list(allowed_tools or []),
            "permissions": [],
            "enabled": False,
        }

    def save_agent_profile(self, profile: Dict[str, Any]) -> str:
        """Saves a declarative agent profile manifest."""
        agent_dir = self.extensions_dir / "manifests" / profile["id"]
        agent_dir.mkdir(parents=True, exist_ok=True)
        with open(agent_dir / "manifest.json", "w", encoding="utf-8") as f:
            json.dump(profile, f, indent=4)
        return str(agent_dir)

    def list_declarative_extensions(self) -> List[Dict[str, Any]]:
        """Lists saved declarative skills and agent profiles."""
        items: List[Dict[str, Any]] = []
        for sub in ("skills", "manifests"):
            base = self.extensions_dir / sub
            if not base.is_dir():
                continue
            for manifest_path in sorted(base.glob("*/manifest.json")):
                try:
                    data = json.loads(manifest_path.read_text(encoding="utf-8"))
                    items.append(
                        {
                            "id": data.get("id"),
                            "name": data.get("name"),
                            "type": data.get("type", sub),
                            "description": data.get("description", ""),
                            "enabled": bool(data.get("enabled", False)),
                            "path": str(manifest_path),
                        }
                    )
                except Exception:
                    continue
        return items

    @staticmethod
    def _parse_skill_markdown(raw_text: str, source_hint: str) -> Dict[str, Any]:
        """Parse an ``agentskills.io``-style ``SKILL.md`` into a declarative manifest."""
        text = str(raw_text or "").strip()
        meta: Dict[str, Any] = {}
        body = text
        if text.startswith("---"):
            parts = text.split("---", 2)
            if len(parts) == 3:
                for line in parts[1].splitlines():
                    if ":" in line:
                        k, v = line.split(":", 1)
                        meta[k.strip().lower()] = v.strip().strip("\"'")
                body = parts[2].strip()
        name = str(meta.get("name") or Path(source_hint).stem or "imported-skill").strip()
        slug = _slug(name)
        desc = str(meta.get("description") or f"Imported skill: {name}").strip()
        caps_raw = str(meta.get("capabilities") or slug)
        caps = [c.strip() for c in caps_raw.split(",") if c.strip()]
        return {
            "id": f"skill-{slug}",
            "name": name,
            "version": str(meta.get("version") or "1.0.0"),
            "type": "skill",
            "description": desc[:500],
            "capabilities": caps or [slug],
            "permissions": [],
            "instructions": body[:8000],
            "source": str(source_hint)[:300],
            "enabled": False,
        }

    def import_skill(self, source: str) -> Dict[str, Any]:
        """Import a declarative ``SKILL.md`` or ``manifest.json`` from a local file or safe HTTPS URL."""
        src = str(source or "").strip()
        if not src:
            return {"ok": False, "error": "Skill source path or URL is required"}

        raw_text = ""
        if src.lower().startswith(("http://", "https://")):
            if not src.lower().startswith("https://"):
                return {"ok": False, "error": "Only HTTPS URLs are permitted for skill import"}
            from app.tools.browser_tools import _is_public_http_url
            import httpx

            if not _is_public_http_url(src):
                return {"ok": False, "error": "Blocked non-public or invalid skill URL"}
            resp = httpx.get(src, timeout=6.0, follow_redirects=False)
            resp.raise_for_status()
            if len(resp.content) > 65536:
                return {"ok": False, "error": "Imported skill exceeds 64 KiB limit"}
            raw_text = resp.text
        else:
            path = Path(src).expanduser().resolve()
            if not path.is_file():
                return {"ok": False, "error": f"Skill file not found: {src}"}
            if path.stat().st_size > 65536:
                return {"ok": False, "error": "Skill file exceeds 64 KiB limit"}
            raw_text = path.read_text(encoding="utf-8")

        if src.lower().endswith(".json") or raw_text.lstrip().startswith("{"):
            data = json.loads(raw_text)
            if not isinstance(data, dict) or not data.get("id") or not data.get("name"):
                return {"ok": False, "error": "Invalid skill JSON manifest"}
            data["enabled"] = False
            data.setdefault("permissions", [])
            skill_def = data
        else:
            skill_def = self._parse_skill_markdown(raw_text, src)

        saved_path = self.save_skill(skill_def)
        return {
            "ok": True,
            "id": skill_def["id"],
            "name": skill_def["name"],
            "path": saved_path,
            "enabled": False,
        }
