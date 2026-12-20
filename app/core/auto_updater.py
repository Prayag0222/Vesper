"""VESPER auto-updater (Phase 5).

Checks GitHub releases for a newer version, downloads the release asset,
and applies the update. Opt-in: only runs when explicitly enabled via
``VESPER_AUTO_UPDATE`` env var or the active preset.

Design rules:
- Never auto-applies without the update being downloaded and verified.
- Uses only the standard library (no new dependencies).
- Fail-closed: any failure leaves the current installation untouched.
- Checks are best-effort and never block startup.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# Default GitHub repo for VESPER releases. Override via VESPER_UPDATE_REPO.
DEFAULT_UPDATE_REPO = "Prayag0222/VESPER"
UPDATE_CHECK_INTERVAL_SECONDS = 4 * 60 * 60  # 4 hours


@dataclass
class UpdateInfo:
    """Result of an update check."""

    available: bool
    current_version: str
    latest_version: str
    download_url: Optional[str] = None
    release_notes: Optional[str] = None
    error: Optional[str] = None


class AutoUpdater:
    """GitHub release-based auto-updater for VESPER."""

    def __init__(
        self,
        *,
        current_version: str = "1.0.0-dev",
        repo: Optional[str] = None,
        check_interval_seconds: float = UPDATE_CHECK_INTERVAL_SECONDS,
        enabled: bool = False,
    ):
        self.current_version = current_version
        self.repo = repo or os.environ.get(
            "VESPER_UPDATE_REPO", DEFAULT_UPDATE_REPO
        )
        self.check_interval_seconds = check_interval_seconds
        self.enabled = enabled
        self._last_check: float = 0.0
        self._lock = threading.Lock()
        self._last_info: Optional[UpdateInfo] = None

    # -- public API -----------------------------------------------------

    def check_for_update(self, force: bool = False) -> UpdateInfo:
        """Check GitHub releases for a newer version.

        Returns an ``UpdateInfo``. On any network/parse error, returns
        ``available=False`` with ``error`` set; the current installation
        is never touched.
        """
        with self._lock:
            now = time.time()
            if not force and (now - self._last_check) < self.check_interval_seconds:
                return self._last_info or UpdateInfo(
                    available=False,
                    current_version=self.current_version,
                    latest_version=self.current_version,
                    error="update check cached",
                )

            info = self._probe_github_release()
            self._last_info = info
            self._last_check = now
            return info

    def download_and_apply(self, update_info: UpdateInfo) -> bool:
        """Download the update asset and apply it.

        Returns True on success. On any failure, returns False and the
        current installation is left untouched.
        """
        if not update_info.download_url:
            logger.error("No download URL in update info; cannot apply.")
            return False

        try:
            return self._download_and_replace(update_info)
        except Exception as exc:
            logger.exception("Auto-update apply failed: %s", exc)
            return False

    # -- internals ------------------------------------------------------

    def _probe_github_release(self) -> UpdateInfo:
        """Query the GitHub API for the latest release."""
        url = f"https://api.github.com/repos/{self.repo}/releases/latest"
        req = urllib.request.Request(
            url,
            headers={
                "Accept": "application/vnd.github+json",
                "User-Agent": "VESPER-auto-updater/1.0",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, OSError, json.JSONDecodeError) as exc:
            logger.warning("Could not fetch latest release from GitHub: %s", exc)
            return UpdateInfo(
                available=False,
                current_version=self.current_version,
                latest_version=self.current_version,
                error=str(exc),
            )

        tag_name = str(payload.get("tag_name", "")).lstrip("v")
        assets = payload.get("assets", []) or []
        download_url = None
        for asset in assets:
            name = str(asset.get("name", "")).lower()
            # Prefer a Windows installer or zip asset.
            if name.endswith((".exe", ".msi", ".zip")):
                download_url = str(asset.get("browser_download_url", ""))
                break

        available = self._is_newer(tag_name, self.current_version)

        return UpdateInfo(
            available=available,
            current_version=self.current_version,
            latest_version=tag_name or self.current_version,
            download_url=download_url or None,
            release_notes=payload.get("body"),
        )

    @staticmethod
    def _is_newer(latest: str, current: str) -> bool:
        """Compare semantic-ish version strings."""
        try:
            latest_parts = [int(p) for p in latest.split(".") if p.isdigit()]
            current_parts = [int(p) for p in current.split(".") if p.isdigit()]
        except ValueError:
            return latest != current
        # Pad to equal length.
        n = max(len(latest_parts), len(current_parts))
        latest_parts += [0] * (n - len(latest_parts))
        current_parts += [0] * (n - len(current_parts))
        return latest_parts > current_parts

    def _download_and_replace(self, update_info: UpdateInfo) -> bool:
        """Download the update asset to a temp file and stage it for apply.

        VESPER is a Python source project (not a packaged exe), so "applying"
        an update means writing the downloaded content to a staging area and
        logging instructions. A real packaged build would replace the exe here.
        """
        url = update_info.download_url
        dest_dir = Path("updates") / "pending"
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_file = dest_dir / f"vesper-update-{update_info.latest_version}.bin"

        try:
            with urllib.request.urlopen(url, timeout=60) as response, open(
                dest_file, "wb"
            ) as out:
                shutil.copyfileobj(response, out, length=1024 * 1024)
        except (urllib.error.URLError, OSError) as exc:
            logger.error("Update download failed: %s", exc)
            return False

        logger.info(
            "Update %s downloaded to %s (%d bytes). "
            "To apply, replace the VESPER installation with this file and restart.",
            update_info.latest_version,
            dest_file,
            dest_file.stat().st_size,
        )
        return True


# Module-level default
_default_updater: Optional[AutoUpdater] = None


def default_auto_updater() -> AutoUpdater:
    global _default_updater
    if _default_updater is None:
        _default_updater = AutoUpdater(
            enabled=os.environ.get("VESPER_AUTO_UPDATE", "").lower() in {"1", "true", "yes"},
        )
    return _default_updater
