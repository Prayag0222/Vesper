"""OAuth 2.0 client for Google services (Gmail, Calendar, Tasks).

Handles the authorization code flow:
  1. Build authorization URL → user opens it in browser, signs in, grants access
  2. Google redirects with an authorization code
  3. Exchange code for access + refresh tokens
  4. Refresh access tokens automatically when expired

All tokens are stored in the local SQLite database (``VESPER_DATA_DIR`` or
``~/.vesper_data``) and never logged or sent anywhere except to Google's APIs.
"""

from __future__ import annotations

import base64
import json
import os
import secrets
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional
from urllib.parse import urlencode, urlsplit, parse_qs

import httpx

logger = __import__("logging").getLogger(__name__)

# Google OAuth2 endpoints
GOOGLE_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"

# Scopes for each service
SCOPES = {
    "gmail": [
        "https://www.googleapis.com/auth/gmail.readonly",
        "https://www.googleapis.com/auth/gmail.send",
    ],
    "calendar": [
        "https://www.googleapis.com/auth/calendar.readonly",
        "https://www.googleapis.com/auth/calendar.events",
    ],
    "tasks": [
        "https://www.googleapis.com/auth/tasks",
    ],
}


@dataclass
class OAuth2Credentials:
    client_id: str
    client_secret: str
    redirect_uri: str = "http://localhost:18765/oauth/callback"
    scopes: list[str] = field(default_factory=list)

    def authorization_url(self, service: str, state: str) -> str:
        params = {
            "client_id": self.client_id,
            "redirect_uri": self.redirect_uri,
            "response_type": "code",
            "scope": " ".join(SCOPES.get(service, [])),
            "access_type": "offline",
            "prompt": "consent",
            "state": state,
        }
        return f"{GOOGLE_AUTH_URL}?{urlencode(params)}"


class TokenStore:
    """Thread-safe SQLite store for OAuth2 tokens."""

    def __init__(self, db_path: Optional[str | Path] = None):
        self.db_path = Path(db_path or os.environ.get("VESPER_DATA_DIR", str(Path.home() / ".vesper_data")) / "oauth_tokens.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()

    def _init_db(self) -> None:
        with self._lock, sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS oauth_tokens (
                    service TEXT PRIMARY KEY,
                    access_token TEXT NOT NULL,
                    refresh_token TEXT NOT NULL,
                    expires_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                )
            """)
            conn.commit()

    def get(self, service: str) -> Optional[Dict[str, Any]]:
        with self._lock, sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT access_token, refresh_token, expires_at FROM oauth_tokens WHERE service = ?",
                (service,),
            ).fetchone()
        if row is None:
            return None
        return {
            "access_token": row[0],
            "refresh_token": row[1],
            "expires_at": row[2],
        }

    def set(self, service: str, access_token: str, refresh_token: str, expires_at: float) -> None:
        with self._lock, sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT OR REPLACE INTO oauth_tokens (service, access_token, refresh_token, expires_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
            """, (service, access_token, refresh_token, expires_at, time.time()))
            conn.commit()

    def delete(self, service: str) -> None:
        with self._lock, sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM oauth_tokens WHERE service = ?", (service,))
            conn.commit()


class OAuth2Client:
    """OAuth 2.0 client for Google services."""

    def __init__(self, credentials: OAuth2Credentials, token_store: TokenStore):
        self.credentials = credentials
        self.token_store = token_store
        self._lock = threading.Lock()
        self._client = httpx.Client(timeout=30.0)

    def is_authorized(self, service: str) -> bool:
        tokens = self.token_store.get(service)
        if tokens is None:
            return False
        return tokens["expires_at"] > time.time() + 60  # 60s buffer

    def get_authorization_url(self, service: str) -> tuple[str, str]:
        """Return (authorization_url, state) for the user to open in browser."""
        state = secrets.token_urlsafe(16)
        return self.credentials.authorization_url(service, state), state

    def handle_callback(self, service: str, code: str, state: str) -> dict:
        """Exchange authorization code for tokens and store them."""
        try:
            resp = self._client.post(
                GOOGLE_TOKEN_URL,
                data={
                    "client_id": self.credentials.client_id,
                    "client_secret": self.credentials.client_secret,
                    "code": code,
                    "grant_type": "authorization_code",
                    "redirect_uri": self.credentials.redirect_uri,
                },
            )
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            logger.error("OAuth token exchange failed for %s: %s", service, exc)
            return {"ok": False, "error": f"Token exchange failed: {exc}"}

        expires_at = time.time() + float(data.get("expires_in", 3600))
        self.token_store.set(
            service,
            data["access_token"],
            data.get("refresh_token", ""),
            expires_at,
        )
        return {"ok": True, "service": service, "authorized": True}

    def _get_valid_access_token(self, service: str) -> Optional[str]:
        tokens = self.token_store.get(service)
        if tokens is None:
            return None
        if tokens["expires_at"] > time.time() + 60:
            return tokens["access_token"]
        # Token expired — try refresh
        refresh_token = tokens.get("refresh_token")
        if not refresh_token:
            return None
        try:
            resp = self._client.post(
                GOOGLE_TOKEN_URL,
                data={
                    "client_id": self.credentials.client_id,
                    "client_secret": self.credentials.client_secret,
                    "refresh_token": refresh_token,
                    "grant_type": "refresh_token",
                },
            )
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            logger.error("Token refresh failed for %s: %s", service, exc)
            return None

        new_access = data["access_token"]
        new_refresh = data.get("refresh_token", refresh_token)
        expires_at = time.time() + float(data.get("expires_in", 3600))
        self.token_store.set(service, new_access, new_refresh, expires_at)
        return new_access

    def revoke(self, service: str) -> dict:
        self.token_store.delete(service)
        return {"ok": True, "service": service, "authorized": False}

    def get_headers(self, service: str) -> Optional[Dict[str, str]]:
        token = self._get_valid_access_token(service)
        if token is None:
            return None
        return {"Authorization": f"Bearer {token}"}

    def close(self) -> None:
        self._client.close()


# ---------------------------------------------------------------------------
# Module-level defaults
# ---------------------------------------------------------------------------

_default_client: Optional[OAuth2Client] = None
_default_store: Optional[TokenStore] = None


def default_token_store() -> TokenStore:
    global _default_store
    if _default_store is None:
        _default_store = TokenStore()
    return _default_store


def default_oauth_client() -> Optional[OAuth2Client]:
    global _default_client
    if _default_client is None:
        client_id = os.environ.get("GOOGLE_CLIENT_ID", "").strip()
        client_secret = os.environ.get("GOOGLE_CLIENT_SECRET", "").strip()
        if not client_id or not client_secret:
            return None
        redirect_uri = os.environ.get("GOOGLE_REDIRECT_URI", "http://localhost:18765/oauth/callback")
        creds = OAuth2Credentials(
            client_id=client_id,
            client_secret=client_secret,
            redirect_uri=redirect_uri,
        )
        _default_client = OAuth2Client(creds, default_token_store())
    return _default_client
