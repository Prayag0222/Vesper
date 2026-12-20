"""Google service connectors (Gmail, Calendar, Tasks) via OAuth 2.0 + REST APIs.

Each connector is an :class:`app.integrations.connector.IntegrationConnector`
that exposes read/write operations through the shared ToolRegistry. Operations
require host approval and user confirmation before execution.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Iterable, List, Optional

import httpx

from app.integrations.connector import IntegrationConnector
from app.integrations.oauth2 import default_oauth_client

logger = logging.getLogger(__name__)

GOOGLE_API_BASE = "https://www.googleapis.com"


class _GoogleConnector(IntegrationConnector):
    """Base class for Google service connectors."""

    integration_id: str = ""
    version: str = "1.0.0"
    service: str = ""

    def __init__(self):
        self._client = httpx.Client(timeout=30.0)
        self._connected = False

    def connect(self) -> bool:
        oauth = default_oauth_client()
        if oauth is None:
            logger.warning("No OAuth2 client configured (missing GOOGLE_CLIENT_ID/SECRET)")
            return False
        if not oauth.is_authorized(self.service):
            logger.warning("OAuth not authorized for %s", self.service)
            return False
        self._connected = True
        return True

    def health_check(self) -> bool:
        if not self._connected:
            return False
        oauth = default_oauth_client()
        if oauth is None or not oauth.is_authorized(self.service):
            return False
        headers = oauth.get_headers(self.service)
        if headers is None:
            return False
        try:
            resp = self._client.get(
                f"{GOOGLE_API_BASE}/{self._health_endpoint()}",
                headers=headers,
                timeout=10.0,
            )
            return resp.status_code < 400
        except Exception:
            return False

    def disconnect(self) -> None:
        oauth = default_oauth_client()
        if oauth is not None:
            oauth.revoke(self.service)
        self._connected = False

    def _health_endpoint(self) -> str:
        return ""

    def _get(self, path: str, params: Optional[Dict[str, Any]] = None) -> Any:
        oauth = default_oauth_client()
        headers = oauth.get_headers(self.service)
        if headers is None:
            return {"error": f"Not authorized for {self.service}. Complete OAuth setup first."}
        resp = self._client.get(f"{GOOGLE_API_BASE}{path}", headers=headers, params=params, timeout=30.0)
        resp.raise_for_status()
        return resp.json()

    def _post(self, path: str, body: Dict[str, Any]) -> Any:
        oauth = default_oauth_client()
        headers = {**oauth.get_headers(self.service), "Content-Type": "application/json"}
        if headers.get("Authorization") is None:
            return {"error": f"Not authorized for {self.service}. Complete OAuth setup first."}
        resp = self._client.post(f"{GOOGLE_API_BASE}{path}", headers=headers, json=body, timeout=30.0)
        resp.raise_for_status()
        return resp.json()


class GmailConnector(_GoogleConnector):
    """Gmail: list messages, read message, send email."""

    integration_id = "gmail"
    service = "gmail"

    def _health_endpoint(self) -> str:
        return "gmail/v1/users/me/profile"

    def tool_specs(self) -> Iterable:
        from app.integrations.connector import IntegrationConnector
        return [
            IntegrationConnector.make_tool_spec(
                name="gmail_list_messages",
                description="List recent Gmail messages.",
                parameters={
                    "type": "object",
                    "properties": {
                        "max_results": {"type": "integer", "minimum": 1, "maximum": 50, "default": 10},
                        "query": {"type": "string", "default": ""},
                    },
                },
                handler=self._list_messages,
                keywords=["gmail", "email", "inbox", "messages"],
            ),
            IntegrationConnector.make_tool_spec(
                name="gmail_read_message",
                description="Read a Gmail message by ID.",
                parameters={
                    "type": "object",
                    "properties": {
                        "message_id": {"type": "string"},
                    },
                    "required": ["message_id"],
                },
                handler=self._read_message,
                keywords=["gmail", "email", "read", "message"],
            ),
            IntegrationConnector.make_tool_spec(
                name="gmail_send_message",
                description="Send an email via Gmail.",
                parameters={
                    "type": "object",
                    "properties": {
                        "to": {"type": "string"},
                        "subject": {"type": "string"},
                        "body": {"type": "string"},
                    },
                    "required": ["to", "subject", "body"],
                },
                handler=self._send_message,
                keywords=["gmail", "email", "send"],
            ),
        ]

    def _list_messages(self, max_results: int = 10, query: str = "") -> Dict[str, Any]:
        data = self._get(f"/gmail/v1/users/me/messages", {
            "maxResults": max_results,
            "q": query,
        })
        if "error" in data:
            return data
        messages = data.get("messages", [])
        result = []
        for m in messages:
            detail = self._get(f"/gmail/v1/users/me/messages/{m['id']}", {"format": "metadata"})
            if "error" not in detail:
                headers = {h["name"]: h["value"] for h in detail.get("payload", {}).get("headers", [])}
                result.append({
                    "id": detail.get("id"),
                    "threadId": detail.get("threadId"),
                    "subject": headers.get("Subject", ""),
                    "from": headers.get("From", ""),
                    "to": headers.get("To", ""),
                    "date": headers.get("Date", ""),
                    "snippet": detail.get("snippet", ""),
                })
        return {"ok": True, "messages": result, "count": len(result)}

    def _read_message(self, message_id: str) -> Dict[str, Any]:
        detail = self._get(f"/gmail/v1/users/me/messages/{message_id}", {"format": "full"})
        if "error" in detail:
            return detail
        headers = {h["name"]: h["value"] for h in detail.get("payload", {}).get("headers", [])}
        return {
            "ok": True,
            "id": detail.get("id"),
            "subject": headers.get("Subject", ""),
            "from": headers.get("From", ""),
            "to": headers.get("To", ""),
            "date": headers.get("Date", ""),
            "snippet": detail.get("snippet", ""),
            "body": detail.get("snippet", ""),
        }

    def _send_message(self, to: str, subject: str, body: str) -> Dict[str, Any]:
        import base64
        raw = base64.urlsafe_b64encode(
            f"To: {to}\r\nSubject: {subject}\r\n\r\n{body}".encode()
        ).decode()
        result = self._post("/gmail/v1/users/me/messages/send", {"raw": raw})
        if "error" in result:
            return result
        return {"ok": True, "id": result.get("id"), "message": "Email sent"}


class CalendarConnector(_GoogleConnector):
    """Google Calendar: list events, create event."""

    integration_id = "calendar"
    service = "calendar"

    def _health_endpoint(self) -> str:
        return "calendar/v3/users/me/calendarList"

    def tool_specs(self) -> Iterable:
        from app.integrations.connector import IntegrationConnector
        return [
            IntegrationConnector.make_tool_spec(
                name="calendar_list_events",
                description="List upcoming calendar events.",
                parameters={
                    "type": "object",
                    "properties": {
                        "max_results": {"type": "integer", "minimum": 1, "maximum": 50, "default": 10},
                        "calendar_id": {"type": "string", "default": "primary"},
                    },
                },
                handler=self._list_events,
                keywords=["calendar", "events", "schedule", "appointments"],
            ),
            IntegrationConnector.make_tool_spec(
                name="calendar_create_event",
                description="Create a calendar event.",
                parameters={
                    "type": "object",
                    "properties": {
                        "calendar_id": {"type": "string", "default": "primary"},
                        "summary": {"type": "string"},
                        "start_time": {"type": "string", "description": "ISO 8601 datetime"},
                        "end_time": {"type": "string", "description": "ISO 8601 datetime"},
                        "description": {"type": "string", "default": ""},
                    },
                    "required": ["summary", "start_time", "end_time"],
                },
                handler=self._create_event,
                keywords=["calendar", "create", "event", "appointment"],
            ),
        ]

    def _list_events(self, max_results: int = 10, calendar_id: str = "primary") -> Dict[str, Any]:
        data = self._get(f"/calendar/v3/calendars/{calendar_id}/events", {
            "maxResults": max_results,
            "singleEvents": True,
            "orderBy": "startTime",
            "timeMin": __import__("datetime").datetime.utcnow().isoformat() + "Z",
        })
        if "error" in data:
            return data
        events = []
        for item in data.get("items", []):
            start = item.get("start", {})
            end = item.get("end", {})
            events.append({
                "id": item.get("id"),
                "summary": item.get("summary", ""),
                "start": start.get("dateTime", start.get("date", "")),
                "end": end.get("dateTime", end.get("date", "")),
                "description": item.get("description", ""),
                "location": item.get("location", ""),
            })
        return {"ok": True, "events": events, "count": len(events)}

    def _create_event(self, calendar_id: str, summary: str, start_time: str,
                      end_time: str, description: str = "") -> Dict[str, Any]:
        body = {
            "summary": summary,
            "description": description,
            "start": {"dateTime": start_time},
            "end": {"dateTime": end_time},
        }
        result = self._post(f"/calendar/v3/calendars/{calendar_id}/events", body)
        if "error" in result:
            return result
        return {"ok": True, "id": result.get("id"), "message": "Event created"}


class TasksConnector(_GoogleConnector):
    """Google Tasks: list tasks, create task."""

    integration_id = "tasks"
    service = "tasks"

    def _health_endpoint(self) -> str:
        return "tasks/v1/users/@me/lists"

    def tool_specs(self) -> Iterable:
        from app.integrations.connector import IntegrationConnector
        return [
            IntegrationConnector.make_tool_spec(
                name="tasks_list",
                description="List tasks from a task list.",
                parameters={
                    "type": "object",
                    "properties": {
                        "tasklist": {"type": "string", "default": "@default"},
                        "max_results": {"type": "integer", "minimum": 1, "maximum": 100, "default": 20},
                    },
                },
                handler=self._list_tasks,
                keywords=["tasks", "todo", "task list"],
            ),
            IntegrationConnector.make_tool_spec(
                name="tasks_create",
                description="Create a new task.",
                parameters={
                    "type": "object",
                    "properties": {
                        "tasklist": {"type": "string", "default": "@default"},
                        "title": {"type": "string"},
                        "notes": {"type": "string", "default": ""},
                        "due": {"type": "string", "description": "ISO 8601 due date"},
                    },
                    "required": ["title"],
                },
                handler=self._create_task,
                keywords=["tasks", "create", "todo"],
            ),
        ]

    def _list_tasks(self, tasklist: str = "@default", max_results: int = 20) -> Dict[str, Any]:
        data = self._get(f"/tasks/v1/lists/{tasklist}/tasks", {
            "maxResults": max_results,
        })
        if "error" in data:
            return data
        tasks = []
        for item in data.get("items", []):
            tasks.append({
                "id": item.get("id"),
                "title": item.get("title", ""),
                "notes": item.get("notes", ""),
                "status": item.get("status", ""),
                "due": item.get("due", ""),
            })
        return {"ok": True, "tasks": tasks, "count": len(tasks)}

    def _create_task(self, tasklist: str, title: str, notes: str = "",
                     due: Optional[str] = None) -> Dict[str, Any]:
        body = {"title": title, "notes": notes}
        if due:
            body["due"] = due
        result = self._post(f"/tasks/v1/lists/{tasklist}/tasks", body)
        if "error" in result:
            return result
        return {"ok": True, "id": result.get("id"), "message": "Task created"}


# Convenience instances for easy registration
gmail_connector = GmailConnector()
calendar_connector = CalendarConnector()
tasks_connector = TasksConnector()

ALL_GOOGLE_CONNECTORS = [gmail_connector, calendar_connector, tasks_connector]
