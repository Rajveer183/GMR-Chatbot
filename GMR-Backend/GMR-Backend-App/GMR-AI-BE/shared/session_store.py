"""Chat session persistence.

Every message -- including the assistant's full structured response (summary,
kpis, charts, tables, insights) -- is written to a JSON file, so reloading the
page restores each answer exactly as it was first rendered.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import uuid
from datetime import datetime, timezone
from typing import Any

log = logging.getLogger(__name__)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class SessionStore:
    def __init__(self, path: str) -> None:
        self.path = path
        self._lock = threading.RLock()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if not os.path.exists(path):
            self._write({"sessions": []})

    # -- disk ---------------------------------------------------------------

    def _read(self) -> dict:
        try:
            with open(self.path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            if isinstance(data, dict) and isinstance(data.get("sessions"), list):
                return data
        except (json.JSONDecodeError, OSError) as exc:
            log.error("Session store unreadable (%s) -- starting fresh.", exc)
        return {"sessions": []}

    def _write(self, data: dict) -> None:
        tmp = f"{self.path}.tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False, default=str)
        os.replace(tmp, self.path)

    # -- sessions -----------------------------------------------------------

    def create_session(self, session_name: str = "New Session") -> dict:
        with self._lock:
            data = self._read()
            session = {
                "session_id": uuid.uuid4().hex[:16],
                "session_name": session_name or "New Session",
                "created_at": _now(),
                "updated_at": _now(),
                "messages": [],
            }
            data["sessions"].insert(0, session)
            self._write(data)
        return self._summarize(session)

    def list_sessions(self) -> list[dict]:
        with self._lock:
            data = self._read()
        sessions = sorted(
            data["sessions"], key=lambda s: s.get("updated_at", ""), reverse=True
        )
        return [self._summarize(s) for s in sessions]

    def get_session(self, session_id: str) -> dict | None:
        with self._lock:
            data = self._read()
        for session in data["sessions"]:
            if session.get("session_id") == session_id:
                return {
                    "session_id": session["session_id"],
                    "session_name": session.get("session_name", "New Session"),
                    "created_at": session.get("created_at", ""),
                    "updated_at": session.get("updated_at", ""),
                    "messages": session.get("messages", []),
                    "last_question": self._last_question(session),
                }
        return None

    def patch_session(self, session_id: str, session_name: str | None) -> dict | None:
        with self._lock:
            data = self._read()
            for session in data["sessions"]:
                if session.get("session_id") == session_id:
                    if session_name:
                        session["session_name"] = session_name
                    session["updated_at"] = _now()
                    self._write(data)
                    return self._summarize(session)
        return None

    def delete_session(self, session_id: str) -> bool:
        with self._lock:
            data = self._read()
            before = len(data["sessions"])
            data["sessions"] = [
                s for s in data["sessions"] if s.get("session_id") != session_id
            ]
            if len(data["sessions"]) == before:
                return False
            self._write(data)
        return True

    # -- messages -----------------------------------------------------------

    def append_message(
        self,
        session_id: str,
        *,
        role: str,
        content: str,
        response: dict[str, Any] | None = None,
        via_followup: bool | None = None,
    ) -> dict | None:
        message = {
            "id": uuid.uuid4().hex[:16],
            "role": role,
            "content": content,
            "timestamp": _now(),
        }
        if response is not None:
            message["response"] = response
        if via_followup is not None:
            message["via_followup"] = bool(via_followup)

        with self._lock:
            data = self._read()
            for session in data["sessions"]:
                if session.get("session_id") == session_id:
                    session.setdefault("messages", []).append(message)
                    session["updated_at"] = _now()
                    # Name a brand-new session after its first question so the
                    # sidebar isn't a wall of "New Session".
                    if role == "user" and session.get("session_name") in (
                        None,
                        "",
                        "New Session",
                    ):
                        session["session_name"] = content.strip()[:60] or "New Session"
                    self._write(data)
                    return message
        return None

    def recent_questions(self, session_id: str, limit: int = 6) -> list[str]:
        """Prior user questions, oldest first -- context for resolving
        follow-ups like "and for the previous year?"."""
        session = self.get_session(session_id)
        if not session:
            return []
        questions = [
            m.get("content", "")
            for m in session.get("messages", [])
            if m.get("role") == "user" and m.get("content")
        ]
        return questions[-limit:]

    # -- helpers ------------------------------------------------------------

    @staticmethod
    def _last_question(session: dict) -> str:
        for message in reversed(session.get("messages", [])):
            if message.get("role") == "user":
                return message.get("content", "")
        return ""

    def _summarize(self, session: dict) -> dict:
        return {
            "session_id": session["session_id"],
            "session_name": session.get("session_name", "New Session"),
            "created_at": session.get("created_at", ""),
            "updated_at": session.get("updated_at", ""),
            "message_count": len(session.get("messages", [])),
            "last_question": self._last_question(session),
        }
