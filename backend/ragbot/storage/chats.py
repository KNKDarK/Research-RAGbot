"""Chat/message/citation persistence.

Message ordinals are assigned inside the insert transaction
(``MAX(ordinal) + 1`` per chat) so ordering is race-free and matches
the ``UNIQUE(chat_id, ordinal)`` schema guarantee. Citations link a
message to a chunk with the backend-assigned evidence label (e.g.
``E1``); the chunk's stored page range is authoritative for display.
"""

from __future__ import annotations

from ragbot.storage.database import Database, utc_now_iso
from ragbot.storage.records import ChatRecord, CitationRecord, MessageRecord

__all__ = ["ChatRepository"]

_VALID_ROLES = {"system", "user", "assistant"}
_VALID_MESSAGE_STATUSES = {"completed", "cancelled", "failed", "interrupted"}


def _check_page_range(page_start: int | None, page_end: int | None) -> None:
    if (page_start is None) != (page_end is None):
        raise ValueError("page_start and page_end must be supplied together")
    if (
        page_start is not None
        and page_end is not None
        and (page_start < 1 or page_end < page_start)
    ):
        raise ValueError("pages must satisfy 1 <= page_start <= page_end")


class ChatRepository:
    def __init__(self, database: Database) -> None:
        self._database = database

    def create_chat(self, *, chat_id: str, title: str | None = None) -> ChatRecord:
        now = utc_now_iso()
        with self._database.connection() as conn:
            with self._database.transaction(conn):
                conn.execute(
                    "INSERT INTO chats (id, title, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?)",
                    (chat_id, title.strip() if title else None, now, now),
                )
            row = conn.execute(
                "SELECT * FROM chats WHERE id = ?", (chat_id,)
            ).fetchone()
        return ChatRecord.from_row(row)

    def get_chat(self, chat_id: str) -> ChatRecord | None:
        with self._database.connection() as conn:
            row = conn.execute(
                "SELECT * FROM chats WHERE id = ?", (chat_id,)
            ).fetchone()
        return ChatRecord.from_row(row) if row is not None else None

    def list_chats(self, *, limit: int = 100, offset: int = 0) -> list[ChatRecord]:
        if limit <= 0:
            raise ValueError("limit must be > 0")
        if offset < 0:
            raise ValueError("offset must be >= 0")
        with self._database.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM chats ORDER BY updated_at DESC, "
                "created_at DESC, id DESC LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
        return [ChatRecord.from_row(row) for row in rows]

    def add_message(
        self,
        *,
        message_id: str,
        chat_id: str,
        role: str,
        content: str,
        model: str | None = None,
        error_message: str | None = None,
        status: str | None = None,
    ) -> MessageRecord:
        if role not in _VALID_ROLES:
            raise ValueError(
                f"role must be one of {sorted(_VALID_ROLES)}, got {role!r}"
            )
        if not content.strip():
            raise ValueError("content must be a non-empty string")
        if status is not None and status not in _VALID_MESSAGE_STATUSES:
            raise ValueError(
                f"status must be one of: {', '.join(sorted(_VALID_MESSAGE_STATUSES))}"
            )
        with self._database.connection() as conn:
            with self._database.transaction(conn):
                ordinal_row = conn.execute(
                    "SELECT COALESCE(MAX(ordinal), -1) + 1 FROM messages "
                    "WHERE chat_id = ?",
                    (chat_id,),
                ).fetchone()
                ordinal = int(ordinal_row[0])
                conn.execute(
                    "INSERT INTO messages (id, chat_id, ordinal, role, content, "
                    "model, error_message, created_at, status) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        message_id,
                        chat_id,
                        ordinal,
                        role,
                        content,
                        model,
                        error_message,
                        utc_now_iso(),
                        status,
                    ),
                )
                conn.execute(
                    "UPDATE chats SET updated_at = ? WHERE id = ?",
                    (utc_now_iso(), chat_id),
                )
            row = conn.execute(
                "SELECT * FROM messages WHERE id = ?", (message_id,)
            ).fetchone()
        return MessageRecord.from_row(row)

    def get_message(self, message_id: str) -> MessageRecord | None:
        with self._database.connection() as conn:
            row = conn.execute(
                "SELECT * FROM messages WHERE id = ?", (message_id,)
            ).fetchone()
        return MessageRecord.from_row(row) if row is not None else None

    def list_messages(
        self, chat_id: str, *, limit: int = 500, offset: int = 0
    ) -> list[MessageRecord]:
        if limit <= 0:
            raise ValueError("limit must be > 0")
        if offset < 0:
            raise ValueError("offset must be >= 0")
        with self._database.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM messages WHERE chat_id = ? "
                "ORDER BY ordinal LIMIT ? OFFSET ?",
                (chat_id, limit, offset),
            ).fetchall()
        return [MessageRecord.from_row(row) for row in rows]

    def add_citation(
        self,
        *,
        message_id: str,
        chunk_id: str,
        evidence_id: str,
        page_start: int | None = None,
        page_end: int | None = None,
    ) -> CitationRecord:
        if not evidence_id.strip():
            raise ValueError("evidence_id must be a non-empty string")
        _check_page_range(page_start, page_end)
        with self._database.connection() as conn:
            with self._database.transaction(conn):
                conn.execute(
                    "INSERT INTO message_citations (message_id, chunk_id, "
                    "evidence_id, page_start, page_end, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (
                        message_id,
                        chunk_id,
                        evidence_id.strip(),
                        page_start,
                        page_end,
                        utc_now_iso(),
                    ),
                )
            row = conn.execute(
                "SELECT * FROM message_citations WHERE message_id = ? "
                "AND evidence_id = ?",
                (message_id, evidence_id.strip()),
            ).fetchone()
        return CitationRecord.from_row(row)

    def list_citations(self, message_id: str) -> list[CitationRecord]:
        with self._database.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM message_citations WHERE message_id = ? "
                "ORDER BY evidence_id",
                (message_id,),
            ).fetchall()
        return [CitationRecord.from_row(row) for row in rows]
