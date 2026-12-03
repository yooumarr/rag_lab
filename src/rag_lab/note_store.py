"""Account and private-note persistence for RAG Lab."""

from __future__ import annotations

import hashlib
import hmac
import secrets
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

DB_PATH = Path(__file__).resolve().parents[2] / "notes.db"
_PASSWORD_ITERATIONS = 600_000
_MIN_PASSWORD_LENGTH = 10

_SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT NOT NULL COLLATE NOCASE UNIQUE,
    password_hash TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS notes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    owner_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    title TEXT NOT NULL,
    content TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_notes_owner_updated
    ON notes(owner_id, updated_at DESC, id DESC);

CREATE TABLE IF NOT EXISTS note_embeddings (
    note_id INTEGER PRIMARY KEY REFERENCES notes(id) ON DELETE CASCADE,
    model TEXT NOT NULL,
    dim INTEGER NOT NULL,
    vector BLOB NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS mcp_tokens (
    token_hash TEXT PRIMARY KEY,
    owner_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    label TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_mcp_tokens_owner ON mcp_tokens(owner_id);
"""


@contextmanager
def connect() -> Iterator[sqlite3.Connection]:
    connection = sqlite3.connect(DB_PATH, timeout=10)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        connection.executescript(_SCHEMA)
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _clean_username(username: str) -> str:
    username = (username or "").strip()
    if not 3 <= len(username) <= 32:
        raise ValueError("Username must be between 3 and 32 characters.")
    return username


def _password_hash(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt, _PASSWORD_ITERATIONS
    )
    return f"pbkdf2_sha256${_PASSWORD_ITERATIONS}${salt.hex()}${digest.hex()}"


def _password_matches(password: str, encoded: str) -> bool:
    try:
        algorithm, iterations, salt_hex, digest_hex = encoded.split("$", 3)
        if algorithm != "pbkdf2_sha256":
            return False
        digest = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), bytes.fromhex(salt_hex), int(iterations)
        )
        return hmac.compare_digest(digest.hex(), digest_hex)
    except (ValueError, TypeError):
        return False


def register_user(username: str, password: str) -> dict:
    username = _clean_username(username)
    if len(password or "") < _MIN_PASSWORD_LENGTH:
        raise ValueError(
            f"Password must be at least {_MIN_PASSWORD_LENGTH} characters."
        )

    try:
        with connect() as connection:
            cursor = connection.execute(
                "INSERT INTO users (username, password_hash, created_at) VALUES (?, ?, ?)",
                (username, _password_hash(password), _now()),
            )
            user_id = cursor.lastrowid
    except sqlite3.IntegrityError as exc:
        raise ValueError("That username is already taken.") from exc
    if user_id is None:
        raise RuntimeError("SQLite did not return the created account id.")
    return {"id": user_id, "username": username}


def authenticate_user(username: str, password: str) -> dict | None:
    with connect() as connection:
        row = connection.execute(
            "SELECT id, username, password_hash FROM users WHERE username = ? COLLATE NOCASE",
            ((username or "").strip(),),
        ).fetchone()
    if row is None or not _password_matches(password or "", row["password_hash"]):
        return None
    return {"id": row["id"], "username": row["username"]}


def get_user(user_id: int) -> dict | None:
    with connect() as connection:
        row = connection.execute(
            "SELECT id, username FROM users WHERE id = ?", (user_id,)
        ).fetchone()
    return None if row is None else dict(row)


def save_note(owner_id: int, title: str, content: str) -> dict:
    title = (title or "").strip()
    content = (content or "").strip()
    if not title:
        raise ValueError("A note title is required.")
    if not content:
        raise ValueError("A note cannot be empty.")
    if len(title) > 160:
        title = title[:160].rstrip()

    stamp = _now()
    with connect() as connection:
        cursor = connection.execute(
            """INSERT INTO notes (owner_id, title, content, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?)""",
            (owner_id, title, content, stamp, stamp),
        )
        note_id = cursor.lastrowid
    if note_id is None:
        raise RuntimeError("SQLite did not return the saved note id.")
    return read_note_for_user(owner_id, note_id)


def list_notes_for_user(owner_id: int, limit: int = 100) -> list[dict]:
    with connect() as connection:
        rows = connection.execute(
            """SELECT id, owner_id, title, content, created_at, updated_at
               FROM notes WHERE owner_id = ?
               ORDER BY updated_at DESC, id DESC LIMIT ?""",
            (owner_id, limit),
        ).fetchall()
    return [dict(row) for row in rows]


def read_note_for_user(owner_id: int, note_id: int) -> dict:
    with connect() as connection:
        row = connection.execute(
            """SELECT id, owner_id, title, content, created_at, updated_at
               FROM notes WHERE id = ? AND owner_id = ?""",
            (note_id, owner_id),
        ).fetchone()
    if row is None:
        raise ValueError("Note not found.")
    return dict(row)


def delete_note_for_user(owner_id: int, note_id: int) -> None:
    with connect() as connection:
        cursor = connection.execute(
            "DELETE FROM notes WHERE id = ? AND owner_id = ?", (note_id, owner_id)
        )
        if cursor.rowcount == 0:
            raise ValueError("Note not found.")


def create_mcp_token(owner_id: int, label: str = "local MCP client") -> str:
    token = secrets.token_urlsafe(32)
    token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
    with connect() as connection:
        connection.execute(
            "INSERT INTO mcp_tokens (token_hash, owner_id, label, created_at) "
            "VALUES (?, ?, ?, ?)",
            (token_hash, owner_id, label[:80], _now()),
        )
    return token


def get_user_for_mcp_token(token: str | None) -> dict | None:
    if not token:
        return None
    token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
    with connect() as connection:
        row = connection.execute(
            """SELECT users.id, users.username FROM mcp_tokens
               JOIN users ON users.id = mcp_tokens.owner_id
               WHERE mcp_tokens.token_hash = ?""",
            (token_hash,),
        ).fetchone()
    return None if row is None else dict(row)


def list_mcp_tokens(owner_id: int) -> list[dict]:
    with connect() as connection:
        rows = connection.execute(
            """SELECT label, created_at FROM mcp_tokens
               WHERE owner_id = ? ORDER BY created_at DESC""",
            (owner_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def revoke_mcp_tokens(owner_id: int) -> None:
    with connect() as connection:
        connection.execute("DELETE FROM mcp_tokens WHERE owner_id = ?", (owner_id,))
