"""Local MCP server exposing only the authenticated user's saved notes."""

from __future__ import annotations

import os

from dotenv import load_dotenv
from fastmcp import FastMCP

from rag_lab import note_search, note_store

load_dotenv()

mcp = FastMCP("RAG Lab Notes")


def _current_user() -> dict:
    user = note_store.get_user_for_mcp_token(os.environ.get("RAG_LAB_MCP_TOKEN"))
    if user is None:
        raise PermissionError(
            "Set a valid RAG_LAB_MCP_TOKEN issued by your RAG Lab account."
        )
    return user


@mcp.tool()
def list_my_notes(limit: int = 20) -> list[dict]:
    """List only the authenticated account's saved notes."""
    if not 1 <= limit <= 100:
        raise ValueError("Limit must be between 1 and 100.")
    user = _current_user()
    return note_store.list_notes_for_user(user["id"], limit=limit)


@mcp.tool()
def read_my_note(note_id: int) -> dict:
    """Read one of the authenticated account's notes by id."""
    user = _current_user()
    return note_store.read_note_for_user(user["id"], note_id)


@mcp.tool()
def search_my_notes(query: str, limit: int = 5) -> list[dict]:
    """Find the authenticated account's notes by semantic similarity."""
    user = _current_user()
    return note_search.search_notes(user["id"], query, limit=limit)


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
