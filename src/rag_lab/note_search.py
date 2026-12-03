"""Owner-scoped semantic search over saved RAG notes."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import numpy as np

from rag_lab import note_store

MODEL_NAME = os.environ.get("NOTES_EMBED_MODEL", "BAAI/bge-small-en-v1.5")
CACHE_DIR = Path(__file__).resolve().parents[2] / ".cache" / "fastembed"


@lru_cache(maxsize=1)
def _model():
    from fastembed import TextEmbedding

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return TextEmbedding(model_name=MODEL_NAME, cache_dir=str(CACHE_DIR))


def _normalise(vector) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(vector))
    return vector if norm == 0.0 else vector / norm


def _note_text(note: dict) -> str:
    return f"{note['title']}\n\n{note['content']}".strip()


def index_note(owner_id: int, note_id: int) -> None:
    note = note_store.read_note_for_user(owner_id, note_id)
    vector = _normalise(next(iter(_model().embed([_note_text(note)]))))
    with note_store.connect() as connection:
        connection.execute(
            """INSERT INTO note_embeddings (note_id, model, dim, vector, updated_at)
               VALUES (?, ?, ?, ?, ?)
               ON CONFLICT(note_id) DO UPDATE SET
                   model = excluded.model,
                   dim = excluded.dim,
                   vector = excluded.vector,
                   updated_at = excluded.updated_at""",
            (note_id, MODEL_NAME, int(vector.shape[0]), vector.tobytes(), note["updated_at"]),
        )


def search_notes(
    owner_id: int, query: str, limit: int = 5, min_score: float = 0.0
) -> list[dict]:
    query = (query or "").strip()
    if not query:
        raise ValueError("Search query must not be empty.")
    if not 1 <= limit <= 20:
        raise ValueError("Limit must be between 1 and 20.")

    with note_store.connect() as connection:
        rows = connection.execute(
            """SELECT e.note_id, e.vector FROM note_embeddings AS e
               JOIN notes AS n ON n.id = e.note_id
               WHERE n.owner_id = ? AND e.model = ?""",
            (owner_id, MODEL_NAME),
        ).fetchall()
    if not rows:
        return []

    query_vector = _normalise(next(iter(_model().query_embed(query))))
    matrix = np.stack(
        [np.frombuffer(row["vector"], dtype=np.float32) for row in rows]
    )
    scores = matrix @ query_vector
    notes = {
        note["id"]: note for note in note_store.list_notes_for_user(owner_id, limit=10000)
    }

    results: list[dict] = []
    for index in np.argsort(-scores)[:limit]:
        score = float(scores[index])
        note = notes.get(rows[index]["note_id"])
        if note is not None and score >= min_score:
            results.append({**note, "score": score})
    return results
