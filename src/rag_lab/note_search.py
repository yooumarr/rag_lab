"""Owner-scoped semantic search over saved RAG notes."""

from __future__ import annotations

import numpy as np

from rag_lab import note_store
from rag_lab.rag.uploaded_documents import get_embeddings

MODEL_NAME = "openai/text-embedding-3-small"
_INDEX_BATCH_SIZE = 64


def _normalise(vector) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(vector))
    return vector if norm == 0.0 else vector / norm


def _note_text(note: dict) -> str:
    return f"{note['title']}\n\n{note['content']}".strip()


def _store_vectors(notes: list[dict]) -> None:
    if not notes:
        return

    embeddings = get_embeddings()
    for start in range(0, len(notes), _INDEX_BATCH_SIZE):
        batch = notes[start : start + _INDEX_BATCH_SIZE]
        vectors = embeddings.embed_documents([_note_text(note) for note in batch])
        with note_store.connect() as connection:
            connection.executemany(
                """INSERT INTO note_embeddings (note_id, model, dim, vector, updated_at)
                   VALUES (?, ?, ?, ?, ?)
                   ON CONFLICT(note_id) DO UPDATE SET
                       model = excluded.model,
                       dim = excluded.dim,
                       vector = excluded.vector,
                       updated_at = excluded.updated_at""",
                [
                    (
                        note["id"],
                        MODEL_NAME,
                        len(vector),
                        _normalise(vector).tobytes(),
                        note["updated_at"],
                    )
                    for note, vector in zip(batch, vectors, strict=True)
                ],
            )


def index_note(owner_id: int, note_id: int) -> None:
    note = note_store.read_note_for_user(owner_id, note_id)
    _store_vectors([note])


def _reindex_outdated_notes(owner_id: int) -> None:
    notes = note_store.list_notes_for_user(owner_id, limit=10_000)
    if not notes:
        return

    with note_store.connect() as connection:
        indexed_models = {
            row["note_id"]: row["model"]
            for row in connection.execute(
                """SELECT e.note_id, e.model FROM note_embeddings AS e
                   JOIN notes AS n ON n.id = e.note_id
                   WHERE n.owner_id = ?""",
                (owner_id,),
            ).fetchall()
        }

    outdated = [
        note for note in notes if indexed_models.get(note["id"]) != MODEL_NAME
    ]
    _store_vectors(outdated)


def search_notes(
    owner_id: int, query: str, limit: int = 5, min_score: float = 0.0
) -> list[dict]:
    query = (query or "").strip()
    if not query:
        raise ValueError("Search query must not be empty.")
    if not 1 <= limit <= 20:
        raise ValueError("Limit must be between 1 and 20.")

    _reindex_outdated_notes(owner_id)
    with note_store.connect() as connection:
        rows = connection.execute(
            """SELECT e.note_id, e.vector FROM note_embeddings AS e
               JOIN notes AS n ON n.id = e.note_id
               WHERE n.owner_id = ? AND e.model = ?""",
            (owner_id, MODEL_NAME),
        ).fetchall()
    if not rows:
        return []

    query_vector = _normalise(get_embeddings().embed_query(query))
    matrix = np.stack(
        [np.frombuffer(row["vector"], dtype=np.float32) for row in rows]
    )
    scores = matrix @ query_vector
    notes = {
        note["id"]: note for note in note_store.list_notes_for_user(owner_id, limit=10_000)
    }

    results: list[dict] = []
    for index in np.argsort(-scores)[:limit]:
        score = float(scores[index])
        note = notes.get(rows[index]["note_id"])
        if note is not None and score >= min_score:
            results.append({**note, "score": score})
    return results
