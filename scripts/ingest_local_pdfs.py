"""Ingest permitted local PDFs into the shared RAG Lab knowledge base.

Run from the project root:

    uv run python scripts/ingest_local_pdfs.py --dry-run
    uv run python scripts/ingest_local_pdfs.py --max-pages 100

The script discovers PDFs recursively, skips source IDs already present in the
shared index, and stops on the first ingestion failure. It does not delete or
move source files.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path

from rag_lab.knowledge_base import (
    COLLECTION_NAME,
    get_shared_vectorstore,
    ingest_local_pdf,
)

DEFAULT_PDF_ROOT = Path("ML DL SL")
DEFAULT_MANIFEST = Path("scripts/pdf_manifest.json")


@dataclass(frozen=True)
class PdfSource:
    path: Path
    source_id: str
    title: str
    authors: str
    attribution: str


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")[:80] or "pdf"


def _metadata_from_filename(path: Path) -> tuple[str, str, str]:
    """Derive conservative attribution from the filename; review before sharing."""
    stem = path.stem
    title = re.sub(r"\s+", " ", stem).strip()
    authors = "Unknown author"
    attribution = f"{title} (author attribution not verified)"
    return title, authors, attribution


def load_manifest(manifest_path: Path) -> dict[str, dict[str, str]]:
    if not manifest_path.is_file():
        return {}
    with manifest_path.open(encoding="utf-8") as manifest_file:
        data = json.load(manifest_file)
    if not isinstance(data, dict):
        raise SystemExit("PDF manifest must be a JSON object keyed by filename.")
    return data


def discover_pdfs(root: Path, manifest: dict[str, dict[str, str]]) -> list[PdfSource]:
    if not root.is_dir():
        raise SystemExit(f"PDF directory does not exist: {root}")

    sources: list[PdfSource] = []
    seen_ids: set[str] = set()
    for path in sorted(root.rglob("*.pdf")):
        if not path.is_file():
            continue
        entry = manifest.get(path.name)
        if entry:
            title = entry.get("title") or _metadata_from_filename(path)[0]
            authors = entry.get("authors") or "Unknown author"
            attribution = entry.get("attribution") or f"{title} (author attribution not verified)"
            source_id = entry.get("source_id") or f"local-pdf-{_slug(path.stem)}"
        else:
            title, authors, attribution = _metadata_from_filename(path)
            source_id = f"local-pdf-{_slug(path.stem)}"
        if source_id in seen_ids:
            raise SystemExit(f"Duplicate source id would be generated: {source_id}")
        seen_ids.add(source_id)
        sources.append(
            PdfSource(
                path=path,
                source_id=source_id,
                title=title,
                authors=authors,
                attribution=attribution,
            )
        )
    return sources


def delete_source(source_id: str) -> None:
    """Remove all chunks for one source so it can be re-indexed cleanly."""
    store = get_shared_vectorstore()
    if store._collection.count() == 0:
        return
    store.delete(where={"source_id": source_id})


def wipe_shared_kb() -> None:
    """Delete the entire shared knowledge-base collection."""
    store = get_shared_vectorstore()
    client = store._client
    try:
        client.delete_collection(name=COLLECTION_NAME)
        print(f"Deleted shared knowledge-base collection '{COLLECTION_NAME}'.")
    except Exception:
        print(f"Collection '{COLLECTION_NAME}' was not found or could not be deleted.")


def existing_source_ids(batch_size: int = 5000) -> set[str]:
    """Read source IDs in batches; large collections exceed SQLite variable limits."""
    store = get_shared_vectorstore()
    total = store._collection.count()
    if total == 0:
        return set()

    source_ids: set[str] = set()
    offset = 0
    while offset < total:
        result = store._collection.get(
            include=["metadatas"], limit=batch_size, offset=offset
        )
        for metadata in result.get("metadatas") or []:
            if metadata and metadata.get("source_id"):
                source_ids.add(str(metadata["source_id"]))
        offset += batch_size
    return source_ids


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pdf-root",
        type=Path,
        default=DEFAULT_PDF_ROOT,
        help="Directory containing PDFs; searched recursively (default: ML DL SL).",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        help="Optional page limit per PDF for a trial run.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List discovered PDFs and planned source IDs without indexing.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
        help="JSON manifest with clean titles/authors keyed by PDF filename.",
    )
    parser.add_argument(
        "--reindex",
        action="store_true",
        help="Delete and re-index every discovered PDF, even if already indexed.",
    )
    parser.add_argument(
        "--wipe",
        action="store_true",
        help="Delete the entire shared knowledge-base collection and exit.",
    )
    args = parser.parse_args()

    if args.wipe:
        wipe_shared_kb()
        return

    manifest = load_manifest(args.manifest)
    sources = discover_pdfs(args.pdf_root, manifest)
    if not sources:
        print(f"No PDFs found under {args.pdf_root}")
        return

    indexed = set() if args.dry_run else existing_source_ids()
    pending = [source for source in sources if args.reindex or source.source_id not in indexed]
    print(f"Found {len(sources)} PDF(s); {len(pending)} pending.")

    if args.dry_run:
        for source in pending:
            print(f"{source.source_id}: {source.path}")
        return

    for position, source in enumerate(pending, start=1):
        print(f"[{position}/{len(pending)}] {source.path.name}")
        if args.reindex and source.source_id in indexed:
            delete_source(source.source_id)
        chunk_count = ingest_local_pdf(
            source.path,
            title=source.title,
            authors=source.authors,
            attribution=source.attribution,
            source_id=source.source_id,
            max_pages=args.max_pages,
        )
        print(f"  indexed {chunk_count} chunks")

    print(f"Done. Indexed {len(pending)} PDF(s).")


if __name__ == "__main__":
    main()
