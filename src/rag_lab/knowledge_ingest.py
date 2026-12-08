"""Ingest curated documentation and explicitly permitted local PDFs."""

from __future__ import annotations

import argparse
from pathlib import Path

from rag_lab.knowledge_base import (
    CURATED_SOURCES,
    ingest_local_pdf,
    ingest_public_sources,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ingest curated ML/DL knowledge into the shared KB."
    )
    parser.add_argument(
        "--source",
        action="append",
        choices=[source.source_id for source in CURATED_SOURCES],
        help="Curated web source to ingest; may be repeated.",
    )
    parser.add_argument(
        "--max-pages-per-source", type=int, default=8,
        help="Maximum pages to fetch per curated source (default: 8).",
    )
    parser.add_argument(
        "--delay-seconds", type=float, default=1.0,
        help="Minimum delay between curated page requests (default: 1 second).",
    )
    parser.add_argument(
        "--pdf", type=Path,
        help="Local PDF to ingest. Requires --pdf-title, --pdf-authors, and --pdf-attribution.",
    )
    parser.add_argument("--pdf-title", help="Book title for attribution metadata.")
    parser.add_argument("--pdf-authors", help="Author names for attribution metadata.")
    parser.add_argument("--pdf-attribution", help="Required credit/attribution notice.")
    parser.add_argument("--pdf-source-id", help="Stable source id; defaults to a PDF path hash.")
    parser.add_argument(
        "--pdf-max-pages", type=int,
        help="Optional page limit for a trial ingestion.",
    )
    args = parser.parse_args()

    if bool(args.pdf) != bool(args.pdf_title and args.pdf_authors and args.pdf_attribution):
        parser.error("--pdf requires --pdf-title, --pdf-authors, and --pdf-attribution.")
    if args.pdf_max_pages is not None and args.pdf_max_pages < 1:
        parser.error("--pdf-max-pages must be positive.")

    results: dict[str, int] = {}
    if args.source or not args.pdf:
        results.update(
            ingest_public_sources(
                source_ids=set(args.source) if args.source else None,
                max_pages_per_source=args.max_pages_per_source,
                delay_seconds=args.delay_seconds,
            )
        )
    if args.pdf:
        results[args.pdf_source_id or args.pdf.stem] = ingest_local_pdf(
            args.pdf,
            title=args.pdf_title,
            authors=args.pdf_authors,
            attribution=args.pdf_attribution,
            source_id=args.pdf_source_id,
            max_pages=args.pdf_max_pages,
        )

    for source_id, chunk_count in results.items():
        print(f"{source_id}: indexed {chunk_count} chunks")
    print(f"Total indexed chunks: {sum(results.values())}")


if __name__ == "__main__":
    main()
