"""Golden-query evaluation for RAG Lab retrieval and answer quality.

Phase A (default): retrieval-only. Runs each golden query against the shared
knowledge base, reports which expected sources were hit, and computes recall
over the retrieved set and its top-4 slice. Costs one embedding call per query.

Phase B (--judge): generates an answer with the configured LLM, then runs two
LLM-as-judge checks (faithfulness against the retrieved context, and whether
the answer directly addresses the question). Judge output is printed next to
the answer and evidence so a human can calibrate the judge before trusting it.
Costs roughly three LLM calls per judged query.

Every number printed by this script comes from a real run. Failed or
unparsable judge calls are reported as errors and excluded from averages.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rag_lab.knowledge_base import get_retriever

DEFAULT_GOLDEN = Path(__file__).resolve().parent / "golden_queries.json"
MAX_CONTEXT_CHARS_PER_DOC = 1200
EXCERPT_PREVIEW_CHARS = 240


def _load_golden(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    queries = data.get("queries", [])
    if not queries:
        raise SystemExit(f"No queries found in {path}")
    for item in queries:
        if "question" not in item:
            raise SystemExit(f"Golden query missing 'question': {item}")
    return queries


def _source_text(document) -> str:
    metadata = document.metadata or {}
    return " ".join(
        str(metadata.get(key, ""))
        for key in ("source_id", "source_name", "source")
    ).lower()


def _matched_patterns(document, patterns: list[str]) -> list[str]:
    haystack = _source_text(document)
    return [p for p in patterns if p.lower() in haystack]


def _format_context(documents) -> str:
    parts = []
    for index, document in enumerate(documents, start=1):
        metadata = document.metadata or {}
        source_name = (
            metadata.get("source_name")
            or metadata.get("source")
            or "Unknown source"
        )
        page = metadata.get("page")
        location = f", page {page}" if page not in (None, "unknown") else ""
        text = document.page_content.strip()[:MAX_CONTEXT_CHARS_PER_DOC]
        parts.append(f"[{index}] {source_name}{location}\n{text}")
    return "\n\n".join(parts)


def _parse_judge_json(text: str) -> dict | None:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`").strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end == -1:
        return None
    try:
        return json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError:
        return None


def _usage(message) -> tuple[int, int]:
    usage = getattr(message, "usage_metadata", None) or {}
    return (
        int(usage.get("input_tokens", 0) or 0),
        int(usage.get("output_tokens", 0) or 0),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--golden",
        type=Path,
        default=DEFAULT_GOLDEN,
        help="Path to the golden query set (default: eval/golden_queries.json).",
    )
    parser.add_argument(
        "--judge",
        action="store_true",
        help="Generate answers and run LLM-as-judge checks (costs API calls).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only evaluate the first N queries.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Write a JSONL report of the full run to this path.",
    )
    args = parser.parse_args()

    golden = _load_golden(args.golden)
    if args.limit is not None:
        if args.limit < 1:
            raise SystemExit("--limit must be positive.")
        golden = golden[: args.limit]

    retriever = get_retriever()
    llm = None
    if args.judge:
        from rag_lab.rag.common import get_llm

        llm = get_llm()

    rows: list[dict] = []
    total_tokens_in = 0
    total_tokens_out = 0

    for position, item in enumerate(golden, start=1):
        question = item["question"].strip()
        expected = [str(p) for p in item.get("expected_sources", [])]
        row: dict = {"id": item.get("id", f"query-{position}"), "question": question}

        try:
            documents = retriever.invoke(question)
        except Exception as exc:
            row["error"] = f"retrieval failed: {exc}"
            rows.append(row)
            print(f"[{position}/{len(golden)}] {row['id']}: RETRIEVAL ERROR {exc}")
            continue

        matched_all = []
        for document in documents:
            for pattern in _matched_patterns(document, expected):
                if pattern not in matched_all:
                    matched_all.append(pattern)
        recall_retrieved = (
            len(matched_all) / len(expected) if expected else None
        )
        matched_top4 = []
        for document in documents[:4]:
            for pattern in _matched_patterns(document, expected):
                if pattern not in matched_top4:
                    matched_top4.append(pattern)
        recall_top4 = len(matched_top4) / len(expected) if expected else None

        row.update(
            {
                "retrieved": len(documents),
                "matched_sources": matched_all,
                "missing_sources": [p for p in expected if p not in matched_all],
                "recall_retrieved": recall_retrieved,
                "recall_top4": recall_top4,
            }
        )
        print(
            f"[{position}/{len(golden)}] {row['id']}: "
            f"retrieved={len(documents)} "
            f"recall@{len(documents)}={recall_retrieved if recall_retrieved is not None else 'n/a'} "
            f"recall@4={recall_top4 if recall_top4 is not None else 'n/a'} "
            f"missing={row['missing_sources'] or 'none'}"
        )

        if args.judge and documents:
            context = _format_context(documents)
            answer_prompt = (
                "Answer the question using only the provided context. If the "
                "context is insufficient, say so plainly.\n\n"
                f"Context:\n{context}\n\nQuestion: {question}"
            )
            try:
                answer_message = llm.invoke(answer_prompt)
                answer = str(answer_message.content).strip()
                tokens_in, tokens_out = _usage(answer_message)
                total_tokens_in += tokens_in
                total_tokens_out += tokens_out
            except Exception as exc:
                row["error"] = f"answer generation failed: {exc}"
                rows.append(row)
                print(f"    answer generation ERROR: {exc}")
                continue

            faithfulness_prompt = (
                "You are a strict evaluator. Check every substantive factual "
                "claim in the ANSWER against the CONTEXT. The answer is "
                "supported only if every substantive claim appears in or is "
                "directly entailed by the CONTEXT.\n\n"
                f"CONTEXT:\n{context}\n\nANSWER:\n{answer}\n\n"
                'Return ONLY this JSON: {"supported": true or false, '
                '"unsupported_claims": ["..."], "reason": "one sentence"}'
            )
            directness_prompt = (
                "You are a strict evaluator. Given the QUESTION and ANSWER, "
                "judge whether the ANSWER directly and completely addresses "
                "the question, without fluff, deflection, or refusal.\n\n"
                f"QUESTION:\n{question}\n\nANSWER:\n{answer}\n\n"
                'Return ONLY this JSON: {"direct": true or false, '
                '"complete": true or false, "reason": "one sentence"}'
            )

            try:
                faith_message = llm.invoke(faithfulness_prompt)
                tokens_in, tokens_out = _usage(faith_message)
                total_tokens_in += tokens_in
                total_tokens_out += tokens_out
                faith_raw = _parse_judge_json(str(faith_message.content))
            except Exception as exc:
                faith_raw = None
                row["faithfulness_error"] = str(exc)
            try:
                direct_message = llm.invoke(directness_prompt)
                tokens_in, tokens_out = _usage(direct_message)
                total_tokens_in += tokens_in
                total_tokens_out += tokens_out
                direct_raw = _parse_judge_json(str(direct_message.content))
            except Exception as exc:
                direct_raw = None
                row["directness_error"] = str(exc)

            row.update(
                {
                    "answer": answer,
                    "faithfulness_raw": faith_raw,
                    "directness_raw": direct_raw,
                }
            )
            supported = (
                bool(faith_raw.get("supported"))
                if isinstance(faith_raw, dict)
                else None
            )
            direct = (
                bool(direct_raw.get("direct"))
                if isinstance(direct_raw, dict)
                else None
            )
            row["supported"] = supported
            row["direct"] = direct
            print(
                f"    answer tokens: in={tokens_in} out={tokens_out} | "
                f"supported={supported} direct={direct}"
            )
            print(f"    ANSWER: {answer[:EXCERPT_PREVIEW_CHARS]}...")
            if isinstance(faith_raw, dict):
                print(f"    faithfulness reason: {faith_raw.get('reason')}")
            if isinstance(direct_raw, dict):
                print(f"    directness reason: {direct_raw.get('reason')}")

        rows.append(row)

    print("\n=== Summary ===")
    recalls_retrieved = [
        row["recall_retrieved"] for row in rows if row.get("recall_retrieved") is not None
    ]
    recalls_top4 = [
        row["recall_top4"] for row in rows if row.get("recall_top4") is not None
    ]
    if recalls_retrieved:
        print(f"Mean recall@retrieved: {sum(recalls_retrieved) / len(recalls_retrieved):.3f}")
    if recalls_top4:
        print(f"Mean recall@4: {sum(recalls_top4) / len(recalls_top4):.3f}")

    if args.judge:
        supported_scores = [
            row["supported"] for row in rows if row.get("supported") is not None
        ]
        direct_scores = [
            row["direct"] for row in rows if row.get("direct") is not None
        ]
        if supported_scores:
            print(
                f"Faithfulness (LLM judge, supported rate): "
                f"{sum(supported_scores) / len(supported_scores):.3f} "
                f"over {len(supported_scores)} judged queries"
            )
        if direct_scores:
            print(
                f"Directness (LLM judge, direct rate): "
                f"{sum(direct_scores) / len(direct_scores):.3f} "
                f"over {len(direct_scores)} judged queries"
            )
        print(f"Total judge/answer tokens: in={total_tokens_in} out={total_tokens_out}")
        print(
            "Calibration reminder: verify these verdicts against the printed "
            "evidence yourself before trusting the judge."
        )

    errors = [row for row in rows if row.get("error")]
    if errors:
        print(f"{len(errors)} query(ies) errored and are excluded from averages.")

    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with args.report.open("w", encoding="utf-8") as report_file:
            for row in rows:
                report_file.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"Wrote report to {args.report}")


if __name__ == "__main__":
    main()
