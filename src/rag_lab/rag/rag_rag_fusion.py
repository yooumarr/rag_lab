from typing import Any

from langchain_core.load import dumps
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from .strategy_runtime import TokenTrackingLLM, run_strategy_with_metrics


QUERY_PROMPT = ChatPromptTemplate.from_template("""Generate four distinct search queries related to the question, one per line. Return only the queries.
Question: {question}
""")
ANSWER_PROMPT = ChatPromptTemplate.from_template("""Answer the original question using the fused retrieved context and conversation history. Use history to resolve references and prioritize retrieved evidence when they conflict.
Conversation history:
{history}

Fused context:
{context}

Question: {question}
Answer:""")
PARSER = StrOutputParser()


def _parse_queries(text: str, question: str) -> list[str]:
    queries = [line.strip(" -*\t0123456789.") for line in text.splitlines()]
    return list(dict.fromkeys(query for query in queries if query)) or [question]


def reciprocal_rank_fusion(results: list[list[Any]], k: int = 60) -> list[Any]:
    fused_scores: dict[str, float] = {}
    docs_by_serialized: dict[str, Any] = {}
    for docs in results:
        for rank, doc in enumerate(docs, start=1):
            serialized = dumps(doc)
            docs_by_serialized[serialized] = doc
            fused_scores[serialized] = fused_scores.get(serialized, 0.0) + 1.0 / (k + rank)
    return [docs_by_serialized[key] for key, _ in sorted(fused_scores.items(), key=lambda item: item[1], reverse=True)]


def execute_rag_fusion(llm: TokenTrackingLLM, retriever: Any, history: str, question: str) -> dict[str, Any]:
    generated = PARSER.parse(llm.invoke(QUERY_PROMPT.invoke({"question": question})).content)
    queries = _parse_queries(generated, question)
    retrieved_documents = [retriever.invoke(query) for query in queries]
    fused_docs = reciprocal_rank_fusion(retrieved_documents)
    response = PARSER.parse(llm.invoke(ANSWER_PROMPT.invoke({"history": history, "context": fused_docs, "question": question})).content)
    return {
        "response": response,
        "details": {"generated_queries": queries},
        "retrieved_documents": [doc for group in retrieved_documents for doc in group],
    }


def run_rag_fusion_with_metrics(
    query: str,
    conversation_id: str | None = None,
    exchange_limit: int = 5,
    retriever: Any | None = None,
    owner_id: str | None = None,
) -> dict[str, Any]:
    return run_strategy_with_metrics(
        query,
        "RAG fusion",
        lambda llm, active_retriever, history: execute_rag_fusion(
            llm, active_retriever, history, query
        ),
        conversation_id,
        retriever,
        exchange_limit,
        owner_id,
    )
