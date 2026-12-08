from typing import Any

from langchain_core.load import dumps, loads
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from .strategy_runtime import TokenTrackingLLM, run_strategy_with_metrics


QUERY_PROMPT = ChatPromptTemplate.from_template("""Generate five distinct alternative phrasings of the question, one per line. Return only the queries.
Question: {question}
""")
ANSWER_PROMPT = ChatPromptTemplate.from_template("""Answer the question using the retrieved context and conversation history. Use history to resolve references; prioritize retrieved evidence when they conflict.
Conversation history:
{history}

Context:
{context}

Question: {question}
Answer:""")
PARSER = StrOutputParser()


def _parse_queries(text: str, question: str) -> list[str]:
    queries = [line.strip(" -*\t0123456789.") for line in text.splitlines()]
    return list(dict.fromkeys(query for query in queries if query)) or [question]


def get_unique_union(document_groups: list[list[Any]]) -> list[Any]:
    seen: set[str] = set()
    unique_docs = []
    for docs in document_groups:
        for doc in docs:
            serialized = dumps(doc)
            if serialized not in seen:
                seen.add(serialized)
                unique_docs.append(loads(serialized))
    return unique_docs


def execute_multi_query(llm: TokenTrackingLLM, retriever: Any, history: str, question: str) -> dict[str, Any]:
    generated = PARSER.parse(llm.invoke(QUERY_PROMPT.invoke({"question": question})).content)
    queries = _parse_queries(generated, question)
    retrieved_documents = [retriever.invoke(query) for query in queries]
    docs = get_unique_union(retrieved_documents)
    response = PARSER.parse(llm.invoke(ANSWER_PROMPT.invoke({"history": history, "context": docs, "question": question})).content)
    return {
        "response": response,
        "details": {"generated_queries": queries},
        "retrieved_documents": [doc for group in retrieved_documents for doc in group],
    }


def run_multi_query_with_metrics(
    query: str,
    conversation_id: str | None = None,
    exchange_limit: int = 5,
    retriever: Any | None = None,
    owner_id: str | None = None,
) -> dict[str, Any]:
    return run_strategy_with_metrics(
        query,
        "Multi query",
        lambda llm, active_retriever, history: execute_multi_query(
            llm, active_retriever, history, query
        ),
        conversation_id,
        retriever,
        exchange_limit,
        owner_id,
    )
