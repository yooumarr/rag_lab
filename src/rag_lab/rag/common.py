
import os
from functools import lru_cache
from typing import Any

from dotenv import load_dotenv
from langchain_openrouter import ChatOpenRouter

load_dotenv()


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


MAX_OUTPUT_TOKENS = _env_int("RAG_LAB_MAX_OUTPUT_TOKENS", 800)


@lru_cache(maxsize=1)
def get_llm() -> Any:
    # effort "none" keeps output tokens = visible content; hidden reasoning
    # could otherwise consume the whole max_tokens cap and return empty text.
    return ChatOpenRouter(
        model="qwen/qwen3.7-flash",
        max_tokens=MAX_OUTPUT_TOKENS,
        reasoning={"effort": "none"},
    )


def get_retriever(uploaded_retriever: Any | None = None) -> Any:
    from rag_lab.knowledge_base import get_retriever as build_knowledge_retriever

    return build_knowledge_retriever(uploaded_retriever)


def get_default_retriever() -> Any:
    return get_retriever()


class LazyRetriever:
    def invoke(self, query: str) -> Any:
        return get_default_retriever().invoke(query)


retriever = LazyRetriever()
llm = get_llm()