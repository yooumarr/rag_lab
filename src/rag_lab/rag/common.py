
from functools import lru_cache
from typing import Any

from dotenv import load_dotenv
from langchain_openrouter import ChatOpenRouter

load_dotenv()


@lru_cache(maxsize=1)
def get_llm() -> Any:
    return ChatOpenRouter(model="qwen/qwen3.7-flash")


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