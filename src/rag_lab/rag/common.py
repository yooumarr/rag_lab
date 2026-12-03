
from functools import lru_cache
from typing import Any

from dotenv import load_dotenv
from langchain_openrouter import ChatOpenRouter

load_dotenv()


@lru_cache(maxsize=1)
def get_llm() -> Any:
    return ChatOpenRouter(model="qwen/qwen3.7-flash")


def get_default_retriever() -> Any:
    raise ValueError("Upload one or more PDF documents before asking a question.")


class LazyRetriever:
    def invoke(self, query: str) -> Any:
        return get_default_retriever().invoke(query)


retriever = LazyRetriever()
llm = get_llm()