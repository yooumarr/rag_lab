
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_openrouter import ChatOpenRouter
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

DEFAULT_PDF_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "The Hundred Page ML Book, Andriy Burkov.pdf"
)


@lru_cache(maxsize=1)
def get_llm() -> Any:
    return ChatOpenRouter(model="qwen/qwen3.7-flash")


@lru_cache(maxsize=1)
def get_default_retriever() -> Any:
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise ValueError("OPENROUTER_API_KEY is required to create document embeddings.")
    doc_loader = PyPDFLoader(str(DEFAULT_PDF_PATH))
    docs = doc_loader.load()
    text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=300, chunk_overlap=50
    )
    splits = text_splitter.split_documents(docs)
    embedding = OpenAIEmbeddings(
        model="openai/text-embedding-3-small",
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
        check_embedding_ctx_length=False,
    )
    vectorstore = Chroma.from_documents(documents=splits, embedding=embedding)
    return vectorstore.as_retriever(search_kwargs={"k": 4})


class LazyRetriever:
    def invoke(self, query: str) -> Any:
        return get_default_retriever().invoke(query)


retriever = LazyRetriever()
llm = get_llm()