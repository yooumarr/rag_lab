import hashlib
import io
import os
from functools import lru_cache
from typing import Any
from uuid import uuid4

from dotenv import load_dotenv
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_openrouter import ChatOpenRouter
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

load_dotenv()


@lru_cache(maxsize=1)
def get_chat_model() -> Any:
    return ChatOpenRouter(model="qwen/qwen3.7-flash")


@lru_cache(maxsize=1)
def get_embeddings() -> OpenAIEmbeddings:
    return OpenAIEmbeddings(
        model="openai/text-embedding-3-small",
        base_url="https://openrouter.ai/api/v1",
        api_key=os.getenv("OPENROUTER_API_KEY"),
        check_embedding_ctx_length=False,
    )


def build_uploaded_pdf_retriever(files: list[tuple[str, bytes]]) -> tuple[Any, str]:
    if not files:
        raise ValueError("Upload at least one PDF before building the knowledge base.")

    documents: list[Document] = []
    content_hash = hashlib.sha256()
    for filename, file_bytes in files:
        content_hash.update(filename.encode("utf-8"))
        content_hash.update(file_bytes)
        reader = PdfReader(io.BytesIO(file_bytes))
        for page_number, page in enumerate(reader.pages, start=1):
            page_text = page.extract_text() or ""
            if page_text.strip():
                documents.append(
                    Document(
                        page_content=page_text,
                        metadata={"source": filename, "page": page_number},
                    )
                )

    if not documents:
        raise ValueError("No readable text was found in the uploaded PDF files.")

    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=300,
        chunk_overlap=50,
        disallowed_special=(),
    )
    splits = splitter.split_documents(documents)
    collection_name = f"upload_{uuid4().hex}"
    vectorstore = Chroma.from_documents(
        documents=splits,
        embedding=get_embeddings(),
        collection_name=collection_name,
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
    retriever._uploaded_vectorstore = vectorstore
    return retriever, content_hash.hexdigest()
