"""Curated shared knowledge and hybrid retrieval over shared/private PDFs."""

from __future__ import annotations

import hashlib
import os
import time
import urllib.error
import urllib.parse
import urllib.robotparser
from collections import deque
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from urllib.request import Request, urlopen

from bs4 import BeautifulSoup

from pypdf.errors import LimitReachedError, PdfReadError
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag_lab.rag.uploaded_documents import get_embeddings

COLLECTION_NAME = "rag_lab_shared_knowledge"
USER_AGENT = "RAGLabKnowledgeBase/1.0"
TOP_K_PER_COLLECTION = 4
CHUNK_SIZE = 300
CHUNK_OVERLAP = 50


@dataclass(frozen=True)
class KnowledgeSource:
    source_id: str
    name: str
    seed_url: str
    allowed_path_prefix: str
    license_name: str
    license_url: str
    review_status: str = "unreviewed"
    review_reason: str = ""


CURATED_SOURCES = (
    KnowledgeSource(
        source_id="scikit-learn",
        name="scikit-learn User Guide",
        seed_url="https://scikit-learn.org/stable/user_guide.html",
        allowed_path_prefix="/stable/",
        license_name="BSD-3-Clause",
        license_url="https://github.com/scikit-learn/scikit-learn/blob/main/COPYING",
        review_status="reviewed",
    ),
    KnowledgeSource(
        source_id="pytorch",
        name="PyTorch Documentation",
        seed_url="https://docs.pytorch.org/docs/stable/index.html",
        allowed_path_prefix="/docs/",
        license_name="BSD-style license",
        license_url="https://github.com/pytorch/pytorch/blob/main/LICENSE",
        review_status="reviewed",
    ),
    KnowledgeSource(
        source_id="huggingface-transformers",
        name="Hugging Face Transformers Documentation",
        seed_url="https://huggingface.co/docs/transformers/index",
        allowed_path_prefix="/docs/transformers/",
        license_name="Apache-2.0",
        license_url="https://github.com/huggingface/transformers/blob/main/LICENSE",
        review_status="reviewed",
        review_reason="Official documentation; robots.txt and license reviewed.",
    ),
    KnowledgeSource("google-ml-crash-course", "Google ML Crash Course", "https://developers.google.com/machine-learning/crash-course", "/machine-learning/", "Unverified", "https://developers.google.com/terms"),
    KnowledgeSource("stanford-cs229", "Stanford CS229", "https://cs229.stanford.edu/", "/", "Unverified", "https://cs229.stanford.edu/", review_status="skipped", review_reason="Current course documents require Stanford login; no authentication or access restrictions will be bypassed."),
    KnowledgeSource("mathematics-for-ml", "Mathematics for Machine Learning", "https://mml-book.github.io/", "/", "Unverified", "https://mml-book.github.io/"),
    KnowledgeSource("google-rules-of-ml", "Google Rules of Machine Learning", "https://developers.google.com/machine-learning/guides/rules-of-ml", "/machine-learning/", "Unverified", "https://developers.google.com/terms"),
    KnowledgeSource("kaggle-learn", "Kaggle Learn", "https://www.kaggle.com/learn", "/learn", "Unverified", "https://www.kaggle.com/general/terms"),
    KnowledgeSource("deep-learning-textbook", "Deep Learning Textbook", "https://www.deeplearningbook.org/", "/", "Unverified", "https://www.deeplearningbook.org/", review_status="skipped", review_reason="Publisher contract and the site FAQ restrict easy copying; do not ingest without permission."),
    KnowledgeSource("d2l", "Dive into Deep Learning", "https://d2l.ai/", "/", "Unverified", "https://d2l.ai/"),
    KnowledgeSource("pytorch-tutorials", "PyTorch Tutorials", "https://pytorch.org/tutorials/", "/tutorials/", "Unverified", "https://pytorch.org/tutorials/"),
    KnowledgeSource("tensorflow-tutorials", "TensorFlow Tutorials", "https://www.tensorflow.org/tutorials", "/tutorials", "Unverified", "https://www.tensorflow.org/tutorials"),
    KnowledgeSource("mit-6s191", "MIT 6.S191 Introduction to Deep Learning", "https://introtodeeplearning.com/", "/", "Unverified", "https://introtodeeplearning.com/"),
    KnowledgeSource("stanford-cs231n", "Stanford CS231n", "https://cs231n.stanford.edu/", "/", "Unverified", "https://cs231n.stanford.edu/"),
    KnowledgeSource("neural-networks-deep-learning", "Neural Networks and Deep Learning", "http://neuralnetworksanddeeplearning.com/", "/", "Unverified", "http://neuralnetworksanddeeplearning.com/", review_status="skipped", review_reason="Author has taken the book down; do not use archived copies."),
    KnowledgeSource("fast-ai", "fast.ai Practical Deep Learning", "https://course.fast.ai/", "/", "Unverified", "https://course.fast.ai/"),
    KnowledgeSource("huggingface-learning-hub", "Hugging Face Learning Hub", "https://huggingface.co/learn", "/learn", "Unverified", "https://huggingface.co/learn"),
    KnowledgeSource("huggingface-nlp-course", "Hugging Face NLP Course", "https://huggingface.co/learn/nlp-course/", "/learn/nlp-course/", "Apache-2.0", "https://huggingface.co/learn/nlp-course/", review_status="reviewed", review_reason="Official course page explicitly states Apache 2.0 licensing."),
    KnowledgeSource("stanford-cs224n", "Stanford CS224N", "https://web.stanford.edu/class/cs224n/", "/class/cs224n/", "Unverified", "https://web.stanford.edu/class/cs224n/"),
    KnowledgeSource("attention-is-all-you-need", "Attention Is All You Need", "https://arxiv.org/abs/1706.03762", "/", "Unverified", "https://arxiv.org/help/api/user-manual"),
    KnowledgeSource("illustrated-transformer", "The Illustrated Transformer", "https://jalammar.github.io/illustrated-transformer/", "/", "Unverified", "https://jalammar.github.io/illustrated-transformer/"),
    KnowledgeSource("karpathy-zero-to-hero", "Andrej Karpathy Neural Networks: Zero to Hero", "https://github.com/karpathy/nn-zero-to-hero", "/", "MIT", "https://github.com/karpathy/nn-zero-to-hero", review_status="reviewed", review_reason="Official repository is MIT-licensed; ingest only its own README and notebook assets."),
    KnowledgeSource("llm-course", "The LLM Course", "https://github.com/mlabonne/llm-course", "/", "Apache-2.0", "https://github.com/mlabonne/llm-course", review_status="reviewed", review_reason="Official repository is Apache-2.0 licensed; ingest only its own README and notebook assets."),
    KnowledgeSource("rag-original-paper", "Retrieval-Augmented Generation Original Paper", "https://arxiv.org/abs/2005.11401", "/", "Unverified", "https://arxiv.org/help/api/user-manual"),
    KnowledgeSource("llamaindex-docs", "LlamaIndex Documentation", "https://docs.llamaindex.ai/", "/", "Unverified", "https://docs.llamaindex.ai/"),
    KnowledgeSource("langchain-docs", "LangChain Documentation", "https://docs.langchain.com/", "/", "Unverified", "https://docs.langchain.com/"),
    KnowledgeSource("sentence-transformers-docs", "Sentence Transformers Documentation", "https://www.sbert.net/", "/", "Unverified", "https://www.sbert.net/"),
    KnowledgeSource("faiss-wiki", "FAISS Documentation", "https://github.com/facebookresearch/faiss/wiki", "/", "MIT", "https://github.com/facebookresearch/faiss", review_status="reviewed", review_reason="Official FAISS repository is MIT-licensed; restrict ingestion to its wiki."),
    KnowledgeSource("ragas-docs", "Ragas Documentation", "https://docs.ragas.io/", "/", "Unverified", "https://docs.ragas.io/"),
    KnowledgeSource("qdrant-docs", "Qdrant Documentation", "https://qdrant.tech/documentation/", "/documentation/", "Unverified", "https://qdrant.tech/documentation/"),
    KnowledgeSource("pinecone-learning", "Pinecone Learning Center", "https://www.pinecone.io/learn/", "/learn/", "Unverified", "https://www.pinecone.io/learn/"),
    KnowledgeSource("made-with-ml", "Made With ML", "https://madewithml.com/", "/", "Unverified", "https://madewithml.com/"),
    KnowledgeSource("mlflow-docs", "MLflow Documentation", "https://mlflow.org/docs/latest/", "/docs/", "Unverified", "https://mlflow.org/docs/latest/"),
    KnowledgeSource("fullstack-deep-learning", "Full Stack Deep Learning", "https://fullstackdeeplearning.com/", "/", "Unverified", "https://fullstackdeeplearning.com/"),
    KnowledgeSource("tfx-docs", "TensorFlow Extended", "https://www.tensorflow.org/tfx/", "/tfx/", "Unverified", "https://www.tensorflow.org/tfx/"),
)


def _knowledge_base_path() -> Path:
    default_path = Path.home() / ".local" / "share" / "rag-lab" / "knowledge-base"
    return Path(os.environ.get("RAG_LAB_KB_PATH", str(default_path)))


@lru_cache(maxsize=1)
def get_shared_vectorstore() -> Chroma:
    path = _knowledge_base_path()
    path.mkdir(parents=True, exist_ok=True)
    return Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=str(path),
        embedding_function=get_embeddings(),
    )


def shared_document_count() -> int:
    return int(get_shared_vectorstore()._collection.count())


def _normalise_url(url: str) -> str:
    parsed = urllib.parse.urlsplit(url)
    return urllib.parse.urlunsplit(
        (parsed.scheme, parsed.netloc.lower(), parsed.path or "/", "", "")
    )


def _url_allowed(source: KnowledgeSource, url: str) -> bool:
    parsed = urllib.parse.urlsplit(url)
    seed = urllib.parse.urlsplit(source.seed_url)
    return (
        parsed.scheme == "https"
        and parsed.netloc.lower() == seed.netloc.lower()
        and parsed.path.startswith(source.allowed_path_prefix)
    )


def _robots_parser(source: KnowledgeSource) -> urllib.robotparser.RobotFileParser:
    parsed = urllib.parse.urlsplit(source.seed_url)
    robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"
    parser = urllib.robotparser.RobotFileParser(robots_url)
    parser.read()
    return parser


def crawl_source(
    source: KnowledgeSource,
    max_pages: int = 10,
    delay_seconds: float = 1.0,
) -> list[Document]:
    """Crawl a small, allowlisted set of pages while respecting robots.txt."""
    if max_pages < 1:
        raise ValueError("max_pages must be at least 1")

    robots = _robots_parser(source)
    queue = deque([_normalise_url(source.seed_url)])
    visited: set[str] = set()
    documents: list[Document] = []

    while queue and len(visited) < max_pages:
        url = queue.popleft()
        if url in visited:
            continue
        visited.add(url)
        if not _url_allowed(source, url) or not robots.can_fetch(USER_AGENT, url):
            continue

        request = Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urlopen(request, timeout=20) as response:
                final_url = _normalise_url(response.geturl())
                content_type = response.headers.get_content_type()
                if (
                    content_type not in {"text/html", "application/xhtml+xml"}
                    or not _url_allowed(source, final_url)
                    or not robots.can_fetch(USER_AGENT, final_url)
                ):
                    continue
                html = response.read().decode("utf-8", errors="replace")
        except (OSError, urllib.error.URLError, urllib.error.HTTPError):
            continue

        soup = BeautifulSoup(html, "html.parser")
        for tag in soup(
            ["script", "style", "nav", "footer", "header", "aside", "noscript", "form"]
        ):
            tag.decompose()

        main = soup.find("main") or soup.find("article") or soup.body or soup
        text = "\n".join(
            line.strip() for line in main.get_text("\n").splitlines() if line.strip()
        )[:60_000]
        if len(text) >= 300:
            title_tag = soup.find("title")
            title = title_tag.get_text(" ", strip=True) if title_tag else source.name
            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source_id": source.source_id,
                        "source_type": "curated_web",
                        "source_name": source.name,
                        "source_url": final_url,
                        "title": title[:300],
                        "license": source.license_name,
                        "license_url": source.license_url,
                        "ingested_at": datetime.now(UTC).isoformat(),
                    },
                )
            )

        for link in soup.select("a[href]"):
            href = link["href"]
            href = href if isinstance(href, str) else None
            candidate = _normalise_url(urllib.parse.urljoin(final_url, href))
            if candidate not in visited and _url_allowed(source, candidate):
                queue.append(candidate)
        time.sleep(max(0.0, delay_seconds))

    return documents


def _clean_text(text: str) -> str:
    """Remove lone surrogates that UTF-8 cannot encode."""
    return text.encode("utf-8", errors="surrogatepass").decode("utf-8", errors="ignore")


def _upsert_documents(documents: list[Document]) -> int:
    if not documents:
        return 0

    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        disallowed_special=(),
    )
    chunks = splitter.split_documents(documents)
    chunk_numbers: dict[tuple[str, str], int] = {}
    chunk_ids: list[str] = []
    for chunk in chunks:
        source_id = str(chunk.metadata.get("source_id", "unknown"))
        source_url = str(chunk.metadata.get("source_url", "unknown"))
        key = (source_id, source_url)
        chunk_index = chunk_numbers.get(key, 0)
        chunk_numbers[key] = chunk_index + 1
        chunk.metadata["chunk_index"] = chunk_index
        chunk_ids.append(
            hashlib.sha256(
                f"{source_id}\0{source_url}\0{chunk_index}".encode("utf-8")
            ).hexdigest()
        )

    store = get_shared_vectorstore()
    source_ids = {str(chunk.metadata.get("source_id", "unknown")) for chunk in chunks}
    new_ids = set(chunk_ids)
    for source_id in source_ids:
        existing = store.get(where={"source_id": source_id}, include=["metadatas"])
        stale_ids = [
            item_id
            for item_id in existing["ids"]
            if item_id not in new_ids
        ]
        if stale_ids:
            store.delete(ids=stale_ids)
    store.add_documents(chunks, ids=chunk_ids)
    return len(chunks)


def ingest_public_sources(
    source_ids: set[str] | None = None,
    max_pages_per_source: int = 10,
    delay_seconds: float = 1.0,
) -> dict[str, int]:
    """Ingest only sources whose license and crawl rules have been reviewed."""
    selected = [
        source
        for source in CURATED_SOURCES
        if source.review_status == "reviewed"
        and (source_ids is None or source.source_id in source_ids)
    ]
    unknown = source_ids - {source.source_id for source in CURATED_SOURCES} if source_ids else set()
    if unknown:
        raise ValueError(f"Unknown source ids: {', '.join(sorted(unknown))}")

    results: dict[str, int] = {}
    for source in selected:
        if source.review_status != "reviewed":
            continue
        documents = crawl_source(
            source,
            max_pages=max_pages_per_source,
            delay_seconds=delay_seconds,
        )
        results[source.source_id] = _upsert_documents(documents)
    return results


def ingest_local_pdf(
    pdf_path: Path,
    title: str,
    authors: str,
    attribution: str,
    source_id: str | None = None,
    max_pages: int | None = None,
) -> int:
    """Index an explicitly permitted local PDF with attribution metadata."""
    pdf_path = pdf_path.resolve()
    if not pdf_path.is_file() or pdf_path.suffix.lower() != ".pdf":
        raise ValueError("A valid PDF file is required.")
    if not title.strip() or not authors.strip() or not attribution.strip():
        raise ValueError("Title, authors, and attribution are required.")

    if max_pages is not None and max_pages < 1:
        raise ValueError("max_pages must be positive.")

    from pypdf import PdfReader

    reader = PdfReader(str(pdf_path))
    page_count = len(reader.pages)
    if max_pages is not None:
        page_count = min(page_count, max_pages)

    source_id = source_id or f"local-pdf-{hashlib.sha256(str(pdf_path).encode('utf-8')).hexdigest()}"
    documents = []
    skipped_pages: list[int] = []
    for page_number in range(1, page_count + 1):
        page = reader.pages[page_number - 1]
        try:
            text = page.extract_text() or ""
        except (LimitReachedError, PdfReadError):
            skipped_pages.append(page_number)
            continue

        text = _clean_text(text).strip()
        if not text:
            continue
        documents.append(
            Document(
                page_content=text,
                metadata={
                    "source_id": source_id,
                    "source_type": "local_pdf",
                    "source_name": title,
                    "source_url": f"local-pdf://{source_id}",
                    "title": title,
                    "authors": authors,
                    "attribution": attribution,
                    "license": "permission granted by the source owner",
                    "page": page_number,
                    "ingested_at": datetime.now(UTC).isoformat(),
                },
            )
        )

    if not documents:
        raise ValueError(
            "The PDF contains no extractable pages. "
            "It may be malformed, encrypted, or contain unsupported content."
        )
    if skipped_pages:
        print(
            f"Skipped {len(skipped_pages)} page(s) that pypdf could not parse: "
            f"{skipped_pages[:20]}{'...' if len(skipped_pages) > 20 else ''}"
        )
    return _upsert_documents(documents)


def add_user_upload_to_shared(
    uploaded_retriever, owner_id: str, upload_fingerprint: str
) -> int:
    """Add explicitly consented uploaded PDF chunks to the shared collection."""
    private_store = getattr(uploaded_retriever, "_uploaded_vectorstore", None)
    if private_store is None:
        raise ValueError("The uploaded-document index is unavailable.")

    stored = private_store.get(include=["documents", "metadatas"])
    if not stored["documents"]:
        raise ValueError("No readable PDF text is available to contribute.")

    contribution_hash = hashlib.sha256(
        f"{owner_id}:{upload_fingerprint}".encode("utf-8")
    ).hexdigest()
    source_id = f"user-contribution-{contribution_hash}"
    documents = []
    for text, private_metadata in zip(
        stored["documents"], stored["metadatas"], strict=True
    ):
        metadata = dict(private_metadata or {})
        filename = str(metadata.get("source", "uploaded PDF"))
        page = str(metadata.get("page", "unknown"))
        metadata.update(
            {
                "source_id": source_id,
                "source_type": "user_contribution",
                "source_name": filename,
                "source_url": f"user-upload://{contribution_hash}/{filename}/page/{page}",
                "license": "contributor-attested permission to share",
                "ingested_at": datetime.now(UTC).isoformat(),
            }
        )
        documents.append(Document(page_content=text, metadata=metadata))
    return _upsert_documents(documents)


class KnowledgeRetriever:
    """Retrieve from the shared KB and optionally the current user's PDFs."""

    def __init__(self, uploaded_retriever=None) -> None:
        self.uploaded_retriever = uploaded_retriever

    def invoke(self, query: str) -> list[Document]:
        results = self.invoke_with_scores(query)
        for document, score in results:
            document.metadata["relevance_score"] = round(float(score), 4)
        return [document for document, _score in results]

    def invoke_with_scores(
        self, query: str
    ) -> list[tuple[Document, float]]:
        """Return ranked retrieved chunks with their relevance scores."""
        query = (query or "").strip()
        if not query:
            return []

        query_embedding = get_embeddings().embed_query(query)
        ranked: list[tuple[Document, float]] = []
        shared_store = get_shared_vectorstore()
        if shared_store._collection.count():
            ranked.extend(
                shared_store.similarity_search_by_vector_with_relevance_scores(
                    query_embedding, k=TOP_K_PER_COLLECTION
                )
            )

        private_store = getattr(
            self.uploaded_retriever, "_uploaded_vectorstore", None
        )
        if private_store is not None:
            ranked.extend(
                private_store.similarity_search_by_vector_with_relevance_scores(
                    query_embedding, k=TOP_K_PER_COLLECTION
                )
            )
        elif self.uploaded_retriever is not None:
            ranked.extend(
                (document, 0.0)
                for document in self.uploaded_retriever.invoke(query)
            )

        results: list[tuple[Document, float]] = []
        seen: set[str] = set()
        for document, score in sorted(ranked, key=lambda item: item[1], reverse=True):
            fingerprint = hashlib.sha256(
                document.page_content.encode("utf-8")
            ).hexdigest()
            if fingerprint not in seen:
                seen.add(fingerprint)
                results.append((document, score))
        return results[: TOP_K_PER_COLLECTION * 2]


def get_retriever(uploaded_retriever=None) -> KnowledgeRetriever:
    return KnowledgeRetriever(uploaded_retriever)
