"""Django views for RAG Lab: a thin UI over the rag_lab services."""

from __future__ import annotations

import json
from typing import Any

import mistune
from urllib.parse import quote

from django.http import HttpRequest, HttpResponse
from django.shortcuts import redirect, render
from django.views.decorators.http import require_POST

from rag_lab import knowledge_base, note_store
from rag_lab.rag import rag_hyde
from rag_lab.rag.common import get_llm
from rag_lab.rag.rag_decomposition import run_decomposition_with_metrics
from rag_lab.rag.rag_hyde import (
    GLOBAL_REQUESTS_PER_DAY,
    USER_REQUESTS_PER_DAY,
    USER_REQUESTS_PER_HOUR,
    create_guest_session,
    delete_guest_session,
    get_conversation,
    get_recent_conversations,
    get_recent_hyde_runs,
    touch_guest_session,
)
from rag_lab.rag.rag_multi_query import run_multi_query_with_metrics
from rag_lab.rag.rag_rag_fusion import run_rag_fusion_with_metrics
from rag_lab.rag.rag_step_back import run_step_back_with_metrics
from rag_lab.strategies import STRATEGIES
from rag_lab.rag.uploaded_documents import build_uploaded_pdf_retriever

MAX_UPLOAD_BYTES = 50 * 1024 * 1024
MAX_CHECK_CONTEXT_CHARS = 1200

# escape=True keeps model output XSS-safe: raw HTML is escaped while
# markdown (bold, lists, code, tables) is rendered properly.
_MARKDOWN = mistune.create_markdown(
    escape=True, plugins=["strikethrough", "table"]
)


def _markdown_html(text: str) -> str:
    return _MARKDOWN(str(text or ""))

# Uploaded-document retrievers are kept in process, keyed by owner. The app is
# deployed as a single worker, so this is reliable for the demo scale.
UPLOAD_CACHE: dict[str, dict[str, Any]] = {}

_RUNNERS = {
    "HyDE": rag_hyde.run_hyde_rag_with_metrics,
    "Step back": run_step_back_with_metrics,
    "Multi query": run_multi_query_with_metrics,
    "RAG fusion": run_rag_fusion_with_metrics,
    "Decomposition": run_decomposition_with_metrics,
}


# ---------------------------------------------------------------- session ---


def _principal(request: HttpRequest) -> tuple[dict | None, str | None]:
    """Resolve the logged-in account or guest principal for this session."""
    user_id = request.session.get("user_id")
    if user_id is not None:
        user = note_store.get_user(user_id)
        if user is not None:
            return user, f"user:{user['id']}"
        request.session.pop("user_id", None)
    guest_id = request.session.get("guest_id")
    if guest_id:
        return None, f"guest:{guest_id}"
    return None, None


def _flash(request: HttpRequest, message: str) -> None:
    request.session["flash"] = message


def _pop_flash(request: HttpRequest) -> str | None:
    return request.session.pop("flash", None)


# ------------------------------------------------------------ chat helpers ---


def _proof(result: dict[str, Any]) -> list[dict[str, Any]]:
    proof = []
    for document in result.get("retrieved_documents", []):
        metadata = document.metadata or {}
        proof.append(
            {
                "name": metadata.get("source_name")
                or metadata.get("source")
                or "Unknown source",
                "type": metadata.get("source_type", "unknown"),
                "page": metadata.get("page"),
                "url": metadata.get("source_url"),
                "score": metadata.get("relevance_score"),
                "excerpt": document.page_content.strip()[:700],
            }
        )
    return proof


def _panel_run(
    result: dict[str, Any] | None, conversation_id: str | None
) -> dict[str, Any] | None:
    if result is not None:
        return {
            "input_tokens": result["input_tokens"],
            "output_tokens": result["output_tokens"],
            "total_tokens": result["total_tokens"],
            "cost_usd": result["cost_usd"],
            "model": result["model"],
            "id": result["id"],
            "strategy": result["strategy"],
        }
    if conversation_id:
        rows = get_recent_hyde_runs(conversation_id=conversation_id, limit=1)
        if rows:
            return rows[0]
    return None


def _render_chat(
    request: HttpRequest,
    *,
    result: dict[str, Any] | None = None,
    verdict: dict[str, Any] | None = None,
    error: str | None = None,
    strategy: str | None = None,
    conversation_id: str | None = None,
) -> HttpResponse:
    user, owner_id = _principal(request)
    if owner_id is None:
        return redirect("access")
    if user is None:
        touch_guest_session(request.session["guest_id"])

    if strategy is None:
        strategy = request.POST.get("strategy") or request.GET.get("strategy") or "HyDE"
    if strategy not in STRATEGIES:
        strategy = "HyDE"
    if conversation_id is None:
        conversation_id = (
            request.POST.get("conversation_id") or request.GET.get("c") or None
        )

    try:
        kb_chunks = knowledge_base.shared_document_count()
    except Exception:
        kb_chunks = 0

    conversation = (
        get_conversation(conversation_id, owner_id=owner_id)
        if conversation_id
        else None
    )
    if conversation:
        for message in conversation["messages"]:
            if message["role"] == "assistant":
                message["html"] = _markdown_html(message["content"])

    hypothetical_html = None
    details_html: list[tuple[str, str]] = []
    if result:
        if result.get("hypothetical_document"):
            hypothetical_html = _markdown_html(result["hypothetical_document"])
        for key, value in (result.get("details") or {}).items():
            details_html.append((key, _markdown_html(str(value))))

    context = {
        "user": user,
        "guest": user is None,
        "flash": _pop_flash(request),
        "error": error,
        "strategies": STRATEGIES,
        "strategy": strategy,
        "strategy_description": STRATEGIES[strategy],
        "conversation_id": conversation_id,
        "conversation": conversation,
        "conversations": get_recent_conversations(owner_id=owner_id),
        "kb_chunks": kb_chunks,
        "upload_active": owner_id in UPLOAD_CACHE,
        "limits": {
            "hour": USER_REQUESTS_PER_HOUR,
            "day": USER_REQUESTS_PER_DAY,
            "global": GLOBAL_REQUESTS_PER_DAY,
        },
        "result": result,
        "proof": _proof(result) if result else [],
        "hypothetical_html": hypothetical_html,
        "details_html": details_html,
        "panel_run": _panel_run(result, conversation_id),
        "runs": get_recent_hyde_runs(strategy=strategy, limit=20),
        "verdict": verdict,
    }
    return render(request, "web/chat.html", context)


# ------------------------------------------------------------------- chat ---


def chat(request: HttpRequest) -> HttpResponse:
    user, owner_id = _principal(request)
    if owner_id is None:
        return redirect("access")

    error = None
    result = None
    strategy = request.POST.get("strategy") or request.GET.get("strategy") or "HyDE"
    if strategy not in STRATEGIES:
        strategy = "HyDE"
    conversation_id = (
        request.POST.get("conversation_id") or request.GET.get("c") or None
    )

    if request.method == "POST":
        query = (request.POST.get("query") or "").strip()
        allowed, retry_after, limit_reason = rag_hyde.reserve_request(owner_id)
        if not query:
            error = "Ask a question first."
        elif not allowed:
            minutes = max(1, (retry_after + 59) // 60)
            error = (
                f"You've reached the {limit_reason}. Please try again in "
                f"about {minutes} minute(s)."
            )
        else:
            uploaded = UPLOAD_CACHE.get(owner_id)
            uploaded_retriever = uploaded["retriever"] if uploaded else None
            try:
                result = _RUNNERS[strategy](
                    query,
                    conversation_id=conversation_id,
                    retriever=uploaded_retriever,
                    owner_id=owner_id,
                )
                conversation_id = result["conversation_id"]
            except Exception as exc:
                error = f"{strategy} failed: {exc}"

    return _render_chat(
        request,
        result=result,
        error=error,
        strategy=strategy,
        conversation_id=conversation_id,
    )


# ------------------------------------------------------------ documents -----


@require_POST
def upload(request: HttpRequest) -> HttpResponse:
    user, owner_id = _principal(request)
    if owner_id is None:
        return redirect("access")

    files = list(request.FILES.getlist("pdfs"))
    if not files:
        _flash(request, "Choose at least one PDF to upload.")
        return redirect("chat")

    payload: list[tuple[str, bytes]] = []
    for uploaded_file in files:
        if uploaded_file.size > MAX_UPLOAD_BYTES:
            _flash(request, f"{uploaded_file.name} exceeds the 50 MB limit.")
            return redirect("chat")
        if not uploaded_file.name.lower().endswith(".pdf"):
            _flash(request, f"{uploaded_file.name} is not a PDF.")
            return redirect("chat")
        payload.append((uploaded_file.name, uploaded_file.read()))

    try:
        retriever, fingerprint = build_uploaded_pdf_retriever(payload)
    except Exception as exc:
        _flash(request, f"Could not index uploaded documents: {exc}")
        return redirect("chat")

    UPLOAD_CACHE[owner_id] = {
        "retriever": retriever,
        "fingerprint": fingerprint,
    }
    _flash(request, "Uploaded documents are indexed for this session.")
    return redirect("chat")


@require_POST
def contribute(request: HttpRequest) -> HttpResponse:
    user, owner_id = _principal(request)
    if user is None:
        _flash(request, "Sign in to contribute documents to the shared knowledge base.")
        return redirect("chat")

    cached = UPLOAD_CACHE.get(owner_id)
    if not cached:
        _flash(request, "Upload a PDF first, then contribute it to the knowledge base.")
        return redirect("chat")

    try:
        chunk_count = knowledge_base.add_user_upload_to_shared(
            cached["retriever"], owner_id, cached["fingerprint"]
        )
        _flash(request, f"Shared {chunk_count} chunks with the knowledge base.")
    except Exception as exc:
        _flash(request, f"Could not contribute the uploaded PDFs: {exc}")
    return redirect("chat")


# ----------------------------------------------------------------- notes ----


@require_POST
def save_note(request: HttpRequest) -> HttpResponse:
    user, owner_id = _principal(request)
    if user is None:
        return redirect("access")

    run_id = request.POST.get("run_id")
    run = rag_hyde.get_run_by_id(int(run_id)) if run_id else None
    if run is None:
        _flash(request, "That run could not be found.")
        return redirect("chat")

    saved = note_store.save_note(user["id"], run["query"], run["response"])
    try:
        from rag_lab import note_search

        note_search.index_note(user["id"], saved["id"])
        _flash(request, "Saved and indexed in My Notes.")
    except Exception as exc:
        _flash(request, f"Saved, but semantic indexing failed: {exc}")
    return redirect(
        f"/?c={run['conversation_id']}"
        f"&strategy={quote(request.POST.get('strategy') or 'HyDE')}"
    )


# --------------------------------------------------------- faithfulness -----


def _parse_judge_json(text: str) -> dict[str, Any] | None:
    cleaned = str(text).strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`").strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end == -1:
        return None
    try:
        return json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError:
        return None


def _format_context_for_check(documents: list[Any]) -> str:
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
        text = document.page_content.strip()[:MAX_CHECK_CONTEXT_CHARS]
        parts.append(f"[{index}] {source_name}{location}\n{text}")
    return "\n\n".join(parts)


@require_POST
def check_faithfulness(request: HttpRequest) -> HttpResponse:
    user, owner_id = _principal(request)
    if owner_id is None:
        return redirect("access")

    verdict = None
    run_id = request.POST.get("run_id")
    run = rag_hyde.get_run_by_id(int(run_id)) if run_id else None
    if run is None:
        verdict = {"error": "That run could not be found."}
    else:
        try:
            uploaded = UPLOAD_CACHE.get(owner_id)
            retriever = knowledge_base.get_retriever(
                uploaded["retriever"] if uploaded else None
            )
            documents = retriever.invoke(run["query"])
            context = _format_context_for_check(documents)
            prompt = (
                "You are a strict evaluator. Check every substantive "
                "factual claim in the ANSWER against the CONTEXT. The "
                "answer is supported only if every substantive claim "
                "appears in or is directly entailed by the CONTEXT.\n\n"
                f"CONTEXT:\n{context}\n\nANSWER:\n{run['response']}\n\n"
                'Return ONLY this JSON: {"supported": true or false, '
                '"unsupported_claims": ["..."], "reason": "one sentence"}'
            )
            judge_message = get_llm().invoke(prompt)
            parsed = _parse_judge_json(str(judge_message.content))
            verdict = parsed or {
                "error": "The judge returned output that could not be parsed."
            }
        except Exception as exc:
            verdict = {"error": f"Faithfulness check failed: {exc}"}

    return _render_chat(
        request,
        verdict={"run_id": run_id, **(verdict or {})},
        strategy=request.POST.get("strategy"),
        conversation_id=request.POST.get("c") or None,
    )


# ------------------------------------------------------------- accounts -----


def access(request: HttpRequest) -> HttpResponse:
    _, owner_id = _principal(request)
    if owner_id is not None:
        return redirect("chat")
    return render(
        request,
        "web/access.html",
        {"user": None, "guest": False, "flash": _pop_flash(request)},
    )


@require_POST
def login_view(request: HttpRequest) -> HttpResponse:
    username = request.POST.get("username") or ""
    password = request.POST.get("password") or ""
    authenticated_user = note_store.authenticate_user(username, password)
    if authenticated_user is None:
        return render(
            request,
            "web/access.html",
            {"user": None, "guest": False, "login_error": "Incorrect username or password."},
            status=401,
        )
    request.session["user_id"] = authenticated_user["id"]
    return redirect("chat")


@require_POST
def register_view(request: HttpRequest) -> HttpResponse:
    username = request.POST.get("username") or ""
    password = request.POST.get("password") or ""
    confirmation = request.POST.get("confirm") or ""
    try:
        if password != confirmation:
            raise ValueError("The passwords do not match.")
        authenticated_user = note_store.register_user(username, password)
    except ValueError as exc:
        return render(
            request,
            "web/access.html",
            {"user": None, "guest": False, "register_error": str(exc)},
            status=400,
        )
    request.session["user_id"] = authenticated_user["id"]
    return redirect("chat")


@require_POST
def guest_view(request: HttpRequest) -> HttpResponse:
    guest_id = create_guest_session()
    request.session["guest_id"] = guest_id
    return redirect("chat")


@require_POST
def logout_view(request: HttpRequest) -> HttpResponse:
    guest_id = request.session.get("guest_id")
    if guest_id:
        delete_guest_session(guest_id)
    request.session.flush()
    return redirect("access")
