import hashlib
import json
import logging
import sqlite3
import threading

import streamlit as st

from rag_lab import knowledge_base, note_store
from rag_lab.rag.rag_decomposition import run_decomposition_with_metrics
from rag_lab.rag.rag_hyde import (
    GLOBAL_REQUESTS_PER_DAY,
    GUEST_SESSION_TTL_MINUTES,
    USER_REQUESTS_PER_DAY,
    USER_REQUESTS_PER_HOUR,
    create_guest_session,
    delete_expired_guest_sessions,
    delete_guest_session,
    get_conversation,
    get_recent_conversations,
    get_recent_hyde_runs,
    reserve_request,
    run_hyde_rag_with_metrics,
    touch_guest_session,
)
from rag_lab.rag.rag_multi_query import run_multi_query_with_metrics
from rag_lab.rag.rag_rag_fusion import run_rag_fusion_with_metrics
from rag_lab.rag.rag_step_back import run_step_back_with_metrics
from rag_lab.rag.uploaded_documents import build_uploaded_pdf_retriever


logger = logging.getLogger(__name__)

st.set_page_config(page_title="RAG Lab", page_icon="🔎", layout="wide")

STRATEGIES = {
    "HyDE": "Hypothetical Document Embeddings: generate a hypothetical answer passage, retrieve relevant documents, then answer using those documents.",
    "Step back": "Generate a broader question to retrieve background context before answering.",
    "Multi query": "Generate alternate query phrasings and retrieve documents for each.",
    "RAG fusion": "Generate multiple queries and combine ranked retrieval results.",
    "Decomposition": "Split a complex query into smaller questions and answer them together.",
}


def _inject_styles() -> None:
    """Apply a consistent button color language across the app."""
    st.markdown(
        """<style>
        /* Destructive actions: delete, revoke, end session */
        [class*="st-key-delete_note"] button,
        [class*="st-key-revoke_mcp_tokens"] button,
        .st-key-end_guest_session button {
            background-color: #c62828 !important;
            border-color: #c62828 !important;
            color: #ffffff !important;
        }
        [class*="st-key-delete_note"] button:hover,
        [class*="st-key-revoke_mcp_tokens"] button:hover,
        .st-key-end_guest_session button:hover {
            background-color: #b71c1c !important;
            border-color: #b71c1c !important;
        }
        /* Make the primary save action stand out (enabled only) */
        [class*="st-key-save_answer_"] button:not([disabled]) {
            background-color: #16a34a !important;
            border-color: #16a34a !important;
            color: #ffffff !important;
            font-weight: 600 !important;
        }
        [class*="st-key-save_answer_"] button:not([disabled]):hover {
            background-color: #15803d !important;
            border-color: #15803d !important;
        }
        </style>""",
        unsafe_allow_html=True,
    )


_inject_styles()

if message := st.session_state.pop("note_save_message", None):
    st.success(message)
if message := st.session_state.pop("note_save_warning", None):
    st.warning(message)
if message := st.session_state.pop("shared_contribution_message", None):
    st.success(message)


@st.cache_resource
def _start_guest_cleanup_worker() -> threading.Event:
    stop_event = threading.Event()

    def cleanup_expired_sessions() -> None:
        while not stop_event.wait(60):
            try:
                delete_expired_guest_sessions()
            except sqlite3.Error:
                logger.exception("Guest-session cleanup failed")

    threading.Thread(target=cleanup_expired_sessions, daemon=True).start()
    return stop_event


_start_guest_cleanup_worker()


def _clear_guest_state() -> None:
    guest_session_id = st.session_state.pop("guest_session_id", None)
    if guest_session_id:
        delete_guest_session(guest_session_id)
    for key in (
        "conversation_id",
        "uploaded_retriever",
        "upload_fingerprint",
        "pdf_uploads",
        "last_strategy_result",
        "last_result_strategy",
        "access_mode",
    ):
        st.session_state.pop(key, None)


def _logout() -> None:
    st.session_state.pop("authenticated_user_id", None)
    for key in (
        "conversation_id",
        "uploaded_retriever",
        "upload_fingerprint",
        "pdf_uploads",
        "last_strategy_result",
        "last_result_strategy",
        "new_mcp_token",
        "access_mode",
    ):
        st.session_state.pop(key, None)


def _render_response_actions(result: dict, current_user: dict | None) -> None:
    save_col, proof_col, strategy_col, check_col = st.columns(
        [1.3, 1, 1, 1], gap="small"
    )
    with save_col:
        if current_user:
            if st.button(
                "Save response to My Notes",
                key=f"save_answer_{result['id']}",
                type="primary",
                use_container_width=True,
            ):
                try:
                    saved_note = note_store.save_note(
                        current_user["id"], result["query"], result["response"]
                    )
                    try:
                        from rag_lab import note_search

                        with st.spinner("Indexing your note for MCP semantic search..."):
                            note_search.index_note(
                                current_user["id"], saved_note["id"]
                            )
                        st.session_state.note_save_message = (
                            "Saved and indexed in My Notes."
                        )
                    except Exception as exc:
                        st.session_state.note_save_warning = (
                            f"Saved, but semantic indexing failed: {exc}"
                        )
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))
        else:
            st.button(
                "Sign in to save",
                disabled=True,
                use_container_width=True,
                key=f"save_answer_guest_{result['id']}",
            )

    with proof_col:
        with st.popover(
            "Retrieved context",
            type="primary",
            use_container_width=True,
            key=f"retrieved_context_{result['id']}",
        ):
            retrieved_documents = result.get("retrieved_documents", [])
            if not retrieved_documents:
                st.caption("No context was returned for this response.")
            for index, document in enumerate(retrieved_documents, start=1):
                metadata = document.metadata or {}
                source_name = (
                    metadata.get("source_name")
                    or metadata.get("source")
                    or "Unknown source"
                )
                source_type = metadata.get("source_type", "unknown")
                page = metadata.get("page")
                location = (
                    f" · page {page}"
                    if page not in (None, "unknown")
                    else ""
                )
                st.markdown(
                    f"**{index}. {source_name}** ({source_type}{location})"
                )
                relevance_score = metadata.get("relevance_score")
                if relevance_score is not None:
                    st.caption(f"Relevance score: {relevance_score} (higher ranked first)")
                source_url = metadata.get("source_url")
                if source_url:
                    st.caption(source_url)
                excerpt = document.page_content.strip()
                st.caption(excerpt[:700] + ("…" if len(excerpt) > 700 else ""))

    with strategy_col:
        with st.popover(
            "Strategy details",
            type="primary",
            use_container_width=True,
            key=f"strategy_details_{result['id']}",
        ):
            if result.get("hypothetical_document"):
                st.markdown("**Hypothetical document**")
                st.write(result["hypothetical_document"])
            details = result.get("details", {})
            if details:
                for label, value in details.items():
                    st.markdown(f"**{label.replace('_', ' ').title()}**")
                    st.write(value)
            if not result.get("hypothetical_document") and not details:
                st.caption("No additional strategy details for this run.")

    with check_col:
        retrieved_documents = result.get("retrieved_documents", [])
        verdict_key = f"faithfulness_verdict_{result['id']}"
        if retrieved_documents:
            with st.popover(
                "Check faithfulness",
                type="primary",
                use_container_width=True,
                key=f"faithfulness_check_{result['id']}",
            ):
                st.caption(
                    "Automated self-check of the answer against the retrieved "
                    "context; not a guarantee. Runs one extra LLM call."
                )
                if st.button(
                    "Run check",
                    key=f"faithfulness_run_{result['id']}",
                    type="primary",
                    use_container_width=True,
                ):
                    try:
                        from rag_lab.rag.common import get_llm

                        with st.spinner("Checking faithfulness against retrieved context..."):
                            llm = get_llm()
                            context = _format_context_for_check(retrieved_documents)
                            prompt = (
                                "You are a strict evaluator. Check every substantive "
                                "factual claim in the ANSWER against the CONTEXT. The "
                                "answer is supported only if every substantive claim "
                                "appears in or is directly entailed by the CONTEXT.\n\n"
                                f"CONTEXT:\n{context}\n\nANSWER:\n{result['response']}\n\n"
                                'Return ONLY this JSON: {"supported": true or false, '
                                '"unsupported_claims": ["..."], "reason": "one sentence"}'
                            )
                            judge_message = llm.invoke(prompt)
                            verdict = _parse_judge_json(str(judge_message.content))
                            if verdict is None:
                                st.session_state[verdict_key] = {
                                    "error": "The judge returned output that could not be parsed."
                                }
                            else:
                                st.session_state[verdict_key] = verdict
                    except Exception as exc:
                        st.session_state[verdict_key] = {
                            "error": f"Faithfulness check failed: {exc}"
                        }
                verdict = st.session_state.get(verdict_key)
                if isinstance(verdict, dict) and "error" in verdict:
                    st.error(verdict["error"])
                elif isinstance(verdict, dict):
                    if verdict.get("supported") is True:
                        st.success("Claims appear supported by the retrieved context.")
                    elif verdict.get("supported") is False:
                        st.warning(
                            "Some claims may not be supported by the retrieved context."
                        )
                    else:
                        st.info("The judge result was inconclusive.")
                    for claim in verdict.get("unsupported_claims") or []:
                        st.markdown(f"- {claim}")
                    if verdict.get("reason"):
                        st.caption(verdict["reason"])
                elif verdict is None:
                    st.caption("No check has been run for this response yet.")

    detail_parts = [
        f"{result['input_tokens']:,} in",
        f"{result['output_tokens']:,} out",
        f"{result['total_tokens']:,} total",
    ]
    cost = result["cost_usd"]
    detail_parts.append(f"${cost:.6f}" if cost is not None else "cost unavailable")
    relevance_scores = [
        document.metadata.get("relevance_score")
        for document in result.get("retrieved_documents", [])
        if document.metadata.get("relevance_score") is not None
    ]
    if relevance_scores:
        mean_relevance = sum(relevance_scores) / len(relevance_scores)
        detail_parts.append(f"relevance {mean_relevance:.3f}")
    st.caption(
        " · ".join(detail_parts)
        + f" · Model: {result['model']} · Run #{result['id']}"
    )


MAX_CHECK_CONTEXT_CHARS = 1200


def _parse_judge_json(text: str) -> dict | None:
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


def _format_context_for_check(documents) -> str:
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


delete_expired_guest_sessions()
guest_session_id = st.session_state.get("guest_session_id")
if guest_session_id and not touch_guest_session(guest_session_id):
    _clear_guest_state()
    guest_session_id = None

current_user = None
user_id = st.session_state.get("authenticated_user_id")
if user_id is not None:
    current_user = note_store.get_user(user_id)
    if current_user is None:
        _logout()

if current_user is None and not guest_session_id:
    st.markdown(
        "<h1 style='text-align: center; margin-top: 0; margin-bottom: 0.5rem;'>RAG Lab</h1>",
        unsafe_allow_html=True,
    )
    access_mode = st.session_state.get("access_mode", "login")

    if access_mode == "login":
        st.markdown(
            """<style>
            .st-key-show_register button,
            .st-key-show_guest_info button {
                background-color: #c62828 !important;
                border-color: #c62828 !important;
                color: #ffffff !important;
            }
            .st-key-show_register button:hover,
            .st-key-show_guest_info button:hover {
                background-color: #b71c1c !important;
                border-color: #b71c1c !important;
            }
            </style>""",
            unsafe_allow_html=True,
        )
        _, login_col, _ = st.columns([1.3, 1, 1.3])
        with login_col:
            st.subheader("Log in")
            st.caption(
                "Explore RAG strategies over ML and AI resources or your own PDFs. "
                "Inspect the retrieved context and save useful answers as private notes."
            )
            with st.form("account_login"):
                username_input = st.text_input("Username")
                password_input = st.text_input("Password", type="password")
                left_spacer, submit_col, right_spacer = st.columns([1, 1, 1])
                with submit_col:
                    login_submitted = st.form_submit_button(
                        "Log in", type="primary", use_container_width=True
                    )
            if login_submitted:
                authenticated_user = note_store.authenticate_user(
                    username_input, password_input
                )
                if authenticated_user is None:
                    st.error("Incorrect username or password.")
                else:
                    st.session_state.authenticated_user_id = authenticated_user["id"]
                    st.session_state.pop("access_mode", None)
                    st.rerun()

            register_col, guest_col = st.columns(2, gap="small")
            with register_col:
                if st.button(
                    "Create account",
                    key="show_register",
                    use_container_width=True,
                ):
                    st.session_state.access_mode = "register"
                    st.rerun()
            with guest_col:
                if st.button(
                    "Guest mode",
                    key="show_guest_info",
                    use_container_width=True,
                ):
                    st.session_state.access_mode = "guest"
                    st.rerun()

    elif access_mode == "register":
        _, register_col, _ = st.columns([1.3, 1, 1.3])
        with register_col:
            st.subheader("Create account")
            st.caption("Use at least 10 characters for your password.")
            with st.form("account_register"):
                username_input = st.text_input("Username")
                password_input = st.text_input("Password", type="password")
                password_confirmation = st.text_input(
                    "Confirm password", type="password"
                )
                left_spacer, submit_col, right_spacer = st.columns([1, 1, 1])
                with submit_col:
                    register_submitted = st.form_submit_button(
                        "Create account", type="primary", use_container_width=True
                    )
            if register_submitted:
                try:
                    if password_input != password_confirmation:
                        raise ValueError("The passwords do not match.")
                    authenticated_user = note_store.register_user(
                        username_input, password_input
                    )
                    st.session_state.authenticated_user_id = authenticated_user["id"]
                    st.session_state.pop("access_mode", None)
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))
            if st.button("Back to log in", key="register_back"):
                st.session_state.access_mode = "login"
                st.rerun()

    elif access_mode == "guest":
        _, guest_col, _ = st.columns([1.3, 1, 1.3])
        with guest_col:
            st.subheader("Continue as a guest")
            st.info(
                "Guest mode needs no account. Your conversations and displayed usage "
                f"history are deleted when you end the session or after "
                f"{GUEST_SESSION_TTL_MINUTES} minutes of inactivity. Closing this "
                "page starts the inactivity period."
            )
            st.caption(
                "Anonymous rate-limit counters contain no prompt text and may be "
                "retained for up to 48 hours."
            )
            st.warning(
                "Requests use the project owner's AI API key and are subject to "
                "per-guest and app-wide limits. Do not upload sensitive documents."
            )
            if st.button(
                "Continue as guest", type="primary", use_container_width=True
            ):
                st.session_state.guest_session_id = create_guest_session()
                st.session_state.pop("access_mode", None)
                st.rerun()
            if st.button("Back to log in", key="guest_back"):
                st.session_state.access_mode = "login"
                st.rerun()

    else:
        st.session_state.pop("access_mode", None)
        st.rerun()

    st.stop()

title_col, config_col = st.columns([1, 2], gap="large", vertical_alignment="center")
with title_col:
    st.markdown(
        "<h1 style='text-align: left; margin-top: 0; margin-bottom: 0;'>RAG Lab</h1>",
        unsafe_allow_html=True,
    )
with config_col:
    st.subheader("Query configuration")
    selected_strategy = st.selectbox("Query strategy", list(STRATEGIES))
    st.info(STRATEGIES[selected_strategy])

owner_id = (
    f"user:{current_user['id']}"
    if current_user
    else f"guest:{guest_session_id}"
)
rate_subject = "account" if current_user else "guest"
st.sidebar.header(
    f"Signed in as {current_user['username']}" if current_user else "Guest session"
)
st.sidebar.caption(
    f"Limits: {USER_REQUESTS_PER_HOUR}/hour and {USER_REQUESTS_PER_DAY}/day per "
    f"{rate_subject}; {GLOBAL_REQUESTS_PER_DAY}/day across the app."
)
if current_user:
    st.sidebar.button("Log out", on_click=_logout, type="secondary")
    notes_col, mcp_col = st.sidebar.columns(2, gap="small")
    with notes_col.expander("My notes"):
        saved_notes = note_store.list_notes_for_user(current_user["id"], limit=50)
        if saved_notes:
            note_options = {
                f"{note['title']} · #{note['id']}": note for note in saved_notes
            }
            selected_note_label = st.selectbox(
                "Select a note", list(note_options), key="selected_private_note"
            )
            selected_note = note_options[selected_note_label]
            st.write(selected_note["content"])
            if st.button(
                "Delete note", key=f"delete_note_{selected_note['id']}"
            ):
                note_store.delete_note_for_user(
                    current_user["id"], selected_note["id"]
                )
                st.rerun()
        else:
            st.caption("Saved answers will appear here.")
    with mcp_col.expander("MCP"):
        st.caption("Create a token for a local MCP client. Treat it like a password.")
        if st.button("Create token", key="create_mcp_token", type="primary"):
            st.session_state.new_mcp_token = note_store.create_mcp_token(
                current_user["id"]
            )
        if st.session_state.get("new_mcp_token"):
            st.code(st.session_state.new_mcp_token)
            st.warning("Copy this token now; it is only shown in this session.")
        active_tokens = note_store.list_mcp_tokens(current_user["id"])
        if active_tokens:
            st.caption(f"{len(active_tokens)} active token(s)")
            if st.button("Revoke all", key="revoke_mcp_tokens"):
                note_store.revoke_mcp_tokens(current_user["id"])
                st.session_state.pop("new_mcp_token", None)
                st.rerun()
else:
    st.sidebar.button(
        "End guest session and delete chats",
        key="end_guest_session",
        on_click=_clear_guest_state,
        type="secondary",
    )

uploaded_files = st.sidebar.file_uploader(
    "Upload PDF documents",
    type=["pdf"],
    accept_multiple_files=True,
    help="Optional: add private PDFs to this session. The shared knowledge base is always searched.",
    key="pdf_uploads",
)
upload_fingerprint = hashlib.sha256(
    b"".join(
        file.name.encode("utf-8") + file.getvalue() for file in (uploaded_files or [])
    )
).hexdigest()
if "upload_fingerprint" not in st.session_state:
    st.session_state.upload_fingerprint = None
if "uploaded_retriever" not in st.session_state:
    st.session_state.uploaded_retriever = None
if uploaded_files and upload_fingerprint != st.session_state.upload_fingerprint:
    try:
        st.session_state.uploaded_retriever, st.session_state.upload_fingerprint = (
            build_uploaded_pdf_retriever(
                [(file.name, file.getvalue()) for file in uploaded_files]
            )
        )
        st.sidebar.success("Uploaded documents are indexed for this session.")
    except Exception as exc:
        st.session_state.uploaded_retriever = None
        st.session_state.upload_fingerprint = None
        st.sidebar.error(f"Could not index uploaded documents: {exc}")
elif uploaded_files and st.session_state.uploaded_retriever:
    st.sidebar.success("Uploaded documents are indexed for this session.")
elif not uploaded_files:
    if st.session_state.uploaded_retriever is not None:
        st.session_state.pop("last_strategy_result", None)
    st.session_state.uploaded_retriever = None
    st.session_state.upload_fingerprint = None

try:
    shared_chunk_count = knowledge_base.shared_document_count()
except Exception:
    logger.exception("Shared knowledge base could not be opened")
    shared_chunk_count = 0
    st.sidebar.error("The shared knowledge base is unavailable. Try again later.")

if st.session_state.uploaded_retriever is not None:
    st.sidebar.caption(
        "Private PDFs are searched alongside the shared knowledge base."
    )
    upload_fingerprint = st.session_state.upload_fingerprint
    if st.sidebar.button(
        "Contribute uploaded PDFs to shared KB",
        key="contribute_uploaded_pdfs",
        type="primary",
        help="Only contribute documents you have permission to share.",
    ):
        if current_user is None:
            st.sidebar.info("Sign in to contribute documents to the shared KB.")
        else:
            st.session_state["pending_shared_contribution"] = upload_fingerprint

pending_shared_contribution = st.session_state.get("pending_shared_contribution")
if pending_shared_contribution:
    st.sidebar.warning(
        "This makes the uploaded PDF text retrievable by other users. "
        "Only continue if you have permission to share it."
    )
    confirm_col, cancel_col = st.sidebar.columns(2)
    if confirm_col.button("Share", key="confirm_shared_contribution", type="primary"):
        try:
            chunk_count = knowledge_base.add_user_upload_to_shared(
                st.session_state.uploaded_retriever,
                owner_id,
                pending_shared_contribution,
            )
            st.session_state.pop("pending_shared_contribution", None)
            st.session_state["shared_contribution_message"] = (
                f"Shared {chunk_count} chunks with the knowledge base."
            )
            st.rerun()
        except Exception:
            logger.exception("Contributing an uploaded PDF to the shared KB failed")
            st.sidebar.error("Could not contribute the uploaded PDFs.")
    if cancel_col.button("Cancel", key="cancel_shared_contribution"):
        st.session_state.pop("pending_shared_contribution", None)
        st.rerun()

if "conversation_id" not in st.session_state:
    st.session_state.conversation_id = None

conversations = get_recent_conversations(owner_id=owner_id)
conversation_options = {"New conversation": None}
conversation_options.update(
    {
        f"{item['created_at']} · {item['id'][:8]} · {item['message_count']} messages": item["id"]
        for item in conversations
    }
)
labels = list(conversation_options)
current_label = next(
    (
        label
        for label, conversation_id in conversation_options.items()
        if conversation_id == st.session_state.conversation_id
    ),
    "New conversation",
)
selected_label = st.sidebar.selectbox(
    "Conversation", labels, index=labels.index(current_label)
)
selected_conversation_id = conversation_options[selected_label]
if selected_conversation_id != st.session_state.conversation_id:
    st.session_state.pop("last_strategy_result", None)
if selected_label == "New conversation":
    if st.session_state.conversation_id is not None:
        st.session_state.conversation_id = None
        st.session_state.pop("last_strategy_result", None)
        st.rerun()
elif selected_conversation_id != st.session_state.conversation_id:
    st.session_state.conversation_id = selected_conversation_id
    st.rerun()

with st.container():
    if shared_chunk_count:
        st.caption(
            f"Shared knowledge base ready · {shared_chunk_count} chunks. "
            "PDF uploads are optional and remain private unless you choose to share them."
        )
    else:
        st.info(
            "The shared knowledge base is empty. Ask questions after the administrator "
            "ingests its curated sources, or upload a private PDF."
        )

    result = st.session_state.get("last_strategy_result")
    has_latest_result = (
        result is not None
        and result["conversation_id"] == st.session_state.conversation_id
        and st.session_state.get("last_result_strategy") == selected_strategy
    )
    conversation = (
        get_conversation(st.session_state.conversation_id, owner_id=owner_id)
        if st.session_state.conversation_id
        else None
    )
    if conversation:
        if conversation["summary"]:
            with st.expander("Conversation summary"):
                st.write(conversation["summary"])
        latest_assistant_id = next(
            (
                message["id"]
                for message in reversed(conversation["messages"])
                if message["role"] == "assistant"
            ),
            None,
        )
        for message in conversation["messages"]:
            with st.chat_message(message["role"]):
                st.write(message["content"])
                if (
                    result is not None
                    and has_latest_result
                    and message["role"] == "assistant"
                    and message["id"] == latest_assistant_id
                    and message["content"] == result["response"]
                ):
                    _render_response_actions(result, current_user)

    strategy_runners = {
        "HyDE": run_hyde_rag_with_metrics,
        "Step back": run_step_back_with_metrics,
        "Multi query": run_multi_query_with_metrics,
        "RAG fusion": run_rag_fusion_with_metrics,
        "Decomposition": run_decomposition_with_metrics,
    }

    if query := st.chat_input(
        "Ask a question about the shared knowledge base or your PDFs...",
        disabled=shared_chunk_count == 0
        and st.session_state.uploaded_retriever is None,
    ):
        with st.chat_message("user"):
            st.write(query)
        with st.chat_message("assistant"):
            allowed, retry_after, limit_reason = reserve_request(owner_id)
            if not allowed:
                wait_minutes = max(1, (retry_after + 59) // 60)
                st.warning(
                    f"You've reached the {limit_reason}. Please try again in "
                    f"about {wait_minutes} minute(s)."
                )
            else:
                with st.spinner(
                    f"Running {selected_strategy} and searching the knowledge base..."
                ):
                    try:
                        result = strategy_runners[selected_strategy](
                            query.strip(),
                            conversation_id=st.session_state.conversation_id,
                            retriever=st.session_state.uploaded_retriever,
                            owner_id=owner_id,
                        )
                        st.session_state.conversation_id = result["conversation_id"]
                        st.write(result["response"])
                        st.session_state.last_strategy_result = result
                        st.session_state.last_result_strategy = selected_strategy
                        _render_response_actions(result, current_user)
                        if result["summary_updated"]:
                            st.info("Conversation history summarized after five exchanges.")
                    except Exception as exc:
                        st.error(f"{selected_strategy} failed: {exc}")

st.divider()
st.subheader("Recent usage history")
runs = (
    get_recent_hyde_runs(
        strategy=selected_strategy,
        conversation_id=st.session_state.conversation_id,
    )
    if st.session_state.conversation_id
    else []
)
if runs:
    st.dataframe(runs, width="stretch", hide_index=True)
else:
    st.caption(f"No {selected_strategy} runs recorded yet.")
