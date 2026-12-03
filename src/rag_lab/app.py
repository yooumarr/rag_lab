import hashlib
import logging
import sqlite3
import threading

import streamlit as st

from rag_lab import note_store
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
st.title("RAG Lab")
if message := st.session_state.pop("note_save_message", None):
    st.success(message)
if message := st.session_state.pop("note_save_warning", None):
    st.warning(message)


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
        _, login_col, _ = st.columns([1, 1.5, 1])
        with login_col:
            st.subheader("Log in")
            with st.form("account_login"):
                username_input = st.text_input("Username")
                password_input = st.text_input("Password", type="password")
                login_submitted = st.form_submit_button("Log in", type="primary")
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

            register_col, guest_col = st.columns(2)
            with register_col:
                if st.button("Create account", key="show_register"):
                    st.session_state.access_mode = "register"
                    st.rerun()
            with guest_col:
                if st.button("Guest mode", key="show_guest_info"):
                    st.session_state.access_mode = "guest"
                    st.rerun()

    elif access_mode == "register":
        st.subheader("Create account")
        st.caption("Use at least 10 characters for your password.")
        with st.form("account_register"):
            username_input = st.text_input("Username")
            password_input = st.text_input("Password", type="password")
            password_confirmation = st.text_input(
                "Confirm password", type="password"
            )
            register_submitted = st.form_submit_button(
                "Create account", type="primary"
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
        if st.button("Continue as guest", type="primary"):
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
    with st.sidebar.expander("My private notes"):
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
    with st.sidebar.expander("MCP access"):
        st.caption("Create a token for a local MCP client. Treat it like a password.")
        if st.button("Create MCP token", key="create_mcp_token"):
            st.session_state.new_mcp_token = note_store.create_mcp_token(
                current_user["id"]
            )
        if st.session_state.get("new_mcp_token"):
            st.code(st.session_state.new_mcp_token)
            st.warning("Copy this token now; it is only shown in this session.")
        active_tokens = note_store.list_mcp_tokens(current_user["id"])
        if active_tokens:
            st.caption(f"{len(active_tokens)} active token(s)")
            if st.button("Revoke all MCP tokens", key="revoke_mcp_tokens"):
                note_store.revoke_mcp_tokens(current_user["id"])
                st.session_state.pop("new_mcp_token", None)
                st.rerun()
else:
    st.sidebar.button(
        "End guest session and delete chats",
        on_click=_clear_guest_state,
        type="secondary",
    )
st.sidebar.header("Query configuration")

strategies = {
    "HyDE": "Hypothetical Document Embeddings: generate a hypothetical answer passage, retrieve relevant documents, then answer using those documents.",
    "Step back": "Generate a broader question to retrieve background context before answering.",
    "Multi query": "Generate alternate query phrasings and retrieve documents for each.",
    "RAG fusion": "Generate multiple queries and combine ranked retrieval results.",
    "Decomposition": "Split a complex query into smaller questions and answer them together.",
}
selected_strategy = st.sidebar.selectbox("Query strategy", list(strategies))
st.sidebar.info(strategies[selected_strategy])

uploaded_files = st.sidebar.file_uploader(
    "Upload PDF documents",
    type=["pdf"],
    accept_multiple_files=True,
    help="Upload PDFs to create the knowledge base for this session.",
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
        st.stop()
elif uploaded_files and st.session_state.uploaded_retriever:
    st.sidebar.success("Uploaded documents are indexed for this session.")
elif not uploaded_files:
    if st.session_state.uploaded_retriever is not None:
        st.session_state.pop("last_strategy_result", None)
    st.session_state.uploaded_retriever = None
    st.session_state.upload_fingerprint = None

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

chat_col, details_col = st.columns([3, 1], gap="large")

with chat_col:
    if st.session_state.uploaded_retriever is None:
        st.info("Upload one or more PDFs in the sidebar before starting a chat.")

    conversation = (
        get_conversation(st.session_state.conversation_id, owner_id=owner_id)
        if st.session_state.conversation_id
        else None
    )
    if conversation:
        if conversation["summary"]:
            with st.expander("Conversation summary"):
                st.write(conversation["summary"])
        for message in conversation["messages"]:
            with st.chat_message(message["role"]):
                st.write(message["content"])

    strategy_runners = {
        "HyDE": run_hyde_rag_with_metrics,
        "Step back": run_step_back_with_metrics,
        "Multi query": run_multi_query_with_metrics,
        "RAG fusion": run_rag_fusion_with_metrics,
        "Decomposition": run_decomposition_with_metrics,
    }

    if query := st.chat_input(
        "Ask a question about the indexed content...",
        disabled=st.session_state.uploaded_retriever is None,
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
                        if result["summary_updated"]:
                            st.info("Conversation history summarized after five exchanges.")
                    except Exception as exc:
                        st.error(f"{selected_strategy} failed: {exc}")

result = st.session_state.get("last_strategy_result")
with details_col:
    st.subheader("Run details")
    if (
        result
        and result["conversation_id"] == st.session_state.conversation_id
        and st.session_state.get("last_result_strategy") == selected_strategy
    ):
        st.metric("Input tokens", f"{result['input_tokens']:,}")
        st.metric("Output tokens", f"{result['output_tokens']:,}")
        st.metric("Total tokens", f"{result['total_tokens']:,}")
        cost = result["cost_usd"]
        st.metric(
            "Cost (USD)",
            f"${cost:.8f}" if cost is not None else "Unavailable",
        )
        st.caption(f"Model: {result['model']} · Run #{result['id']}")
        details = result.get("details", {})
        if result.get("hypothetical_document") or details:
            with st.expander("Strategy details"):
                if result.get("hypothetical_document"):
                    st.markdown("**Hypothetical document**")
                    st.write(result["hypothetical_document"])
                for label, value in details.items():
                    st.markdown(f"**{label.replace('_', ' ').title()}**")
                    st.write(value)

        if current_user:
            if st.button(
                "Save this response to My Notes", key=f"save_answer_{result['id']}"
            ):
                try:
                    saved_note = note_store.save_note(
                        current_user["id"],
                        result["query"],
                        result["response"],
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
                "Sign in to save this response",
                disabled=True,
                key=f"save_answer_guest_{result['id']}",
            )
    else:
        st.caption("Token usage and response details will appear after a RAG run.")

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
