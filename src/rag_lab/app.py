import hashlib
import streamlit as st

from rag_lab.rag.rag_decomposition import run_decomposition_with_metrics
from rag_lab.rag.rag_hyde import (
    get_conversation,
    get_recent_conversations,
    get_recent_hyde_runs,
    run_hyde_rag_with_metrics,
)
from rag_lab.rag.rag_multi_query import run_multi_query_with_metrics
from rag_lab.rag.rag_rag_fusion import run_rag_fusion_with_metrics
from rag_lab.rag.rag_step_back import run_step_back_with_metrics
from rag_lab.rag.uploaded_documents import build_uploaded_pdf_retriever


st.set_page_config(page_title="RAG Lab", page_icon="🔎", layout="wide")
st.title("RAG Lab")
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
    help="Uploaded PDFs replace the built-in document for this session.",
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

conversations = get_recent_conversations()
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

conversation = (
    get_conversation(st.session_state.conversation_id)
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

if query := st.chat_input("Ask a question about the indexed content..."):
    with st.chat_message("user"):
        st.write(query)
    with st.chat_message("assistant"):
        with st.spinner(f"Running {selected_strategy} and searching the knowledge base..."):
            try:
                result = strategy_runners[selected_strategy](
                    query.strip(),
                    conversation_id=st.session_state.conversation_id,
                    retriever=st.session_state.uploaded_retriever,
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
if (
    result
    and result["conversation_id"] == st.session_state.conversation_id
    and st.session_state.get("last_result_strategy") == selected_strategy
):
    st.subheader("Latest run usage")
    cols = st.columns(4)
    cols[0].metric("Input tokens", f"{result['input_tokens']:,}")
    cols[1].metric("Output tokens", f"{result['output_tokens']:,}")
    cols[2].metric("Total tokens", f"{result['total_tokens']:,}")
    cost = result["cost_usd"]
    cols[3].metric("Cost (USD)", f"${cost:.8f}" if cost is not None else "Unavailable")
    st.caption(f"Model: {result['model']} · Saved run #{result['id']}")
    details = result.get("details", {})
    if result.get("hypothetical_document") or details:
        with st.expander("Strategy details"):
            if result.get("hypothetical_document"):
                st.markdown("**Hypothetical document**")
                st.write(result["hypothetical_document"])
            for label, value in details.items():
                st.markdown(f"**{label.replace('_', ' ').title()}**")
                st.write(value)

st.divider()
st.subheader("Recent usage history")
runs = get_recent_hyde_runs(
    strategy=selected_strategy,
    conversation_id=st.session_state.conversation_id,
)
if runs:
    st.dataframe(runs, width="stretch", hide_index=True)
else:
    st.caption(f"No {selected_strategy} runs recorded yet.")
