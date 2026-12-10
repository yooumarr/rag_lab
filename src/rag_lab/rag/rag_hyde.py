import importlib
import os
import sqlite3
from functools import lru_cache
from pathlib import Path
from typing import Any
from uuid import uuid4

import mlflow
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from mlflow.entities import SpanType

load_dotenv()

# Configure MLflow only when a tracking server is configured.
tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
if tracking_uri:
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("hyde-rag-pipeline")
    mlflow.langchain.autolog()

DATABASE_PATH = Path(__file__).resolve().parents[3] / "rag_usage.db"


def _positive_env_int(name: str, default: int) -> int:
    try:
        return max(1, int(os.getenv(name, str(default))))
    except ValueError:
        return default


GUEST_SESSION_TTL_MINUTES = _positive_env_int("GUEST_SESSION_TTL_MINUTES", 30)
USER_REQUESTS_PER_HOUR = _positive_env_int("USER_REQUESTS_PER_HOUR", 10)
USER_REQUESTS_PER_DAY = _positive_env_int("USER_REQUESTS_PER_DAY", 30)
GLOBAL_REQUESTS_PER_DAY = _positive_env_int("GLOBAL_REQUESTS_PER_DAY", 100)

question = (
    "What is a support vector machine and what is the main process that"
    " actually makes it work?"
)

hyde_template = """Please write a scientific paper passage to answer the question
Question: {question}
Passage:
"""
prompt_hyde = ChatPromptTemplate.from_template(hyde_template)
output_parser = StrOutputParser()

answer_template = """Answer the following question based on this context and conversation history.
Use the history only to resolve references and understand follow-ups. If history and retrieved context conflict, prioritize retrieved context.

Conversation history:
{history}

Retrieved context:
{context}

Question: {question}
"""
prompt = ChatPromptTemplate.from_template(answer_template)


@lru_cache(maxsize=1)
def get_chat_model() -> Any:
    """Load the shared chat model without loading a vector index."""
    module_name = f"{__package__}.common" if __package__ else "common"
    common = importlib.import_module(module_name)
    return common.get_llm()


def get_rag_components(retriever: Any | None = None) -> tuple[Any, Any]:
    """Return the chat model and a retriever over shared and uploaded documents."""
    module_name = f"{__package__}.common" if __package__ else "common"
    common = importlib.import_module(module_name)
    return get_chat_model(), common.get_retriever(retriever)


def initialize_usage_database() -> None:
    with sqlite3.connect(DATABASE_PATH) as connection:
        connection.execute(
            """CREATE TABLE IF NOT EXISTS hyde_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                query TEXT NOT NULL,
                hypothetical_document TEXT NOT NULL,
                response TEXT NOT NULL,
                input_tokens INTEGER NOT NULL,
                output_tokens INTEGER NOT NULL,
                total_tokens INTEGER NOT NULL,
                cost_usd REAL,
                model TEXT NOT NULL,
                conversation_id TEXT,
                strategy TEXT NOT NULL DEFAULT 'HyDE',
                strategy_details TEXT NOT NULL DEFAULT '{}'
            )"""
        )
        run_columns = {
            row[1] for row in connection.execute("PRAGMA table_info(hyde_runs)")
        }
        if "conversation_id" not in run_columns:
            connection.execute("ALTER TABLE hyde_runs ADD COLUMN conversation_id TEXT")
        if "strategy" not in run_columns:
            connection.execute(
                "ALTER TABLE hyde_runs ADD COLUMN strategy TEXT NOT NULL DEFAULT 'HyDE'"
            )
        if "strategy_details" not in run_columns:
            connection.execute(
                "ALTER TABLE hyde_runs ADD COLUMN strategy_details TEXT NOT NULL DEFAULT '{}'"
            )
        connection.execute(
            """CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                summary TEXT NOT NULL DEFAULT '',
                summarized_through_id INTEGER NOT NULL DEFAULT 0,
                owner_id TEXT
            )"""
        )
        conversation_columns = {
            row[1] for row in connection.execute("PRAGMA table_info(conversations)")
        }
        if "owner_id" not in conversation_columns:
            connection.execute("ALTER TABLE conversations ADD COLUMN owner_id TEXT")
        if "summarized_through_id" not in conversation_columns:
            connection.execute(
                "ALTER TABLE conversations ADD COLUMN summarized_through_id INTEGER NOT NULL DEFAULT 0"
            )
        connection.execute(
            """CREATE TABLE IF NOT EXISTS conversation_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT NOT NULL REFERENCES conversations(id),
                role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                content TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )"""
        )
        connection.execute(
            """CREATE TABLE IF NOT EXISTS guest_sessions (
                id TEXT PRIMARY KEY,
                last_seen_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )"""
        )
        connection.execute(
            """CREATE TABLE IF NOT EXISTS request_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                principal_id TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )"""
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_request_events_principal_created "
            "ON request_events (principal_id, created_at)"
        )


def create_guest_session() -> str:
    initialize_usage_database()
    session_id = str(uuid4())
    with sqlite3.connect(DATABASE_PATH) as connection:
        connection.execute("INSERT INTO guest_sessions (id) VALUES (?)", (session_id,))
    return session_id


def touch_guest_session(session_id: str) -> bool:
    initialize_usage_database()
    with sqlite3.connect(DATABASE_PATH) as connection:
        cursor = connection.execute(
            "UPDATE guest_sessions SET last_seen_at = CURRENT_TIMESTAMP WHERE id = ?",
            (session_id,),
        )
    return cursor.rowcount == 1


def _delete_guest_session_records(connection: sqlite3.Connection, session_id: str) -> None:
    principal_id = f"guest:{session_id}"
    connection.execute(
        "DELETE FROM hyde_runs WHERE conversation_id IN "
        "(SELECT id FROM conversations WHERE owner_id = ?)",
        (principal_id,),
    )
    connection.execute(
        "DELETE FROM conversation_messages WHERE conversation_id IN "
        "(SELECT id FROM conversations WHERE owner_id = ?)",
        (principal_id,),
    )
    connection.execute("DELETE FROM conversations WHERE owner_id = ?", (principal_id,))
    connection.execute("DELETE FROM guest_sessions WHERE id = ?", (session_id,))


def delete_guest_session(session_id: str) -> None:
    initialize_usage_database()
    with sqlite3.connect(DATABASE_PATH) as connection:
        _delete_guest_session_records(connection, session_id)


def delete_expired_guest_sessions(ttl_minutes: int = GUEST_SESSION_TTL_MINUTES) -> int:
    initialize_usage_database()
    with sqlite3.connect(DATABASE_PATH) as connection:
        expired = connection.execute(
            "SELECT id FROM guest_sessions WHERE last_seen_at <= datetime('now', ?)",
            (f"-{max(1, ttl_minutes)} minutes",),
        ).fetchall()
        for (session_id,) in expired:
            _delete_guest_session_records(connection, session_id)
        connection.execute(
            "DELETE FROM request_events WHERE created_at < datetime('now', '-2 days')"
        )
    return len(expired)


def create_conversation(owner_id: str | None = None) -> str:
    initialize_usage_database()
    conversation_id = str(uuid4())
    with sqlite3.connect(DATABASE_PATH) as connection:
        connection.execute(
            "INSERT INTO conversations (id, owner_id) VALUES (?, ?)",
            (conversation_id, owner_id),
        )
    return conversation_id


def get_conversation(
    conversation_id: str, owner_id: str | None = None
) -> dict[str, Any] | None:
    initialize_usage_database()
    with sqlite3.connect(DATABASE_PATH) as connection:
        connection.row_factory = sqlite3.Row
        if owner_id is None:
            conversation = connection.execute(
                """SELECT id, summary, summarized_through_id FROM conversations
                   WHERE id = ?""",
                (conversation_id,),
            ).fetchone()
        else:
            conversation = connection.execute(
                """SELECT id, summary, summarized_through_id FROM conversations
                   WHERE id = ? AND owner_id = ?""",
                (conversation_id, owner_id),
            ).fetchone()
        if conversation is None:
            return None
        messages = connection.execute(
            """SELECT id, role, content, created_at FROM conversation_messages
               WHERE conversation_id = ? AND id > ? ORDER BY id""",
            (conversation_id, conversation["summarized_through_id"]),
        ).fetchall()
        connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    return {
        "id": conversation["id"],
        "summary": conversation["summary"],
        "summarized_through_id": conversation["summarized_through_id"],
        "messages": [dict(message) for message in messages],
    }


def get_recent_conversations(
    limit: int = 20, owner_id: str | None = None
) -> list[dict[str, Any]]:
    initialize_usage_database()
    with sqlite3.connect(DATABASE_PATH) as connection:
        connection.row_factory = sqlite3.Row
        if owner_id is None:
            conversations = connection.execute(
                """SELECT c.id, c.created_at, c.updated_at, c.summary,
                          COUNT(DISTINCT r.id) AS message_count
                   FROM conversations c LEFT JOIN hyde_runs r
                     ON r.conversation_id = c.id
                   GROUP BY c.id ORDER BY c.updated_at DESC LIMIT ?""",
                (limit,),
            ).fetchall()
        else:
            conversations = connection.execute(
                """SELECT c.id, c.created_at, c.updated_at, c.summary,
                          COUNT(DISTINCT r.id) AS message_count
                   FROM conversations c LEFT JOIN hyde_runs r
                     ON r.conversation_id = c.id
                   WHERE c.owner_id = ?
                   GROUP BY c.id ORDER BY c.updated_at DESC LIMIT ?""",
                (owner_id, limit),
            ).fetchall()
    return [dict(row) for row in conversations]


def reserve_request(principal_id: str) -> tuple[bool, int, str | None]:
    """Atomically enforce per-principal and app-wide request quotas."""
    initialize_usage_database()
    with sqlite3.connect(DATABASE_PATH, timeout=10) as connection:
        connection.execute("BEGIN IMMEDIATE")
        connection.execute(
            "DELETE FROM request_events WHERE created_at < datetime('now', '-2 days')"
        )
        principal_hour = connection.execute(
            """SELECT COUNT(*), MIN(created_at) FROM request_events
               WHERE principal_id = ? AND created_at >= datetime('now', '-1 hour')""",
            (principal_id,),
        ).fetchone()
        principal_day = connection.execute(
            """SELECT COUNT(*), MIN(created_at) FROM request_events
               WHERE principal_id = ? AND created_at >= datetime('now', '-1 day')""",
            (principal_id,),
        ).fetchone()
        global_day = connection.execute(
            """SELECT COUNT(*), MIN(created_at) FROM request_events
               WHERE created_at >= datetime('now', '-1 day')"""
        ).fetchone()

        limits = (
            (principal_hour, USER_REQUESTS_PER_HOUR, 3600, "hourly visitor limit"),
            (principal_day, USER_REQUESTS_PER_DAY, 86400, "daily visitor limit"),
            (global_day, GLOBAL_REQUESTS_PER_DAY, 86400, "daily app limit"),
        )
        for (count, oldest), limit, window_seconds, reason in limits:
            if count >= limit:
                elapsed = connection.execute(
                    "SELECT CAST(strftime('%s', 'now') - strftime('%s', ?) AS INTEGER)",
                    (oldest,),
                ).fetchone()[0]
                return False, max(1, window_seconds - int(elapsed or 0)), reason

        connection.execute(
            "INSERT INTO request_events (principal_id) VALUES (?)", (principal_id,)
        )
    return True, 0, None


def _message_usage(message: Any) -> tuple[int, int]:
    usage = message.usage_metadata or {}
    return int(usage.get("input_tokens", 0)), int(usage.get("output_tokens", 0))


def _message_cost(message: Any) -> float | None:
    cost = message.response_metadata.get("cost")
    return float(cost) if isinstance(cost, (int, float)) else None


def get_recent_hyde_runs(
    limit: int = 20,
    strategy: str | None = None,
    conversation_id: str | None = None,
) -> list[dict[str, Any]]:
    initialize_usage_database()
    with sqlite3.connect(DATABASE_PATH) as connection:
        connection.row_factory = sqlite3.Row
        conditions = []
        parameters: list[Any] = []
        if strategy:
            conditions.append("strategy = ?")
            parameters.append(strategy)
        if conversation_id:
            conditions.append("conversation_id = ?")
            parameters.append(conversation_id)
        where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        parameters.append(limit)
        rows = connection.execute(
            f"""SELECT id, created_at, query, input_tokens, output_tokens,
                       total_tokens, cost_usd, model, conversation_id, strategy,
                       strategy_details
                FROM hyde_runs {where_clause} ORDER BY id DESC LIMIT ?""",
            parameters,
        ).fetchall()
    return [dict(row) for row in rows]


def get_run_by_id(run_id: int) -> dict[str, Any] | None:
    """Return one recorded run (including its query and response) by id."""
    initialize_usage_database()
    with sqlite3.connect(DATABASE_PATH) as connection:
        connection.row_factory = sqlite3.Row
        row = connection.execute(
            """SELECT id, created_at, query, response, input_tokens,
                      output_tokens, total_tokens, cost_usd, model,
                      conversation_id, strategy
               FROM hyde_runs WHERE id = ?""",
            (run_id,),
        ).fetchone()
    return None if row is None else dict(row)


def _history_as_text(messages: list[dict[str, Any]], summary: str) -> str:
    parts = [f"Conversation summary:\n{summary}"] if summary else []
    if messages:
        parts.append(
            "Recent conversation:\n"
            + "\n".join(
                f"{message['role'].capitalize()}: {message['content']}"
                for message in messages
            )
        )
    return "\n\n".join(parts) or "No previous messages."


def _summarize_history(
    llm: Any, summary: str, messages: list[dict[str, Any]]
) -> tuple[str, Any]:
    summary_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Summarize the conversation history for future follow-up questions. "
                "Preserve the user's goals, important facts, decisions, and unresolved "
                "questions. Be concise and do not invent details.",
            ),
            ("human", "Existing summary:\n{summary}\n\nNew exchanges:\n{history}"),
        ]
    )
    message = llm.invoke(
        summary_prompt.invoke(
            {
                "summary": summary or "None yet.",
                "history": "\n".join(
                    f"{item['role'].capitalize()}: {item['content']}"
                    for item in messages
                ),
            }
        )
    )
    return output_parser.parse(message.content), message


@mlflow.trace(span_type=SpanType.CHAIN)
def run_hyde_rag_with_metrics(
    query: str,
    conversation_id: str | None = None,
    exchange_limit: int = 5,
    retriever: Any | None = None,
    owner_id: str | None = None,
) -> dict[str, Any]:
    mlflow.update_current_trace(
        tags={"pipeline": "rag", "retrieval_method": "hyde"},
        metadata={"technique": "hypothetical_document_embeddings"},
    )

    if exchange_limit < 1:
        raise ValueError("exchange_limit must be at least 1")
    conversation_id = conversation_id or create_conversation(owner_id)
    conversation = get_conversation(conversation_id, owner_id)
    if conversation is None:
        raise ValueError(f"Unknown conversation ID: {conversation_id}")

    llm, retriever = get_rag_components(retriever)
    history = conversation["messages"]
    history_context = _history_as_text(history, conversation["summary"])
    hypothetical_message = llm.invoke(prompt_hyde.invoke({"question": query}))
    hypothetical_doc = output_parser.parse(hypothetical_message.content or "")
    if not hypothetical_doc.strip():
        # A capped or refused generation can return empty content; fall back
        # to retrieving with the original question instead of an empty query.
        hypothetical_doc = ""
        retrieved_docs = retriever.invoke(query)
    else:
        retrieved_docs = retriever.invoke(hypothetical_doc)
    retrieved_documents = list(retrieved_docs)
    answer_message = llm.invoke(
        prompt.invoke(
            {
                "context": retrieved_docs,
                "question": query,
                "history": history_context,
            }
        )
    )
    response = output_parser.parse(answer_message.content or "")
    if not response.strip():
        raise ValueError(
            "The model returned an empty response; it may have hit the output "
            "token limit. Try again or raise RAG_LAB_MAX_OUTPUT_TOKENS."
        )

    messages = [hypothetical_message, answer_message]
    input_tokens = sum(_message_usage(message)[0] for message in messages)
    output_tokens = sum(_message_usage(message)[1] for message in messages)
    costs = [_message_cost(message) for message in messages]
    cost_usd = sum(costs) if all(cost is not None for cost in costs) else None
    summarized = False
    updated_summary = conversation["summary"]
    pending_messages = history + [
        {"role": "user", "content": query},
        {"role": "assistant", "content": response},
    ]
    new_exchanges = len(pending_messages) // 2
    summary_message = None
    if new_exchanges >= exchange_limit:
        exchanges_to_summarize = new_exchanges // exchange_limit * exchange_limit
        messages_to_summarize = pending_messages[: exchanges_to_summarize * 2]
        summarized_message_count = exchanges_to_summarize * 2
        last_summarized_id = (
            history[summarized_message_count - 1]["id"]
            if summarized_message_count <= len(history)
            else None
        )
        updated_summary, summary_message = _summarize_history(
            llm, conversation["summary"], messages_to_summarize
        )
        messages.append(summary_message)
        summary_input_tokens, summary_output_tokens = _message_usage(summary_message)
        input_tokens += summary_input_tokens
        output_tokens += summary_output_tokens
        summary_cost = _message_cost(summary_message)
        if cost_usd is not None and summary_cost is not None:
            cost_usd += summary_cost
        else:
            cost_usd = None
        summarized = True
    model = ", ".join(
        sorted(
            {
                str(message.response_metadata.get("model_name", "unknown"))
                for message in messages
            }
        )
    )

    initialize_usage_database()
    with sqlite3.connect(DATABASE_PATH) as connection:
        connection.execute("PRAGMA foreign_keys = ON")
        cursor = connection.execute(
            """INSERT INTO hyde_runs (
                   query, hypothetical_document, response, input_tokens,
                   output_tokens, total_tokens, cost_usd, model, conversation_id,
                   strategy, strategy_details
               ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                query,
                hypothetical_doc,
                response,
                input_tokens,
                output_tokens,
                input_tokens + output_tokens,
                cost_usd,
                model,
                conversation_id,
                "HyDE",
                "{}",
            ),
        )
        run_id = cursor.lastrowid
        first_new_message_id = connection.execute(
            "SELECT COALESCE(MAX(id), 0) FROM conversation_messages WHERE conversation_id = ?",
            (conversation_id,),
        ).fetchone()[0] + 1
        connection.executemany(
            """INSERT INTO conversation_messages (conversation_id, role, content)
               VALUES (?, ?, ?)""",
            [
                (conversation_id, "user", query),
                (conversation_id, "assistant", response),
            ],
        )
        if summarized:
            if last_summarized_id is None:
                last_summarized_id = (
                    first_new_message_id + summarized_message_count - len(history) - 1
                )
            connection.execute(
                """UPDATE conversations
                   SET summary = ?, summarized_through_id = ?,
                       updated_at = CURRENT_TIMESTAMP
                   WHERE id = ?""",
                (updated_summary, last_summarized_id, conversation_id),
            )
        else:
            connection.execute(
                """UPDATE conversations SET updated_at = CURRENT_TIMESTAMP
                   WHERE id = ?""",
                (conversation_id,),
            )

    updated_conversation = get_conversation(conversation_id, owner_id)
    if updated_conversation is None:
        raise RuntimeError("Conversation ended before the response could be loaded.")

    return {
        "id": run_id,
        "conversation_id": conversation_id,
        "strategy": "HyDE",
        "summary_updated": summarized,
        "query": query,
        "hypothetical_document": hypothetical_doc,
        "details": {},
        "retrieved_documents": retrieved_documents,
        "response": response,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "cost_usd": cost_usd,
        "model": model,
        "conversation_summary": updated_summary,
        "conversation_history": updated_conversation["messages"],
    }


def run_hyde_rag(query: str) -> str:
    """Run HyDE and return only the answer, preserving the original API."""
    return run_hyde_rag_with_metrics(query)["response"]


if __name__ == "__main__":
    answer = run_hyde_rag(question)
    print("Response:\n", answer)
    mlflow.flush_trace_async_logging()