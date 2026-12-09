import importlib
import json
import sqlite3
from collections.abc import Callable
from typing import Any

import mlflow
from mlflow.entities import SpanType


class TokenTrackingLLM:
    def __init__(self, model: Any) -> None:
        self.model = model
        self.messages: list[Any] = []

    def invoke(self, prompt: Any) -> Any:
        message = self.model.invoke(prompt)
        self.messages.append(message)
        return message


@mlflow.trace(span_type=SpanType.CHAIN)
def run_strategy_with_metrics(
    query: str,
    strategy: str,
    execute: Callable[[TokenTrackingLLM, Any, str], dict[str, Any]],
    conversation_id: str | None = None,
    retriever: Any | None = None,
    exchange_limit: int = 5,
    owner_id: str | None = None,
) -> dict[str, Any]:
    hyde = importlib.import_module(f"{__package__}.rag_hyde")
    if exchange_limit < 1:
        raise ValueError("exchange_limit must be at least 1")

    conversation_id = conversation_id or hyde.create_conversation(owner_id)
    conversation = hyde.get_conversation(conversation_id, owner_id)
    if conversation is None:
        raise ValueError(f"Unknown conversation ID: {conversation_id}")

    if mlflow.get_current_active_span() is not None:
        mlflow.update_current_trace(
            tags={"pipeline": "rag", "retrieval_method": strategy.lower().replace(" ", "_")},
            metadata={"technique": strategy},
        )
    model, retriever = hyde.get_rag_components(retriever)
    tracked_model = TokenTrackingLLM(model)
    history_context = hyde._history_as_text(
        conversation["messages"], conversation["summary"]
    )
    result = execute(tracked_model, retriever, history_context)
    result["retrieved_documents"] = result.get("retrieved_documents", [])
    response = str(result["response"])
    if not response.strip():
        raise ValueError(
            "The selected strategy returned an empty response; the model may "
            "have hit the output token limit. Try again or raise "
            "RAG_LAB_MAX_OUTPUT_TOKENS."
        )

    pending_messages = conversation["messages"] + [
        {"role": "user", "content": query},
        {"role": "assistant", "content": response},
    ]
    updated_summary = conversation["summary"]
    summarized = len(pending_messages) // 2 >= exchange_limit
    summary_message = None
    summarized_message_count = 0
    last_summarized_id = None
    if summarized:
        exchanges_to_summarize = (
            len(pending_messages) // 2 // exchange_limit * exchange_limit
        )
        summarized_message_count = exchanges_to_summarize * 2
        summarized_messages = pending_messages[:summarized_message_count]
        if summarized_message_count <= len(conversation["messages"]):
            last_summarized_id = conversation["messages"][summarized_message_count - 1]["id"]
        updated_summary, summary_message = hyde._summarize_history(
            tracked_model, conversation["summary"], summarized_messages
        )

    tracked_messages = tracked_model.messages + ([summary_message] if summarized else [])
    input_tokens = sum(hyde._message_usage(message)[0] for message in tracked_messages)
    output_tokens = sum(hyde._message_usage(message)[1] for message in tracked_messages)
    costs = [hyde._message_cost(message) for message in tracked_messages]
    cost_usd = sum(costs) if costs and all(cost is not None for cost in costs) else None
    models = sorted(
        {
            str(message.response_metadata.get("model_name", "unknown"))
            for message in tracked_messages
        }
    )
    model_names = ", ".join(models)

    hyde.initialize_usage_database()
    with sqlite3.connect(hyde.DATABASE_PATH) as connection:
        cursor = connection.execute(
            """INSERT INTO hyde_runs (
                   query, hypothetical_document, response, input_tokens,
                   output_tokens, total_tokens, cost_usd, model,
                   conversation_id, strategy, strategy_details
               ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                query,
                str(result.get("hypothetical_document", "")),
                response,
                input_tokens,
                output_tokens,
                input_tokens + output_tokens,
                cost_usd,
                model_names,
                conversation_id,
                strategy,
                json.dumps(result.get("details", {}), ensure_ascii=False),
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
            [(conversation_id, "user", query), (conversation_id, "assistant", response)],
        )
        if summarized:
            if last_summarized_id is None:
                last_summarized_id = (
                    first_new_message_id + summarized_message_count - len(conversation["messages"]) - 1
                )
            connection.execute(
                """UPDATE conversations SET summary = ?, summarized_through_id = ?,
                   updated_at = CURRENT_TIMESTAMP WHERE id = ?""",
                (updated_summary, last_summarized_id, conversation_id),
            )
        else:
            connection.execute(
                "UPDATE conversations SET updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                (conversation_id,),
            )

    return {
        "id": run_id,
        "conversation_id": conversation_id,
        "strategy": strategy,
        "query": query,
        "response": response,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "cost_usd": cost_usd,
        "model": model_names,
        "summary_updated": summarized,
        "conversation_summary": updated_summary,
        "hypothetical_document": result.get("hypothetical_document", ""),
        "details": result.get("details", {}),
        "retrieved_documents": result.get("retrieved_documents", []),
    }
