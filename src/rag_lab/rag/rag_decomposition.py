from typing import Any

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from .strategy_runtime import TokenTrackingLLM, run_strategy_with_metrics


DECOMPOSE_PROMPT = ChatPromptTemplate.from_template("""Break the question into three focused subquestions that can be answered independently. Return one question per line and nothing else.
Question: {question}
""")
SUBANSWER_PROMPT = ChatPromptTemplate.from_template("""Answer this subquestion using the retrieved context and conversation history. Be concise and do not invent facts.
Conversation history:
{history}

Earlier question-answer pairs:
{q_a_pairs}

Retrieved context:
{context}

Subquestion: {question}
Answer:""")
SYNTHESIS_PROMPT = ChatPromptTemplate.from_template("""Synthesize a direct answer to the original question using these question-answer pairs and conversation history. Resolve references using history and do not add unsupported claims.
Conversation history:
{history}

Question-answer pairs:
{context}

Original question: {question}
Answer:""")
PARSER = StrOutputParser()


def _parse_subquestions(text: str, question: str) -> list[str]:
    questions = [line.strip(" -*\t0123456789.") for line in text.splitlines()]
    questions = list(dict.fromkeys(item for item in questions if item))
    return questions or [question]


def execute_decomposition(llm: TokenTrackingLLM, retriever: Any, history: str, question: str) -> dict[str, Any]:
    generated = PARSER.parse(llm.invoke(DECOMPOSE_PROMPT.invoke({"question": question})).content)
    subquestions = _parse_subquestions(generated, question)
    pairs: list[tuple[str, str]] = []
    retrieved_documents: list[Any] = []
    for subquestion in subquestions:
        context = retriever.invoke(subquestion)
        retrieved_documents.extend(context)
        earlier_pairs = "\n\n".join(f"Question: {q}\nAnswer: {a}" for q, a in pairs) or "None yet."
        answer = PARSER.parse(llm.invoke(SUBANSWER_PROMPT.invoke({"history": history, "q_a_pairs": earlier_pairs, "context": context, "question": subquestion})).content)
        pairs.append((subquestion, answer))
    formatted_pairs = "\n\n".join(f"Question: {q}\nAnswer: {a}" for q, a in pairs)
    response = PARSER.parse(llm.invoke(SYNTHESIS_PROMPT.invoke({"history": history, "context": formatted_pairs, "question": question})).content)
    return {
        "response": response,
        "details": {"subquestions": subquestions, "subanswers": [answer for _, answer in pairs]},
        "retrieved_documents": retrieved_documents,
    }


def run_decomposition_with_metrics(
    query: str,
    conversation_id: str | None = None,
    exchange_limit: int = 5,
    retriever: Any | None = None,
    owner_id: str | None = None,
) -> dict[str, Any]:
    return run_strategy_with_metrics(
        query,
        "Decomposition",
        lambda llm, active_retriever, history: execute_decomposition(
            llm, active_retriever, history, query
        ),
        conversation_id,
        retriever,
        exchange_limit,
        owner_id,
    )
