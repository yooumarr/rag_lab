from typing import Any

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, FewShotChatMessagePromptTemplate

from .strategy_runtime import TokenTrackingLLM, run_strategy_with_metrics


EXAMPLES = [
    {"input": "Could the members of The Police perform lawful arrests?", "output": "what can the members of The Police do?"},
    {"input": "Jan Sindel was born in what country?", "output": "what is Jan Sindel's personal history?"},
]
EXAMPLE_PROMPT = ChatPromptTemplate.from_messages([("human", "{input}"), ("ai", "{output}")])
FEW_SHOT_PROMPT = FewShotChatMessagePromptTemplate(example_prompt=EXAMPLE_PROMPT, examples=EXAMPLES)
STEP_BACK_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "Paraphrase the question as a broader, more general question that is easier to answer. Return only the revised question."),
    FEW_SHOT_PROMPT,
    ("user", "{question}"),
])
ANSWER_PROMPT = ChatPromptTemplate.from_template("""Answer the original question using the retrieved context and conversation history.
Use history only to resolve references. Prefer retrieved context when there is a conflict.
Conversation history:
{history}

Normal retrieved context:
{normal_context}

Broader-question context:
{step_back_context}

Question: {question}
Answer:""")
PARSER = StrOutputParser()


def execute_step_back(llm: TokenTrackingLLM, retriever: Any, history: str, question: str) -> dict[str, Any]:
    broader_question = PARSER.parse(llm.invoke(STEP_BACK_PROMPT.invoke({"question": question})).content).strip()
    normal_docs = retriever.invoke(question)
    broader_docs = retriever.invoke(broader_question)
    answer = PARSER.parse(llm.invoke(ANSWER_PROMPT.invoke({"history": history, "normal_context": normal_docs, "step_back_context": broader_docs, "question": question})).content)
    return {
        "response": answer,
        "details": {"broader_question": broader_question},
        "retrieved_documents": [*normal_docs, *broader_docs],
    }


def run_step_back_with_metrics(
    query: str,
    conversation_id: str | None = None,
    exchange_limit: int = 5,
    retriever: Any | None = None,
    owner_id: str | None = None,
) -> dict[str, Any]:
    return run_strategy_with_metrics(
        query,
        "Step back",
        lambda llm, active_retriever, history: execute_step_back(
            llm, active_retriever, history, query
        ),
        conversation_id,
        retriever,
        exchange_limit,
        owner_id,
    )


