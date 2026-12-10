"""Shared RAG strategy catalogue used by the Django web app."""

STRATEGIES = {
    "HyDE": "Hypothetical Document Embeddings: generate a hypothetical answer passage, retrieve relevant documents, then answer using those documents.",
    "Step back": "Generate a broader question to retrieve background context before answering.",
    "Multi query": "Generate alternate query phrasings and retrieve documents for each.",
    "RAG fusion": "Generate multiple queries and combine ranked retrieval results.",
    "Decomposition": "Split a complex query into smaller questions and answer them together.",
}
