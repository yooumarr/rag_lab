# RAG Lab

An interactive Streamlit app for comparing RAG query strategies over uploaded PDF documents. It includes guest sessions, account-owned notes, usage tracking, and local MCP tools for retrieving a user's saved notes.

## Run locally

```powershell
uv sync
uv run python -m streamlit run src/rag_lab/app.py
```

Set `OPENROUTER_API_KEY` in a local, git-ignored `.env` file before sending prompts. Guest sessions require no account; their chats are removed on explicit exit or after the configured inactivity timeout. Accounts can save responses as private notes.

## Private notes and MCP

Register or log in, then use **Save this response to My Notes** after a RAG answer. Notes are scoped to the account that saved them. The local MCP server exposes only `list_my_notes`, `read_my_note`, and `search_my_notes`; it resolves the account from a bearer token rather than accepting a caller-supplied user ID.

In the signed-in sidebar, open **MCP access** and create a token. Copy it into the local `.env` file as `RAG_LAB_MCP_TOKEN`, then launch the stdio server from the project root:

```powershell
uv run python -m rag_lab.mcp_server
```

Treat the MCP token like a password. The database stores only its hash; revoking tokens in the app invalidates existing clients. This is a local stdio MCP setup, not a remotely hosted HTTP MCP endpoint.

PDF retrieval and private-note semantic search both use OpenRouter's `text-embedding-3-small` model. Note vectors are stored in SQLite and kept scoped to their owner. Switching embedding models causes existing note vectors to be rebuilt on the next note search. The SQLite databases remain local runtime data and are ignored by Git.

## Evaluation

`eval/` holds a golden query set and a two-phase evaluation harness:

```powershell
uv run python eval/run_eval.py                # retrieval-only: recall@k against expected sources
uv run python eval/run_eval.py --judge --limit 3 --report eval/reports/run.jsonl
```

The `--judge` phase generates answers with the configured LLM and runs two LLM-as-judge checks (faithfulness against retrieved context, and whether the answer directly addresses the question). Judge verdicts are printed next to the answers and evidence so they can be calibrated against human judgment before being trusted. Judge failures are reported as errors and excluded from averages.
