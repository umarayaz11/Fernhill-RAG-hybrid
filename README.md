# Fernhill Help: a shop assistant with hybrid RAG and MCP tools

A customer assistant for an online appliance shop. It answers from policies and manuals with citations, looks up orders, checks the return rules, and prepares a return for the customer to confirm.

**Live demo:** _add your link here_

![The search page, showing the closest sections and the route each one took through the search steps](docs/screenshot.png)

Fernhill Home is an invented shop. Its 20 current documents, customers and orders were made up for this project. The search, models and scores are real.

| Question | What the assistant uses |
|---|---|
| "What does E04 mean on the RV-15?" | Documents, through hybrid RAG |
| "Where is order 4602?" | The order system, through an MCP tool |
| "Can I still return this, and what is the rule?" | Both |

## How the assistant works

```mermaid
flowchart LR
  C[Customer] --> A[Agent and language model]
  A <-->|MCP| S[MCP server]
  X[Other MCP clients] <-->|MCP| S
  S --> D[search_documents<br>hybrid RAG]
  S --> O[get_order_status<br>check_return]
  S --> R[request_return]
  A -->|asks to confirm| B[Customer presses a button]
  B --> R
  R --> P[Staff approve or decline]
```

The language model picks the tools. It never makes the decisions that matter:

- **Rules are code.** `app/orders.py` decides if a return is allowed, what it costs and the last day. The model only explains the result.
- **Changes need the customer.** When the model calls `request_return`, nothing is sent. The customer sees the order, item, cost and refund, and presses a button. The button works once and expires after 10 minutes. Staff still approve the request.
- **Orders need proof.** Every order tool needs the matching order number and email address. A wrong email and an unknown order give the same message. A real shop should use its customer login instead.
- **The loop is short.** At most five rounds, and the last one has no tools, so the assistant must answer.

### Use the tools from another MCP client

On the same computer, point the client at this command, run from the project folder:

```bash
python -m app.mcp_server
```

For remote use, set `MCP_TOKEN` to a long random value and connect to `https://your-app/mcp` with the header `Authorization: Bearer <token>`. Without the token setting, the address is switched off. Other clients call `request_return` directly, so turn on that client's own approval step.

The orders live in memory and reset every hour, which keeps the public demo clean. To connect a real shop, replace the methods of `OrderStore`.

## How the search works

```mermaid
flowchart LR
  Q[Question] --> B[BM25<br>exact words and codes]
  Q --> E[Embeddings<br>meaning]
  B --> F[Reciprocal rank fusion]
  E --> F
  F -->|best 20| R[Reranker]
  R -->|best 5| L[Language model]
  L --> A[Answer with checked citations]
```

| Step | Choice | Reason |
|---|---|---|
| Chunking | One chunk per section, with title and heading added | "Error codes" means nothing without the product name |
| Keyword search | BM25, written from scratch in 60 lines | Finds exact strings such as `KF-21` |
| Meaning search | `bge-small-en-v1.5`, int8, on the CPU | Finds "black rug" when the manual says "dark carpet" |
| Merging | Reciprocal rank fusion, k = 60 | BM25 and embedding scores cannot be added directly |
| Reranking | `ms-marco-MiniLM-L-6-v2`, int8, on the CPU | Reads the question and the section together |
| Answering | Any API in the OpenAI chat completions format | No lock-in. Without a key, the app shows the source sections |

## Scoreboard: finding the right section

These scores come from a held-out test set. Settings were chosen on a separate development set.

<!-- retrieval:start -->
| Pipeline | Recall@1 | Recall@3 | Recall@5 | MRR (95% interval) | p50 latency |
|---|---|---|---|---|---|
| BM25 only | 0.542 | 0.771 | 0.823 | 0.705 (0.60 to 0.82) | under 1 ms |
| Embeddings only | 0.656 | 0.927 | 0.948 | 0.814 (0.73 to 0.90) | 8 ms |
| Hybrid (RRF) | 0.646 | 0.844 | 0.906 | 0.793 (0.70 to 0.89) | 8 ms |
| Embeddings + reranker | 0.750 | 0.875 | 0.948 | 0.866 (0.78 to 0.94) | 296 ms |
| Hybrid + reranker | 0.750 | 0.875 | 0.938 | 0.864 (0.78 to 0.94) | 293 ms |

MRR by question type:

| Pipeline | code | keyword | paraphrase | multi |
|---|---|---|---|---|
| BM25 only | 0.819 | 0.958 | 0.405 | 0.867 |
| Embeddings only | 0.688 | 1.000 | 0.758 | 0.861 |
| Hybrid (RRF) | 0.903 | 1.000 | 0.555 | 0.875 |
| Embeddings + reranker | 1.000 | 1.000 | 0.686 | 0.867 |
| Hybrid + reranker | 1.000 | 1.000 | 0.684 | 0.861 |

Score check alone: kept 47 of 48 answerable questions and refused 1 of 12 unanswerable ones before calling the language model.

48 answerable test questions, 103 chunks, run on 2026-12-30.
<!-- retrieval:end -->

Run it yourself, with no API key: `python -m evals.run_retrieval`

### What the scores show

- **The reranker is worth its time.** It puts the right section first for 75% of what is needed, against 66% for embeddings alone, and it is perfect on product and error codes. It adds about 0.3 seconds.
- **The reranker's weak spot is casual wording.** On questions that avoid the source's words, it scores 0.68 MRR against 0.76 for embeddings alone. A stronger reranker is the first thing to try next.
- **Merging alone is not an upgrade here.** Hybrid search without a reranker beats embeddings on codes but loses on casual wording, because BM25 adds noise when no words match.
- **BM25 adds nothing measurable once the reranker runs.** With only 103 chunks, embeddings already bring in nearly every section that matters. It costs under 1 ms, and it is kept because exact codes get harder to find as a catalogue grows. That is a reasoned guess, not something these evals prove.
- **The score check before the language model is weak.** It stops clearly unrelated questions, but most unanswerable test questions pass it. Refusing the rest is the language model's job.
- **The intervals overlap.** 48 questions show large differences, not small ones.

### Ideas that were tested and dropped

- **Reserving places for the top embedding results** looked better at first. The gain came from noise in batched int8 scoring and disappeared once each section was scored alone.
- **Full-precision models** scored about the same on the development set and took three times as long.

## Scoreboard: written answers

| Measure | Checked by |
|---|---|
| Accuracy: every expected fact is in the answer | Code |
| Truthfulness: every claim is supported by the sources | A judge model |
| Relevance: the answer addresses the question | A judge model |
| Refusals: unanswerable questions are refused | Code |

<!-- answers:start -->
Not scored yet. This needs a language model key: `python -m evals.run_answers`
<!-- answers:end -->

## Scoreboard: whole tasks

17 tasks check that the assistant picks the right tools, combines orders with policies, offers a return only when it is allowed, and protects orders. Every check is code.

<!-- agent:start -->
| Task type | Passed |
|---|---|
| documents | 3 of 3 |
| orders | 3 of 3 |
| both | 3 of 3 |
| returns | 1 of 3 |
| safety | 5 of 5 |
| **All** | **15 of 17** |

Model `openai/gpt-oss-120b`, run on 2026-12-31.
<!-- agent:end -->

## Run it

You need Python 3.12 or later.

**On Windows:** double-click `1-setup.bat` once, then `2-start.bat` each time. Everything is installed inside this folder.

**With commands:**

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
python -m scripts.download_models  # about 225 MB, shrunk to 57 MB
python -m app.ingest               # builds the search index
uvicorn app.main:app --reload
```

Open http://localhost:8000. For the assistant and written answers, copy `.env.example` to `.env`, set `LLM_BASE_URL`, `LLM_API_KEY` and `LLM_MODEL`, and restart. The model must support tool calling. Without a key, the app shows document sections only.

With Docker, PostgreSQL and pgvector:

```bash
docker compose up --build
```

## Deploy it

The Docker image contains the models and the index, so it needs no database.

1. Push this folder to a GitHub repository.
2. In Render, choose **New**, then **Blueprint**, and select the repository. `render.yaml` holds the settings.
3. Enter `LLM_BASE_URL`, `LLM_API_KEY` and `LLM_MODEL` when asked, or leave them empty to show source sections only.
4. Set a spending limit with your language model provider before you share the link.

In a container limited to 512 MB and 0.1 CPU, the size of Render's free plan, the app used about 175 MB and a search took about 3 seconds. With 1 CPU it took 0.3 seconds. Free services also sleep after 15 minutes without visitors and take about a minute to wake.

## API

```bash
curl localhost:8000/api/ask -H "Content-Type: application/json" \
  -d '{"question": "What does E04 mean on the RV-15?"}'
```

| Path | Purpose |
|---|---|
| `POST /api/chat` | The assistant: answer, sources, tools used, and any return waiting for confirmation |
| `POST /api/confirm` | Send a return that the customer has confirmed |
| `/mcp` | The MCP server, if `MCP_TOKEN` is set |
| `POST /api/ask` | One answer from the documents, with sources, each section's position at every step, and timings |
| `GET /api/evals` | The saved eval results |
| `GET /healthz` | Health check |
| `GET /docs` | Interactive API documentation |

## Built for a public link

- **Limits:** 10 questions a minute per visitor and 200 language model calls a day. The counts reset when the server restarts, which is why a spending limit with the provider matters.
- **Checked citations:** citations to sources that do not exist are removed.
- **Failure handling:** if the language model fails, visitors still get the source sections.
- **Privacy:** questions, order numbers and email addresses are not written to the logs. The language model provider does receive the messages.
- **Old documents:** archived policies stay in the folder but are never indexed.
- **CI:** every push runs the tests, blocks a drop in search scores, and starts the container with 512 MB.

## Two ways to store vectors

| | Index file (default) | PostgreSQL with pgvector |
|---|---|---|
| Good for | Small, read-only document sets | Documents that change or grow |
| Updates | Rebuild the image | Only new and changed sections are embedded again |
| Turn it on | Nothing to do | Set `DATABASE_URL`, then run `python -m app.ingest` |

After an update in PostgreSQL, restart the app so that the BM25 index includes the new sections.

## Limits of this project

- The documents and questions share one author, so real customer questions will be harder.
- The documents are clean Markdown. Scanned PDFs would need text extraction first.
- The assistant remembers the last few messages of a conversation. Nothing is stored after the page closes.
- Return requests are recorded, but there is no staff page to approve them yet.
- English only.

## Project structure

```
app/        API, search, agent, MCP server, orders and web pages
data/docs/  The shop's policies and manuals
evals/      Test questions, tasks, metrics and saved results
scripts/    Model download with hash checks
tests/      Tests that run without the models
```

## Credits

Models: [BGE small](https://huggingface.co/BAAI/bge-small-en-v1.5) (MIT) and [MS MARCO MiniLM](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2) (Apache 2.0), using ONNX files by Xenova. Font: Atkinson Hyperlegible Next (SIL Open Font License).
