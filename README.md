# RAG Lab

A small, visual walkthrough of a retrieval-augmented generation pipeline. Upload a document, then step through chunking, embedding, indexing, retrieval, and re-ranking. Each stage is a separate API call, and the UI draws what that stage produced.

Everything stays in memory on the server. It is a single-user demo, not a production vector database.

## Pipeline

1. **Upload** — extract text from `.txt`, `.md`, or `.pdf`.
2. **Chunk** — split with `recursive`, `fixed`, `sentence`, `paragraph`, or `semantic`. Overlap repeats text at the edges so a sentence is not cut in half.
3. **Embed** — turn each chunk into a vector.
   - `hash` / `hash2` — local hashing trick (instant, offline). `hash2` also uses word pairs.
   - `ollama` — local model, default `nomic-embed-text`.
   - `openai` — `text-embedding-3-small` (needs `OPENAI_API_KEY`).
4. **Store** — index the vectors.
   - `flat` — compare the query with every vector (exact).
   - `ivf` — k-means clusters; search only the nearest clusters.
   - `lsh` — random hyperplanes; search nearby buckets.
5. **Retrieve** — embed the question and search. Modes are vector similarity, BM25, or hybrid (reciprocal rank fusion or a weighted blend). Metrics are cosine, dot product, and Euclidean. Recall is measured against an exact brute-force search.
6. **Rank** — optionally reorder with MMR (diversity), a lexical overlap check, or an Ollama model.

## Run

You need Node.js. Start the API and the UI in two terminals.

```bash
cd server
npm install
npm start
```

The API listens on [http://localhost:3001](http://localhost:3001).

```bash
cd client
npm install
npm run dev
```

Open [http://localhost:5173](http://localhost:5173). Vite proxies `/api` to the server. **Play demo** runs the whole pipeline on a built-in sample; `http://localhost:5173/?play` starts that automatically.

`hash` and `hash2` need nothing else. For Ollama embeddings or LLM re-ranking, run `ollama serve` and pull the model (`nomic-embed-text` for embeddings, `llama3.2` by default for re-ranking).

## Configuration

Read from the environment when the server starts (`server/lib/config.js`):

| Variable | Default | Used for |
| --- | --- | --- |
| `OLLAMA_URL` | `http://localhost:11434` | Ollama embeddings and LLM re-ranking |
| `OPENAI_API_KEY` | unset | the `openai` embedder |

## Layout

```
client/          React + Vite UI
  src/App.jsx    pipeline controls and visualizations
server/
  server.js      Express API: /api/upload, chunk, embed, store, search
  lib/           chunking, embeddings, indexes, BM25, ranking
```
