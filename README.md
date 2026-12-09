# RAG Lab

Node.js + React app that shows every step of a RAG pipeline.

## Run
    cd server && npm install && npm start      # API on :3001
    cd client && npm install && npm run dev    # UI on :5173

Open http://localhost:5173 and click "Play demo", or use `/?play`, `/?play=hnsw`, `/?play=realdb`, `/?play=agent`, `/?play=failures`.

## Optional services
- Qdrant (Real DB stage):   docker run -p 6333:6333 qdrant/qdrant      (override with QDRANT_URL)
- Ollama (neural embeddings, LLM answer/judge): ollama serve && ollama pull nomic-embed-text && ollama pull llama3.2
- OpenAI embeddings: set OPENAI_API_KEY before starting the server
