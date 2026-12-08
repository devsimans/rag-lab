// Central place for settings read from environment variables.
module.exports = {
  OLLAMA_URL: process.env.OLLAMA_URL || 'http://localhost:11434', // local Ollama server (embeddings + LLM re-ranking)
  OPENAI_API_KEY: process.env.OPENAI_API_KEY,                     // only needed for the "openai" embedder
};
