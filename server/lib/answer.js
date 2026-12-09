// The "G" in RAG: build the prompt from retrieved chunks, generate an answer, then check it against the sources.
const { tokenize } = require('./text');
const { OLLAMA_URL } = require('./config');

const estimateTokens = text => Math.ceil(text.length / 4); // rough rule of thumb: 1 token is about 4 characters

// Number the chunks [1], [2]... and add them to the prompt in rank order until the token budget is full.
// Chunks that do not fit are reported as "dropped" so the UI can show what the model never saw.
function buildPrompt(question, chunks, budget) {
  const sources = [], dropped = []; let tokens = 0;
  for (const chunk of chunks) {
    const t = estimateTokens(chunk.text);
    if (sources.length && tokens + t > budget) { dropped.push(chunk.id); continue; } // always keep at least one source
    sources.push({ n: sources.length + 1, id: chunk.id, text: chunk.text, tokens: t }); tokens += t;
  }
  const prompt =
    'Answer the question using ONLY the sources below. Cite sources like [1]. If the sources do not contain the answer, say you do not know.\n\n' +
    'Sources:\n' + sources.map(s => `[${s.n}] ${s.text}`).join('\n') + `\n\nQuestion: ${question}\nAnswer:`;
  return { prompt, sources, dropped, tokens };
}

// OFFLINE writer: picks the source sentences that share the most words with the question and cites them.
// Not a language model, but it is always grounded, so it works without Ollama.
function extractiveAnswer(question, sources, limit = 3) {
  const queryTerms = new Set(tokenize(question)), candidates = [];
  for (const s of sources) {
    for (const sentence of s.text.match(/[^.!?]+[.!?]*/g) || []) {
      const words = tokenize(sentence), hits = words.filter(w => queryTerms.has(w)).length;
      if (hits) candidates.push({ text: sentence.trim().split(/\n+/).pop(), n: s.n, score: hits / (1 + Math.log(1 + words.length)) });
    }
  }
  if (!candidates.length) return 'The sources do not contain the answer.';
  return candidates.sort((a, b) => b.score - a.score).slice(0, limit)
    .sort((a, b) => a.n - b.n)                         // present them in source order
    .map(c => `${c.text} [${c.n}]`).join(' ');
}

// Send the answer word by word, so the UI can animate it like a streaming model
async function streamExtractive(question, sources, onToken) {
  for (const piece of extractiveAnswer(question, sources).split(/(\s+)/)) {
    if (!piece) continue;
    onToken(piece);
    if (piece.trim()) await new Promise(r => setTimeout(r, 35));
  }
}

// LLM writer: stream tokens from a local Ollama model (it answers with one JSON object per line)
async function streamOllama(prompt, model, onToken) {
  const res = await fetch(OLLAMA_URL + '/api/generate', {
    method: 'POST', headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ model: model || 'llama3.2', prompt, stream: true, options: { temperature: 0.2 } }),
  }).catch(() => { throw new Error('Cannot reach Ollama. Run `ollama serve`, or use the extractive writer'); });
  if (!res.ok) throw new Error('Ollama: ' + await res.text());

  const decoder = new TextDecoder(); let buffer = '';
  for await (const part of res.body) {
    buffer += decoder.decode(part, { stream: true });
    let newline;
    while ((newline = buffer.indexOf('\n')) >= 0) {
      const line = buffer.slice(0, newline).trim(); buffer = buffer.slice(newline + 1);
      if (!line) continue;
      const json = JSON.parse(line);
      if (json.error) throw new Error('Ollama: ' + json.error);
      if (json.response) onToken(json.response);
    }
  }
}

// Grounding check: for each answer sentence, what share of its words appear in the source(s) it cites?
// Low scores flag sentences the model may have made up.
function groundingScores(answer, sources) {
  const sentences = answer.match(/[^.!?]+[.!?]+(?:\s*\[\d+\])*|[^.!?]+$/g) || [];
  return sentences.map(sentence => {
    const cites = [...sentence.matchAll(/\[(\d+)\]/g)].map(m => +m[1]);
    const pool = cites.length ? sources.filter(s => cites.includes(s.n)) : sources;
    const known = new Set(pool.flatMap(s => tokenize(s.text)));
    const words = tokenize(sentence.replace(/\[\d+\]/g, ''));
    return { text: sentence.trim(), cites, cited: cites.length > 0, score: words.length ? words.filter(w => known.has(w)).length / words.length : 1 };
  });
}

module.exports = { extractiveAnswer, buildPrompt, streamExtractive, streamOllama, groundingScores };
