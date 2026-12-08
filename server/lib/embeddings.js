// Turning text into vectors. Four interchangeable "embedders" share one entry point: embedTexts().
const { unit } = require('./math');
const { tokenize } = require('./text');
const { OLLAMA_URL, OPENAI_API_KEY } = require('./config');

// FNV-1a: a fast string hash that returns a 32-bit unsigned number
function fnv1a(str) {
  let h = 2166136261;
  for (let i = 0; i < str.length; i++) { h ^= str.charCodeAt(i); h = Math.imul(h, 16777619); }
  return h >>> 0;
}

// The "hashing trick" embedder:
//   1. split text into words (optionally also word pairs)
//   2. hash each word to pick ONE dimension and a +1 / -1 sign
//   3. add (1 + log(count)) into that dimension, then scale the vector to length 1
// It matches words, not meaning, but is instant, offline and easy to explain.
function hashEmbed(text, dims, useBigrams) {
  const words = tokenize(text), grams = [...words];
  if (useBigrams) for (let i = 0; i < words.length - 1; i++) grams.push(words[i] + ' ' + words[i + 1]);

  const counts = {};
  grams.forEach(g => counts[g] = (counts[g] || 0) + 1);

  const vec = Array(dims).fill(0), trace = {}; // trace remembers gram -> [dimension, sign] for the UI
  for (const [gram, count] of Object.entries(counts)) {
    const h = fnv1a(gram), dim = h % dims, sign = (h >>> 16) & 1 ? 1 : -1;
    vec[dim] += sign * (1 + Math.log(count));
    trace[gram] = [dim, sign];
  }
  return { vec: unit(vec), trace };
}

// Turn the trace object into a short list the UI can show as chips
const formatTrace = (trace, limit) => Object.entries(trace).slice(0, limit).map(([gram, [dim, sign]]) => ({ gram, dim, sign }));

const postJson = (url, headers, body) =>
  fetch(url, { method: 'POST', headers: { 'content-type': 'application/json', ...headers }, body: JSON.stringify(body) });

// Embed many texts with the embedder chosen in the UI.
// Returns { vecs: number[][], traces?: [...] } (traces only exist for the hash embedders).
async function embedTexts(texts, { embedder, model, dim = 256 }) {
  if (embedder === 'hash' || embedder === 'hash2') {
    const results = texts.map(t => hashEmbed(t, +dim, embedder === 'hash2'));
    return { vecs: results.map(r => r.vec), traces: results.map(r => r.trace) };
  }

  if (embedder === 'ollama') { // neural embeddings from a local model
    const name = model || 'nomic-embed-text';
    const res = await postJson(OLLAMA_URL + '/api/embed', {}, { model: name, input: texts })
      .catch(() => { throw new Error(`Cannot reach Ollama. Run \`ollama serve\` and \`ollama pull ${name}\``); });
    if (!res.ok) throw new Error('Ollama: ' + await res.text());
    return { vecs: (await res.json()).embeddings };
  }

  if (embedder === 'openai') { // hosted neural embeddings
    if (!OPENAI_API_KEY) throw new Error('Set the OPENAI_API_KEY environment variable before starting the server');
    const res = await postJson('https://api.openai.com/v1/embeddings', { authorization: 'Bearer ' + OPENAI_API_KEY },
      { model: model || 'text-embedding-3-small', input: texts });
    const json = await res.json();
    if (!res.ok) throw new Error(json.error?.message);
    return { vecs: json.data.map(d => d.embedding) };
  }

  throw new Error('Unknown embedder: ' + embedder);
}

module.exports = { embedTexts, hashEmbed, formatTrace };
