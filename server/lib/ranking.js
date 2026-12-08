// Stage 1 (combine vector + keyword lists) and stage 2 (re-rank).
const { similarity } = require('./math');
const { tokenize } = require('./text');
const { OLLAMA_URL } = require('./config');

// Rescale scores to 0..1 so different scoring systems can be blended. Missing ids get 0.
function minMaxScaler(scoreMap) {
  const values = Object.values(scoreMap).map(x => x.score);
  const lo = Math.min(...values), hi = Math.max(...values);
  return id => !scoreMap[id] ? 0 : hi > lo ? (scoreMap[id].score - lo) / (hi - lo) : 1;
}

// STAGE 1. vectorMap / keywordMap look like { c3: { score, rank } }.
//   vector   : trust the embedding similarity
//   bm25     : trust keyword matching
//   hybrid   : fuse both. rrf  = sum of 1/(60+rank) from each list (uses ranks only)
//                         weighted = alpha*vector + (1-alpha)*bm25 after 0..1 scaling
function firstStage({ vectorMap, keywordMap, mode, fusion, alpha }) {
  const scaleVector = minMaxScaler(vectorMap), scaleKeyword = minMaxScaler(keywordMap);
  const ids = mode === 'vector' ? Object.keys(vectorMap)
            : mode === 'bm25' ? Object.keys(keywordMap)
            : [...new Set([...Object.keys(vectorMap), ...Object.keys(keywordMap)])];

  const scoreOf = id => {
    if (mode === 'vector') return vectorMap[id].score;
    if (mode === 'bm25') return keywordMap[id].score;
    if (fusion === 'rrf') return (vectorMap[id] ? 1 / (60 + vectorMap[id].rank) : 0) + (keywordMap[id] ? 1 / (60 + keywordMap[id].rank) : 0);
    return alpha * scaleVector(id) + (1 - alpha) * scaleKeyword(id);
  };

  const rows = ids.map(id => ({ id, vector: vectorMap[id]?.score, bm25: keywordMap[id]?.score, score: scoreOf(id) }))
                  .sort((a, b) => b.score - a.score);
  rows.forEach((row, i) => row.rank = i + 1);
  return rows;
}

// MMR: pick results one at a time. Each pick maximises  lambda*relevance - (1-lambda)*similarity-to-already-picked,
// so near-duplicate chunks get pushed down.
function mmr(stage1, { k, lambda, getVec }) {
  const relevance = minMaxScaler(Object.fromEntries(stage1.map(x => [x.id, { score: x.score }])));
  const pool = [...stage1], picked = [];
  while (pool.length && picked.length < k) {
    let best, bestScore = -Infinity;
    for (const x of pool) {
      const redundancy = picked.length ? Math.max(...picked.map(y => similarity(getVec(x.id), getVec(y.id), 'cosine'))) : 0;
      const score = lambda * relevance(x.id) - (1 - lambda) * redundancy;
      if (score > bestScore) { bestScore = score; best = x; }
    }
    picked.push({ ...best, score: bestScore });
    pool.splice(pool.indexOf(best), 1);
  }
  return picked;
}

// LEXICAL: cheap stand-in for a cross-encoder. Blend stage-1 score with how many query words the chunk
// contains, plus a small bonus if the exact query phrase appears.
function lexical(stage1, { query, getText }) {
  const relevance = minMaxScaler(Object.fromEntries(stage1.map(x => [x.id, { score: x.score }])));
  const queryTerms = [...new Set(tokenize(query))];
  return stage1.map(x => {
    const text = getText(x.id).toLowerCase(), words = new Set(tokenize(text));
    const coverage = queryTerms.length ? queryTerms.filter(t => words.has(t)).length / queryTerms.length : 0;
    const phraseBonus = text.includes(query.toLowerCase().trim()) ? 0.2 : 0;
    return { ...x, coverage, score: 0.5 * relevance(x.id) + 0.5 * Math.min(1, coverage + phraseBonus) };
  }).sort((a, b) => b.score - a.score);
}

// LLM: ask a local model to grade each passage 0-10 (slow; only the best 2*k first-stage results are graded)
async function llmRerank(stage1, { query, k, llmModel, getText }) {
  const grade = async x => {
    const res = await fetch(OLLAMA_URL + '/api/generate', {
      method: 'POST', headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ model: llmModel || 'llama3.2', stream: false, options: { temperature: 0 },
        prompt: `Rate 0-10 how well the passage answers the query. Reply with only a number.\nQuery: ${query}\nPassage: ${getText(x.id)}` }),
    }).catch(() => { throw new Error('Cannot reach Ollama for LLM re-ranking'); });
    const json = await res.json();
    if (json.error) throw new Error('Ollama: ' + json.error);
    return { ...x, score: parseFloat(json.response?.match(/\d+(\.\d+)?/)?.[0] ?? 0) };
  };
  return (await Promise.all(stage1.slice(0, k * 2).map(grade))).sort((a, b) => b.score - a.score);
}

// STAGE 2 dispatcher
async function rerank(ranker, stage1, ctx) {
  if (ranker === 'mmr') return mmr(stage1, ctx);
  if (ranker === 'lexical') return lexical(stage1, ctx);
  if (ranker === 'llm') return llmRerank(stage1, ctx);
  return stage1; // 'none': keep stage-1 order
}

module.exports = { firstStage, rerank };
