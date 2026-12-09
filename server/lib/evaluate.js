// Evaluation lab: measure retrieval quality instead of guessing.
// A test case is a question plus a phrase that the right chunk must contain. Using a phrase (not a chunk id)
// lets us compare chunking strategies fairly, because chunk ids change with every strategy.
const { chunkText } = require('./chunking');
const { embedTexts } = require('./embeddings');
const { buildBM25 } = require('./bm25');
const { topK } = require('./math');
const { firstStage } = require('./ranking');

const normalize = s => s.toLowerCase().replace(/\s+/g, ' ');
const rankMap = hits => Object.fromEntries(hits.map((h, i) => [h.id, { score: h.score, rank: i + 1 }]));

// Try every (chunking strategy x retrieval setup) pair and score it on the test cases.
// Metrics:  recall@k = share of questions whose answer phrase shows up in the top k chunks
//           MRR      = average of 1/rank of the first correct chunk (1.0 = always ranked first)
// Search is exact (brute force) here, so the numbers reflect chunking and embedding, not index approximation.
async function runEvaluation(text, { tests, k = 4, size = 170, overlap = 20, strategies, setups }) {
  if (!tests?.length) throw new Error('Add at least one test case (question | expected phrase)');
  const cells = [], queryVecs = {};                       // query embeddings are reused across strategies

  for (const strategy of strategies) {
    const chunks = chunkText(text, { strategy, size, overlap });
    const keywordSearch = buildBM25(chunks), chunkVecs = {};

    for (const setup of setups) {
      let vecs = null, qvecs = null;
      if (setup.mode !== 'bm25') {                        // embed chunks and questions once per embedder
        chunkVecs[setup.embedder] ||= (await embedTexts(chunks.map(c => c.text), { embedder: setup.embedder, dim: 256 })).vecs;
        queryVecs[setup.embedder] ||= (await embedTexts(tests.map(t => t.q), { embedder: setup.embedder, dim: 256 })).vecs;
        vecs = chunkVecs[setup.embedder]; qvecs = queryVecs[setup.embedder];
      }

      const results = tests.map((test, i) => {
        // Rank the chunks the same way the real pipeline does (vector, bm25 or RRF hybrid)...
        const vectorHits = vecs ? topK(chunks.map((c, j) => ({ id: c.id, vec: vecs[j] })), qvecs[i], chunks.length, 'cosine') : [];
        const keywordHits = keywordSearch(test.q).filter(h => h.score > 0);
        const ranked = firstStage({ vectorMap: rankMap(vectorHits), keywordMap: rankMap(keywordHits), mode: setup.mode, fusion: 'rrf', alpha: 0.5 }).map(r => r.id);
        // ...then find the first chunk that contains the expected phrase
        const position = ranked.findIndex(id => normalize(chunks[+id.slice(1)].text).includes(normalize(test.expect)));
        const rank = position >= 0 && position < k ? position + 1 : null; // null = missed the top k
        const top = ranked[0] ? chunks[+ranked[0].slice(1)].text : '';
        return { q: test.q, expect: test.expect, rank, top: top.slice(0, 110) };
      });

      const hits = results.filter(r => r.rank);
      cells.push({
        strategy, setup: setup.id, chunks: chunks.length, avgLen: Math.round(chunks.reduce((a, c) => a + c.text.length, 0) / chunks.length),
        recall: hits.length / tests.length, mrr: hits.reduce((s, r) => s + 1 / r.rank, 0) / tests.length, results,
      });
    }
  }
  return { cells, k, tests: tests.length };
}

module.exports = { runEvaluation };
