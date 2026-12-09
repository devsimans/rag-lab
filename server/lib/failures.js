// Failure lab: classic ways RAG goes wrong, each shown as a "broken" run next to a "fixed" run on the sample document.
// Every case was checked against the real pipeline code (same chunkers, embedders and rankers as the app).
const { runEvaluation } = require('./evaluate');
const { SAMPLE } = require('./sample');

const SETUPS = { bm25: { id: 'bm25', embedder: null, mode: 'bm25' }, hash: { id: 'hash', embedder: 'hash', mode: 'vector' }, hash2: { id: 'hash2', embedder: 'hash2', mode: 'vector' } };
const BASE = { strategy: 'recursive', size: 170, overlap: 20, setup: 'hash', k: 3 };

const CASES = [
  { id: 'cut', stage: 'Chunking', title: 'The answer was cut in half',
    q: 'what pressure does espresso use', expect: 'nine bars of pressure',
    bad: { ...BASE, strategy: 'fixed', size: 50, overlap: 0 }, fix: { ...BASE },
    why: 'Fixed 50-character cuts ignore sentence boundaries, so the key phrase is split across two chunks and neither one contains it.',
    lesson: 'Cut on natural boundaries (sentences, paragraphs) and use overlap, so an idea stays in one piece.' },
  { id: 'rank', stage: 'Retrieval depth', title: 'The right chunk ranked 9th',
    q: 'when do marathon runners taper', expect: 'two weeks',
    bad: { ...BASE, k: 3 }, fix: { ...BASE, k: 10 },
    why: 'The chunk is in the index, but "taper" never matches "tapering", so it ranks far down. Top 3 never sees it.',
    lesson: 'Retrieve a wider candidate list and let a re-ranker (or a larger K) sort it out, at the cost of a longer prompt.' },
  { id: 'vocab', stage: 'Search method', title: 'Keyword search misses another word form',
    q: 'how are embeddings compared', expect: 'cosine similarity',
    bad: { ...BASE, setup: 'bm25' }, fix: { ...BASE, setup: 'hash2' },
    why: 'The document says "compares", the question says "compared". BM25 needs the exact same word, so it finds nothing.',
    lesson: 'Embedding search tolerates wording differences (here it still leans on shared words like "embeddings"). Real neural embeddings, or the Agent stage rewriting the query, go further.' },
];

const meta = c => ({ id: c.id, stage: c.stage, title: c.title, q: c.q, expect: c.expect, why: c.why, lesson: c.lesson });
const describe = c => ({ id: c.id, ...meta(c) });

// Run one configuration on the sample document and report where the expected phrase landed
async function runConfig(c, config) {
  const out = await runEvaluation(SAMPLE, { tests: [{ q: c.q, expect: c.expect }], k: config.k, size: config.size, overlap: config.overlap,
    strategies: [config.strategy], setups: [SETUPS[config.setup]] });
  const cell = out.cells[0], r = cell.results[0];
  return { config, rank: r.rank, top: r.top, chunks: cell.chunks, avgLen: cell.avgLen };
}

async function runCase(id) {
  const c = CASES.find(x => x.id === id);
  if (!c) throw new Error('Unknown case');
  return { ...meta(c), bad: await runConfig(c, c.bad), fix: await runConfig(c, c.fix) };
}

module.exports = { listCases: () => CASES.map(describe), runCase };
