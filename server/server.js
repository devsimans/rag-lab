// RAG Lab API. Pipeline: upload -> chunk -> embed -> store (index) -> search (retrieve + rank).
// Each endpoint is one pipeline stage; the heavy lifting lives in ./lib.
const express = require('express'), cors = require('cors'), multer = require('multer');
const pdfParse = require('pdf-parse/lib/pdf-parse.js');

const { norm, topK, pca2d } = require('./lib/math');
const { tokenize } = require('./lib/text');
const { chunkText } = require('./lib/chunking');
const { embedTexts, formatTrace } = require('./lib/embeddings');
const { createIndex } = require('./lib/indexes');
const { buildBM25 } = require('./lib/bm25');
const { firstStage, rerank } = require('./lib/ranking');

const app = express();
app.use(cors(), express.json({ limit: '10mb' }));
const upload = multer({ storage: multer.memoryStorage() }); // keep uploaded files in memory

// Pipeline state, kept in memory (single-user demo). Each stage overwrites what comes after it.
const state = {
  doc: null,       // { name, text }
  chunks: [],      // [{ id, start, end, text }]
  vecs: [],        // one vector per chunk, same order as `chunks`
  embedConfig: null, // embedder settings, reused to embed the search query
  indexes: {},     // built vector indexes by type: { flat, ivf, lsh }
  keywordSearch: null, // BM25 function
  pca: null,       // 2-D projector for the scatter plots
  points: [],      // [{ id, xy }] 2-D position of every chunk
};

// Wrap async handlers so any thrown error becomes a JSON { error } response the UI can display
const handle = fn => (req, res) => fn(req, res).catch(err => { console.error(err); res.status(400).json({ error: err.message }); });

// ---------------------------------------------------------------------------
// STEP 1: upload. Extract plain text from the file.
// ---------------------------------------------------------------------------
app.post('/api/upload', upload.single('file'), handle(async (req, res) => {
  const file = req.file;
  if (!file) throw new Error('No file received');

  const isPdf = /\.pdf$/i.test(file.originalname);
  const text = (isPdf ? (await pdfParse(file.buffer)).text : file.buffer.toString('utf8')).replace(/\r\n/g, '\n');
  if (!text.trim()) throw new Error('No readable text found in this file');

  // new document: forget everything computed from the previous one
  Object.assign(state, { doc: { name: file.originalname, text }, chunks: [], vecs: [], indexes: {} });
  res.json({ name: file.originalname, chars: text.length, words: text.split(/\s+/).length, text: text.slice(0, 20000) });
}));

// ---------------------------------------------------------------------------
// STEP 2: chunk. Split the text with the chosen strategy.
// ---------------------------------------------------------------------------
app.post('/api/chunk', handle(async (req, res) => {
  if (!state.doc) throw new Error('Upload a document first');

  const chunks = chunkText(state.doc.text, req.body);
  Object.assign(state, { chunks, vecs: [], indexes: {} }); // old embeddings/indexes no longer match

  const lengths = chunks.map(c => c.text.length);
  res.json({
    chunks,
    stats: { count: chunks.length, avg: Math.round(lengths.reduce((a, b) => a + b, 0) / lengths.length), min: Math.min(...lengths), max: Math.max(...lengths) },
  });
}));

// ---------------------------------------------------------------------------
// STEP 3: embed. One vector per chunk. Also prepares BM25 and the 2-D projection used for plots.
// ---------------------------------------------------------------------------
app.post('/api/embed', handle(async (req, res) => {
  if (!state.chunks.length) throw new Error('Chunk the document first');

  const started = Date.now();
  const { vecs, traces } = await embedTexts(state.chunks.map(c => c.text), req.body);

  state.vecs = vecs;
  state.embedConfig = req.body;
  state.indexes = {};
  state.keywordSearch = buildBM25(state.chunks);
  state.pca = pca2d(vecs);
  state.points = state.chunks.map((c, i) => ({ id: c.id, xy: state.pca.project(vecs[i]) }));

  res.json({
    dim: vecs[0].length,
    ms: Date.now() - started,
    items: state.chunks.map((chunk, i) => ({
      id: chunk.id,
      preview: vecs[i].slice(0, 64),                    // first dims, for the heat-strip
      norm: norm(vecs[i]),
      nonzero: vecs[i].filter(x => x).length,
      trace: traces ? formatTrace(traces[i], 8) : null, // word -> dimension mapping (hash embedders only)
    })),
  });
}));

// ---------------------------------------------------------------------------
// STEP 4: store. Put the vectors (plus payload) into the chosen index type.
// ---------------------------------------------------------------------------
app.post('/api/store', handle(async (req, res) => {
  if (!state.vecs.length) throw new Error('Embed the chunks first');
  const { type, params = {} } = req.body, started = Date.now();

  // a "record" = vector + payload (the original text and where it came from), like a row in a vector DB
  const records = state.chunks.map((chunk, i) => ({
    id: chunk.id, vec: state.vecs[i],
    payload: { text: chunk.text, start: chunk.start, end: chunk.end, source: state.doc.name },
  }));

  const index = createIndex(type, params);
  index.build(records);
  state.indexes[type] = index;

  // describe the structure for the UI and colour the scatter points by cluster/bucket
  const groups = index.groups(), groupOf = {};
  groups.forEach((g, j) => g.ids.forEach(id => groupOf[id] = j));

  const sample = records[0];
  res.json({
    type, count: records.length, dim: sample.vec.length, ms: Date.now() - started, groups,
    points: state.points.map(p => ({ ...p, g: groupOf[p.id] })),
    record: { // one stored record, shortened for display
      id: sample.id,
      vector: [...sample.vec.slice(0, 8).map(x => +x.toFixed(4)), `... ${sample.vec.length - 8} more`],
      payload: { ...sample.payload, text: sample.payload.text.slice(0, 80) + '...' },
    },
  });
}));

// ---------------------------------------------------------------------------
// STEP 5 + 6: search = retrieve candidates (stage 1), then re-rank (stage 2).
// ---------------------------------------------------------------------------

// Turn [{id, score}] into { id: { score, rank } } so lists can be looked up by chunk id
const toRankMap = hits => Object.fromEntries(hits.map((h, i) => [h.id, { score: h.score, rank: i + 1 }]));

// Explain a match: the dimensions where query and chunk multiply to the biggest contribution
// (cosine similarity for unit vectors is exactly the sum of these products)
const strongestDims = (queryVec, chunkVec, n = 6) =>
  queryVec.map((q, dim) => ({ dim, q, c: chunkVec[dim], product: q * chunkVec[dim] }))
          .sort((a, b) => Math.abs(b.product) - Math.abs(a.product)).slice(0, n);

app.post('/api/search', handle(async (req, res) => {
  const { query, store = 'flat', metric = 'cosine', mode = 'vector', fusion = 'rrf', alpha = 0.5,
          probe, ranker = 'none', lambda = 0.7, llmModel } = req.body;
  const k = +req.body.topK || 4;

  const index = state.indexes[store];
  if (!index) throw new Error(`Build the "${store}" index first (step 4)`);
  if (!query?.trim()) throw new Error('Type a query first');

  const started = Date.now();
  const getText = id => state.chunks[+id.slice(1)].text; // ids look like "c12"
  const getVec = id => state.vecs[+id.slice(1)];

  // 1. Embed the query with the SAME embedder used for the chunks
  const { vecs, traces } = await embedTexts([query], state.embedConfig);
  const queryVec = vecs[0];

  // 2. Ask the index for candidates. We fetch 3x more than needed so the re-ranker has room to reorder.
  const candidateCount = Math.min(state.chunks.length, Math.max(k * 3, 10));
  const vectorResult = index.search(queryVec, candidateCount, metric, probe);

  // 3. Ground truth: an exact brute-force search, to measure how much the (possibly approximate) index missed
  const exactTop = topK(state.chunks.map((c, i) => ({ id: c.id, vec: state.vecs[i] })), queryVec, k, metric).map(x => x.id);
  const recall = vectorResult.hits.slice(0, k).filter(h => exactTop.includes(h.id)).length / Math.min(k, state.chunks.length);

  // 4. Keyword (BM25) results, keeping only chunks that match at least one query word
  const keywordHits = state.keywordSearch(query).filter(h => h.score > 0).slice(0, candidateCount);

  // 5. Stage 1: choose / fuse the candidate lists
  const stage1 = firstStage({ vectorMap: toRankMap(vectorResult.hits), keywordMap: toRankMap(keywordHits), mode, fusion, alpha: +alpha });

  // 6. Stage 2: optional re-ranking, then keep the best k
  const queryTerms = [...new Set(tokenize(query))];
  const reranked = await rerank(ranker, stage1, { query, k, lambda: +lambda, llmModel, getText, getVec });
  const final = reranked.slice(0, k).map((row, i) => {
    const chunkWords = new Set(tokenize(getText(row.id)));
    return { ...row, newRank: i + 1, prevRank: row.rank, text: getText(row.id),
             sharedTerms: queryTerms.filter(t => chunkWords.has(t)),   // words to highlight in the UI
             topDims: strongestDims(queryVec, getVec(row.id)) };
  });

  res.json({
    query: { dim: queryVec.length, preview: queryVec.slice(0, 64), trace: traces ? formatTrace(traces[0], 12) : null },
    index: { type: store, examined: vectorResult.examined, total: state.chunks.length, probed: vectorResult.probed, querySignature: vectorResult.querySignature, recall },
    stage1: stage1.slice(0, candidateCount),
    final,
    qpoint: state.pca.project(queryVec), // where to draw the query star
    ms: Date.now() - started,
  });
}));

app.listen(3001, () => console.log('RAG Lab API on http://localhost:3001'));
