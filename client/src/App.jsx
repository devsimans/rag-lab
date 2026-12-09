import { useState, useEffect, useMemo } from 'react';
import './styles.css';

// ---------- helpers ----------
const api = async (p, body, form) => {
  const r = await fetch('/api/' + p, form ? { method: 'POST', body: form } : { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) });
  const j = await r.json(); if (!r.ok) throw new Error(j.error); return j;
};
const sleep = ms => new Promise(r => setTimeout(r, ms));
const SAMPLE = `Solar Energy\n\nSolar panels convert sunlight into electricity using photovoltaic cells made of silicon. Efficiency of commercial panels is typically between 18 and 23 percent. Inverters then convert the direct current output into alternating current for the home grid.\n\nCoffee Brewing\n\nEspresso is brewed by forcing hot water at about nine bars of pressure through finely ground coffee. A pour-over uses gravity instead, and the ideal water temperature is just below boiling. Grind size controls extraction: too fine tastes bitter, too coarse tastes sour.\n\nVector Databases\n\nA vector database stores embeddings, which are lists of numbers that capture the meaning of text. Searching compares the query embedding with stored vectors using cosine similarity. Indexes such as HNSW and IVF trade a little accuracy for much faster search.\n\nRetrieval Augmented Generation\n\nRAG retrieves relevant chunks from a knowledge base and passes them to a language model as context. Good chunking keeps related sentences together. Re-ranking the retrieved chunks improves the quality of the final answer.\n\nMarathon Training\n\nMarathon runners build weekly mileage gradually and include one long run every week. Tapering reduces training volume in the final two weeks before the race. Carbohydrate loading and hydration matter on race day.`;
const QUERIES = ['how does espresso pressure work', 'how does cosine similarity work', 'why re-rank retrieved chunks'];
const TABS = ['Upload', 'Chunk', 'Embed', 'Store', 'Retrieve', 'Rank', 'Answer', 'Evaluate', 'HNSW', 'Real DB', 'Agent', 'Failures'], ICONS = ['📄', '✂️', '🧬', '🗄️', '🔎', '🏆', '💬', '📊', '🕸️', '🏛️', '🤖', '🧪'];
const CAPTIONS = ['Drop in a document. The server extracts its text.', 'Chunking cuts the text into pieces small enough to embed.', 'Embedding turns every chunk into a vector: a fingerprint made of numbers.', 'The vector DB indexes those vectors so a search can skip most of them.', 'Retrieval embeds the question and matches it against the index.', 'Ranking reorders the candidates before they reach the LLM.', 'The answer is written only from the retrieved sources, with citations you can check.', 'Stop guessing: score every chunking and retrieval choice on your own test questions.', 'HNSW: a search hops through a layered graph and compares only part of the data.', 'Same vectors, three engines: our code against a real vector database.', 'An agent plans, searches, judges its own evidence, and rewrites the query when it is not good enough.', 'Classic ways RAG fails, each shown broken and fixed.'];
const WHY = ['Plain text is pulled from .txt, .md or .pdf files.', 'Pick how to split. Overlap repeats text at the edges so ideas are not cut in half.', 'Blue cells are positive numbers, red are negative. Similar chunks get similar patterns.', 'Flat checks everything. IVF and LSH group vectors and only visit nearby groups.', 'Cosine similarity compares the question vector with the stored ones.', 'MMR adds diversity, lexical checks word coverage, LLM asks a model to grade.', 'Chunks that fit the token budget go into the prompt. [1] style citations point back to them.', 'Each test is a question plus a phrase the right chunk must contain. Green cells find it more often.', 'Yellow dots are the vectors the search actually compared. Taller nodes form the express-lane layers.', 'Qdrant runs separately (docker run -p 6333:6333 qdrant/qdrant). Recall counts ties as correct.', 'Rule-based by default so it runs offline. Pick ollama to let a local LLM judge and rewrite.', 'Pick a case. The broken and fixed runs use the same pipeline code as the rest of the app.'];
const CHUNKERS = ['recursive', 'fixed', 'sentence', 'paragraph', 'semantic'], EMBEDDERS = ['hash', 'hash2', 'ollama', 'openai'], STORES = ['flat', 'ivf', 'lsh', 'hnsw'], RANKERS = ['none', 'mmr', 'lexical', 'llm'];
const PAL = ['#38bdf8', '#f472b6', '#4ade80', '#fbbf24', '#a78bfa', '#22d3ee', '#fb7185', '#a3e635'];

// ---------- small components ----------
const Sel = ({ l, v, set, opts }) => <label>{l}<select value={v} onChange={e => set(e.target.value)}>{opts.map(o => <option key={o}>{o}</option>)}</select></label>;
const Num = ({ l, v, set, min, max, step = 1 }) => <label>{l}: <b>{v}</b><input type="range" min={min} max={max} step={step} value={v} onChange={e => set(+e.target.value)} /></label>;
const Vec = ({ v }) => { const m = Math.max(...v.map(Math.abs)) || 1; return <div className="vec">{v.map((x, i) => <i key={i} style={{ animationDelay: i * 9 + 'ms', background: x >= 0 ? `rgba(56,189,248,${.15 + .85 * Math.abs(x) / m})` : `rgba(251,113,133,${.15 + .85 * Math.abs(x) / m})` }} />)}</div>; };
const Hl = ({ t, terms }) => { if (!terms?.length) return t; const re = new RegExp('(' + terms.join('|') + ')', 'gi'); return t.split(re).map((p, i) => i % 2 ? <mark key={i}>{p}</mark> : p); };
const Cite = ({ t }) => t.split(/(\[\d+\])/).map((p, i) => /^\[\d+\]$/.test(p) ? <sup key={i} className="cite" style={{ background: PAL[(+p.slice(1, -1) - 1) % 8] }}>{p.slice(1, -1)}</sup> : p);
const EVAL_TESTS = `how does a solar panel make electricity | photovoltaic
what water pressure is used for espresso | nine bars
why does grind size matter | extraction
how are embeddings compared | cosine similarity
what do HNSW and IVF trade for speed | faster search
what does RAG pass to the language model | as context
when do marathon runners taper | two weeks
what improves the quality of the final answer | re-ranking`;
const STRATS = ['fixed', 'sentence', 'paragraph', 'recursive', 'semantic'];
const SETUPS = [{ id: 'bm25', label: 'BM25 keywords', embedder: null, mode: 'bm25' }, { id: 'hash', label: 'hash · vector', embedder: 'hash', mode: 'vector' }, { id: 'hash2', label: 'hash2 · vector', embedder: 'hash2', mode: 'vector' },
  { id: 'hash-h', label: 'hash · hybrid', embedder: 'hash', mode: 'hybrid' }, { id: 'ollama', label: 'ollama · vector', embedder: 'ollama', mode: 'vector' }, { id: 'ollama-h', label: 'ollama · hybrid', embedder: 'ollama', mode: 'hybrid' }];
const parseTests = text => text.split('\n').map(l => l.split('|')).filter(p => p.length >= 2 && p[0].trim() && p[1].trim()).map(p => ({ q: p[0].trim(), expect: p[1].trim() }));
const heatColor = r => `hsl(${Math.round(r * 150)},62%,${24 + r * 8}%)`; // red (0%) to green (100%)
const Chk = ({ l, on, set }) => <label className="chk"><input type="checkbox" checked={on} onChange={set} />{l}</label>;
const Empty = ({ children }) => <div className="empty">{children}</div>;

// 2-D map of the chunks. Stars/lines appear when a query is shown.
function Scatter({ pts, hits = [], q }) {
  const W = 520, H = 340, xs = [...pts.map(p => p.xy[0]), ...(q ? [q[0]] : [])], ys = [...pts.map(p => p.xy[1]), ...(q ? [q[1]] : [])];
  const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  const sx = x => 30 + (x - x0) / (x1 - x0 || 1) * (W - 60), sy = y => 30 + (y - y0) / (y1 - y0 || 1) * (H - 60);
  return <svg viewBox={`0 0 ${W} ${H}`} className="scatter">
    {q && hits.map((id, i) => { const p = pts.find(z => z.id === id); return p && <line key={id} className="beam" style={{ animationDelay: i * 250 + 'ms' }} x1={sx(q[0])} y1={sy(q[1])} x2={sx(p.xy[0])} y2={sy(p.xy[1])} />; })}
    {pts.map((p, n) => { const i = hits.indexOf(p.id); return <g key={p.id} className="dotg" style={{ animationDelay: n * 50 + 'ms' }}>
      <circle cx={sx(p.xy[0])} cy={sy(p.xy[1])} r={i >= 0 ? 12 : 7} fill={PAL[(p.g ?? 0) % 8]} className={i >= 0 ? 'hit' : ''} />
      <text x={sx(p.xy[0])} y={sy(p.xy[1]) + 4} textAnchor="middle" className="rk">{i >= 0 ? i + 1 : ''}</text>
      <text x={sx(p.xy[0]) + 10} y={sy(p.xy[1]) - 10} className="lbl">{p.id}</text></g>; })}
    {q && <text x={sx(q[0])} y={sy(q[1]) + 9} textAnchor="middle" className="star">★</text>}
  </svg>;
}

const LC = ['#2dd4bf', '#f472b6', '#fbbf24', '#a78bfa', '#fb7185']; // one colour per HNSW layer
const HN_QUERIES = ['grinder crema barista kettle', 'orbit rocket telescope galaxy', 'dough simmer garlic skillet'];
const BIG_QUERIES = ['grinder crema barista kettle', 'compiler cache latency socket'];
const AGENT_Q = ['what pressure does espresso use and how are embeddings compared', 'how does cosine similarity work and what is tapering'];
const typeInto = async (text, set) => { for (let i = 1; i <= text.length; i++) { set(text.slice(0, i)); await sleep(40); } };

// The HNSW graph: faint lines are links, bigger nodes are higher layers, yellow nodes were compared so far
function Graph({ hn, step }) {
  const W = 760, H = 470;
  const { pos, sx, sy, edgeEls } = useMemo(() => { // static part: positions and all graph links, built once per trace
    const xs = [...hn.points.map(p => p.xy[0]), hn.qpoint[0]], ys = [...hn.points.map(p => p.xy[1]), hn.qpoint[1]];
    const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
    const sx = x => 24 + (x - x0) / (x1 - x0 || 1) * (W - 48), sy = y => 24 + (y - y0) / (y1 - y0 || 1) * (H - 48);
    const pos = Object.fromEntries(hn.points.map(p => [p.id, [sx(p.xy[0]), sy(p.xy[1])]]));
    const edgeEls = Object.entries(hn.edges).flatMap(([l, es]) => es.map(([a, b], i) => <line key={l + '-' + i} x1={pos[a][0]} y1={pos[a][1]} x2={pos[b][0]} y2={pos[b][1]} stroke={LC[l]} strokeOpacity={+l === 0 ? .1 : .3} strokeWidth={+l === 0 ? 1 : 1.6} />));
    return { pos, sx, sy, edgeEls };
  }, [hn]);
  const seen = hn.steps.slice(0, step), visited = new Set([hn.entry, ...seen.map(s => s.to)]), done = step >= hn.steps.length;
  return <svg viewBox={`0 0 ${W} ${H}`} className="scatter">
    {edgeEls}
    {seen.map((s, i) => <line key={'s' + i} x1={pos[s.from][0]} y1={pos[s.from][1]} x2={pos[s.to][0]} y2={pos[s.to][1]} stroke={LC[s.layer]} strokeWidth={i === seen.length - 1 ? 3.5 : 2} opacity={i === seen.length - 1 ? 1 : .65} />)}
    {hn.points.map(p => { const lv = hn.levels[p.id], hit = done ? hn.hits.findIndex(h => h.id === p.id) : -1;
      return <g key={p.id}><circle cx={pos[p.id][0]} cy={pos[p.id][1]} r={4 + lv * 2.2} fill={visited.has(p.id) ? '#fbbf24' : '#34466b'} stroke={lv ? LC[lv] : 'none'} strokeWidth={lv ? 2 : 0} />
        {hit >= 0 && <><circle cx={pos[p.id][0]} cy={pos[p.id][1]} r="11" fill="#fff" stroke="#fbbf24" strokeWidth="3" /><text x={pos[p.id][0]} y={pos[p.id][1] + 4} textAnchor="middle" style={{ fill: '#04202a', font: '700 12px sans-serif' }}>{hit + 1}</text></>}</g>; })}
    <text x={sx(hn.qpoint[0])} y={sy(hn.qpoint[1]) + 9} textAnchor="middle" className="star">★</text>
  </svg>;
}

// One step of the agent loop
const AgentCard = ({ e }) => {
  const [icon, title] = { plan: ['🧭', 'Plan'], retrieve: ['🔎', 'Retrieve'], judge: ['⚖️', 'Judge'], rewrite: ['✏️', 'Rewrite the query'], answer: ['✅', 'Answer'] }[e.kind] || ['•', e.kind];
  return <div className={'acard pop ' + e.kind + (e.kind === 'judge' ? (e.enough ? ' ok' : ' warn') : '')}><div className="ai">{icon}</div><div>
    <b>{title}{e.kind === 'retrieve' ? ` · attempt ${e.attempt}` : ''}{e.kind === 'judge' ? (e.enough ? ' · good enough' : ' · not good enough') : ''}</b>
    {e.kind === 'plan' && <div className="chips">{e.subQuestions.map((s, i) => <span key={i}>{i + 1}. {s}</span>)}</div>}
    {e.kind === 'retrieve' && <><div className="mute">query: “{e.query}”</div>{e.hits.map(h => <div className="ahit" key={h.id}><b>{h.id}</b> {h.text.split('\n').pop()}</div>)}</>}
    {e.kind === 'judge' && <div>{e.note}</div>}
    {e.kind === 'rewrite' && <div>“{e.from}” → <b>“{e.to}”</b></div>}
    {e.kind === 'answer' && e.grounding.map((s, i) => <div className={'sent ' + (s.score >= .6 ? 'ok' : 'warn')} key={i}><Cite t={s.text} /><small>{Math.round(s.score * 100)}% of its words appear in the cited source</small></div>)}
  </div></div>;
};

export default function App() {
  const [st, setSt] = useState(0), [busy, setBusy] = useState(false), [playing, setPlaying] = useState(false), [err, setErr] = useState('');
  const [ev, setEv] = useState({ tests: EVAL_TESTS, k: 4, size: 170, strategies: STRATS, setups: ['bm25', 'hash', 'hash2', 'hash-h'] }), [evRes, setEvRes] = useState(null), [cellKey, setCellKey] = useState(null);
  const [hn, setHn] = useState(null), [hnStep, setHnStep] = useState(0), [hnP, setHnP] = useState({ query: HN_QUERIES[0], ef: 6 });
  const [cmp, setCmp] = useState(null), [cmpP, setCmpP] = useState({ query: BIG_QUERIES[0], k: 5, ef: 32 }), [qd, setQd] = useState(null);
  const [ag, setAg] = useState({ events: [] }), [agP, setAgP] = useState({ question: AGENT_Q[0], mode: 'rules', model: 'llama3.2'}), [fl, setFl] = useState({ cases: [], sel: null, res: null });
  const [ans, setAns] = useState(null), [ap, setAp] = useState({ mode: 'extractive', model: 'llama3.2', budget: 90 });
  const [doc, setDoc] = useState(null), [ch, setCh] = useState(null), [emb, setEmb] = useState(null), [stores, setStores] = useState({}), [res, setRes] = useState(null);
  const [cp, setCp] = useState({ strategy: 'recursive', size: 300, overlap: 30, percentile: 25 });
  const [ep, setEp] = useState({ embedder: 'hash', model: '', dim: 256 });
  const [sp, setSp] = useState({ type: 'ivf', nlist: 3, nbits: 4, M: 5 });
  const [qp, setQp] = useState({ query: '', store: 'flat', metric: 'cosine', mode: 'vector', fusion: 'rrf', alpha: .5, topK: 4, probe: 1, ranker: 'none', lambda: .7, llmModel: 'llama3.2' });
  const q = (k, v) => setQp(o => ({ ...o, [k]: v }));
  const built = Object.keys(stores), ready = [true, !!doc, !!ch, !!emb, built.length > 0, built.length > 0, !!res, !!doc, true, true, true, true];
  const clear = (from) => { if (from <= 1) setCh(null); if (from <= 2) setEmb(null); if (from <= 3) setStores({}); setRes(null); setAns(null); };
  const run = async fn => { setBusy(true); setErr(''); try { await fn(); } catch (e) { setErr(e.message); } setBusy(false); };

  const upload = f => run(async () => { const fd = new FormData(); fd.append('file', f); setDoc(await api('upload', null, fd)); clear(1); setEvRes(null); });
  const doChunk = () => run(async () => { setCh(await api('chunk', cp)); clear(2); });
  const doEmbed = () => run(async () => { setEmb(await api('embed', ep)); clear(3); });
  const doStore = () => run(async () => { const s = await api('store', { type: sp.type, params: { nlist: sp.nlist, nbits: sp.nbits, M: sp.M, efConstruction: 32 } }); setStores(o => ({ ...o, [sp.type]: s })); q('store', sp.type); });
  const doSearch = () => run(async () => { setRes(await api('search', qp)); setAns(null); });
  // Read the server-sent events from /api/answer and fold them into the `ans` state as they arrive
  const streamAnswer = async body => {
    setAns({ text: '', status: 'prompt' });
    const r = await fetch('/api/answer', { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) });
    const reader = r.body.getReader(), dec = new TextDecoder(); let buf = '';
    for (;;) {
      const { value, done } = await reader.read(); if (done) break;
      buf += dec.decode(value, { stream: true }); let i;
      while ((i = buf.indexOf('\n\n')) >= 0) {
        const ev = JSON.parse(buf.slice(6, i)); buf = buf.slice(i + 2);
        if (ev.type === 'error') throw new Error(ev.message);
        setAns(a => ev.type === 'prompt' ? { ...ev, text: '', status: 'writing' } : ev.type === 'token' ? { ...a, text: a.text + ev.t } : ev.type === 'grounding' ? { ...a, sentences: ev.sentences, status: 'done' } : a);
      }
    }
  };
  // Quickly run upload -> chunk -> embed -> store so a lab stage has data to work on
  const prepare = async (text, name, chunkParams, storeJobs) => {
    const fd = new FormData(); fd.append('file', new File([text], name, { type: 'text/plain' })); setDoc(await api('upload', null, fd));
    setCh(await api('chunk', chunkParams)); setEmb(await api('embed', { embedder: 'hash', dim: 256 })); setRes(null); setAns(null); setEvRes(null);
    const made = {}; for (const job of storeJobs) made[job.type] = await api('store', job); setStores(made);
  };
  const getText = async n => (await (await fetch('/api/sample' + (n ? '?big=' + n : ''))).json()).text;
  const loadHnswRaw = async () => { await prepare(await getText(300), 'synthetic.txt', { strategy: 'sentence', size: 90, overlap: 0 }, [{ type: 'hnsw', params: { M: 5, efConstruction: 32 } }]); setHn(null); };
  const traceRaw = async () => { setHn(await api('hnsw/trace', { query: hnP.query, ef: hnP.ef, k: 3 })); };
  const loadBigRaw = async () => { await prepare(await getText(1200), 'synthetic-1200.txt', { strategy: 'sentence', size: 90, overlap: 0 }, []); setCmp(null); };
  const compareRaw = async () => setCmp(await api('qdrant/compare', cmpP));
  const sse = async (path, body, onEvent, delay = 0) => { // read server-sent events, optionally pacing them so each step is readable
    const r = await fetch('/api/' + path, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) });
    const reader = r.body.getReader(), dec = new TextDecoder(); let buf = '';
    for (;;) {
      const { value, done } = await reader.read(); if (done) break;
      buf += dec.decode(value, { stream: true }); let i;
      while ((i = buf.indexOf('\n\n')) >= 0) { const ev = JSON.parse(buf.slice(6, i)); buf = buf.slice(i + 2); if (ev.kind === 'error') throw new Error(ev.message); onEvent(ev); if (delay) await sleep(delay); }
    }
  };
  const agentRaw = async (delay = 600) => {
    if (!emb) await prepare(SAMPLE, 'sample.txt', { strategy: 'recursive', size: 170, overlap: 20 }, []);
    setAg({ events: [] }); await sse('agent', agP, ev => setAg(a => ({ events: [...a.events, ev] })), delay);
  };
  const pickCaseRaw = async id => { const r = await api('failures/run', { id }); setFl(f => ({ ...f, sel: id, res: r })); };
  // replay the HNSW search one hop at a time
  useEffect(() => {
    if (!hn) return; setHnStep(0); const total = hn.steps.length, ms = Math.max(25, Math.min(90, 6500 / total)), start = performance.now();
    const id = setInterval(() => { const s = Math.min(total, Math.floor((performance.now() - start) / ms)); setHnStep(s); if (s >= total) clearInterval(id); }, 40); return () => clearInterval(id);
  }, [hn]);
  useEffect(() => { if (st === 9) fetch('/api/qdrant/status').then(async r => { const j = await r.json(); setQd(r.ok ? { ok: true, text: 'Qdrant ' + j.version + ' connected' } : { ok: false, text: j.error }); }); }, [st]);
  useEffect(() => { if (st === 10) document.querySelector('.viz')?.scrollTo({ top: 99999, behavior: 'smooth' }); }, [ag.events.length, st]); // keep the newest agent step in view
  useEffect(() => { fetch('/api/failures').then(r => r.json()).then(j => setFl(f => ({ ...f, cases: j.cases }))); }, []);
  const evalBody = (e = ev) => ({ tests: parseTests(e.tests), k: e.k, size: e.size, overlap: 20, strategies: e.strategies, setups: SETUPS.filter(s => e.setups.includes(s.id)) });
  const doEval = () => run(async () => { setEvRes(await api('eval', evalBody())); setCellKey(null); });
  const doAnswer = () => run(() => streamAnswer({ question: qp.query, ids: res.final.map(f => f.id), ...ap }));

  // One-click demo for screen recording: runs the whole pipeline on the sample document.
  const play = async () => {
    setPlaying(true); setErr('');
    try {
      setDoc(null); clear(1); setEvRes(null); setCellKey(null); setSt(0); await sleep(1200);
      const fd = new FormData(); fd.append('file', new File([SAMPLE], 'sample.txt', { type: 'text/plain' })); setDoc(await api('upload', null, fd)); await sleep(2400);
      setSt(1); await sleep(500); setCh(await api('chunk', { strategy: 'recursive', size: 170, overlap: 20 })); await sleep(3000);
      setSt(2); await sleep(500); setEmb(await api('embed', { embedder: 'hash', dim: 256 })); await sleep(3000);
      setSt(3); await sleep(500); const s = await api('store', { type: 'ivf', params: { nlist: 3 } }); setStores({ ivf: s }); await sleep(3200);
      setSt(4); const query = QUERIES[1], p = { ...qp, query, store: 'ivf', mode: 'hybrid', ranker: 'lexical', topK: 4, probe: 2 };
      setQp({ ...p, query: '' }); for (let i = 1; i <= query.length; i++) { setQp({ ...p, query: query.slice(0, i) }); await sleep(45); }
      await sleep(400); const found = await api('search', p); setRes(found); await sleep(4000);
      setSt(5); await sleep(4200);
      setSt(6); await sleep(700); await streamAnswer({ question: query, ids: found.final.map(f => f.id), mode: 'extractive', budget: 90 }); await sleep(5500);
      setSt(7); await sleep(700); setEvRes(await api('eval', evalBody())); await sleep(8000);
    } catch (e) { setErr(e.message); }
    setPlaying(false);
  };
  // One-lab demos for recording: ?play=hnsw | realdb | agent | failures
  const playLab = async name => {
    setPlaying(true); setErr('');
    try {
      if (name === 'hnsw') { setSt(8); await sleep(900); await loadHnswRaw(); await sleep(900);
        const query = HN_QUERIES[0]; await typeInto(query, v => setHnP(p => ({ ...p, query: v }))); await sleep(500);
        setHn(await api('hnsw/trace', { query, ef: 6, k: 3 })); await sleep(10500); }
      if (name === 'realdb') { setSt(9); await sleep(900); await loadBigRaw(); await sleep(600);
        const query = BIG_QUERIES[0]; await typeInto(query, v => setCmpP(p => ({ ...p, query: v }))); await sleep(500);
        setCmp(await api('qdrant/compare', { ...cmpP, query })); await sleep(8000); }
      if (name === 'agent') { setSt(10); await sleep(900); await prepare(SAMPLE, 'sample.txt', { strategy: 'recursive', size: 170, overlap: 20 }, []);
        await typeInto(AGENT_Q[0], v => setAgP(p => ({ ...p, question: v }))); await sleep(500);
        setAg({ events: [] }); await sse('agent', { ...agP, question: AGENT_Q[0] }, ev => setAg(a => ({ events: [...a.events, ev] })), 900); await sleep(5000); }
      if (name === 'failures') { setSt(11); await sleep(1200); const { cases } = await (await fetch('/api/failures')).json(); for (const cs of cases) { await pickCaseRaw(cs.id); await sleep(6500); } }
    } catch (e) { setErr(e.message); }
    setPlaying(false);
  };
  useEffect(() => { const m = location.search.match(/play=?(\w*)/); if (m) m[1] ? playLab(m[1]) : play(); }, []); // open /?play (core demo) or /?play=hnsw

  const SearchBox = <>
    <input type="text" placeholder="Ask about the document…" value={qp.query} onChange={e => q('query', e.target.value)} onKeyDown={e => e.key === 'Enter' && doSearch()} />
    <div className="chips">{QUERIES.map(x => <span key={x} onClick={() => q('query', x)}>{x}</span>)}</div>
  </>;
  const RunSearch = <button className="btn" disabled={busy || !qp.query.trim()} onClick={doSearch}>{busy ? 'Working…' : 'Search'}</button>;
  const curStore = stores[sp.type] || stores[built.at(-1)], resStore = res && stores[res.index.type];

  return <div className={'app' + (playing ? ' playing' : '')}>
    <header>
      <div className="brand">RAG<b>Lab</b></div>
      <div className="rail">{TABS.map((t, i) => <button key={t} className={'node' + (st === i ? ' on' : '') + (ready[i] && i < st ? ' done' : '')} disabled={!ready[i] || playing} onClick={() => setSt(i)}><span className="dot">{ICONS[i]}</span><em>{t}</em></button>)}</div>
      <button className="play" disabled={playing || busy} onClick={play}>{playing ? 'Playing…' : '▶ Play demo'}</button>
    </header>

    <main className="stage">
      <aside className="ctl">
        <h3>{ICONS[st]} {TABS[st]}</h3><p className="why">{WHY[st]}</p>
        {err && <div className="err">{err}</div>}
        {st === 0 && <><label className="file">Choose a file (.txt .md .pdf)<input type="file" accept=".txt,.md,.pdf,.csv,.json" onChange={e => e.target.files[0] && upload(e.target.files[0])} /></label>
          <button className="btn" disabled={busy} onClick={() => upload(new File([SAMPLE], 'sample.txt', { type: 'text/plain' }))}>Use sample document</button></>}
        {st === 1 && <><Sel l="Strategy" v={cp.strategy} set={v => setCp({ ...cp, strategy: v })} opts={CHUNKERS} /><Num l="Max size" v={cp.size} set={v => setCp({ ...cp, size: v })} min={100} max={1200} step={50} />
          {cp.strategy === 'semantic' ? <Num l="Split at lowest %" v={cp.percentile} set={v => setCp({ ...cp, percentile: v })} min={5} max={60} step={5} /> : <Num l="Overlap" v={cp.overlap} set={v => setCp({ ...cp, overlap: v })} min={0} max={150} step={10} />}
          <button className="btn" disabled={busy} onClick={doChunk}>Run chunking</button></>}
        {st === 2 && <><Sel l="Embedding" v={ep.embedder} set={v => setEp({ ...ep, embedder: v, model: '' })} opts={EMBEDDERS} />
          {ep.embedder.startsWith('hash') ? <Num l="Dimensions" v={ep.dim} set={v => setEp({ ...ep, dim: v })} min={32} max={1024} step={32} /> : <label>Model<input type="text" value={ep.model} placeholder="default" onChange={e => setEp({ ...ep, model: e.target.value })} /></label>}
          <button className="btn" disabled={busy} onClick={doEmbed}>{busy ? 'Embedding…' : 'Run embedding'}</button></>}
        {st === 3 && <><Sel l="Index type" v={sp.type} set={v => setSp({ ...sp, type: v })} opts={STORES} />
          {sp.type === 'ivf' && <Num l="Clusters" v={sp.nlist} set={v => setSp({ ...sp, nlist: v })} min={2} max={8} />}{sp.type === 'lsh' && <Num l="Hyperplanes" v={sp.nbits} set={v => setSp({ ...sp, nbits: v })} min={2} max={8} />}
          {sp.type === 'hnsw' && <Num l="Links per node (M)" v={sp.M} set={v => setSp({ ...sp, M: v })} min={2} max={12} />}
          <button className="btn" disabled={busy} onClick={doStore}>Build index</button></>}
        {st === 4 && <>{SearchBox}<Sel l="Index" v={qp.store} set={v => q('store', v)} opts={built} /><Sel l="Mode" v={qp.mode} set={v => q('mode', v)} opts={['vector', 'bm25', 'hybrid']} /><Sel l="Metric" v={qp.metric} set={v => q('metric', v)} opts={['cosine', 'dot', 'euclidean']} />
          {qp.store !== 'flat' && <Num l={{ ivf: 'Clusters visited', lsh: 'Hamming radius', hnsw: 'Search width (ef)' }[qp.store]} v={qp.probe} set={v => q('probe', v)} min={1} max={qp.store === 'hnsw' ? 32 : 6} />}{RunSearch}</>}
        {st === 5 && <>{SearchBox}<Sel l="Re-ranker" v={qp.ranker} set={v => q('ranker', v)} opts={RANKERS} />{qp.ranker === 'mmr' && <Num l="Relevance ↔ diversity" v={qp.lambda} set={v => q('lambda', v)} min={0} max={1} step={.1} />}
          {qp.ranker === 'llm' && <label>Ollama model<input type="text" value={qp.llmModel} onChange={e => q('llmModel', e.target.value)} /></label>}{RunSearch}</>}
        {st === 6 && <><Sel l="Writer" v={ap.mode} set={v => setAp({ ...ap, mode: v })} opts={['extractive', 'ollama']} />
          {ap.mode === 'ollama' && <label>Model<input type="text" value={ap.model} onChange={e => setAp({ ...ap, model: e.target.value })} /></label>}
          <Num l="Token budget for sources" v={ap.budget} set={v => setAp({ ...ap, budget: v })} min={40} max={600} step={10} />
          <p className="why">Extractive picks the best source sentences and works offline. Ollama lets a local LLM write the answer.</p>
          <button className="btn" disabled={busy || !res} onClick={doAnswer}>{busy ? 'Writing…' : 'Generate answer'}</button></>}
        {st === 7 && <><label>Test cases: question | expected phrase<textarea rows={7} value={ev.tests} onChange={e => setEv({ ...ev, tests: e.target.value })} /></label>
          <Num l="Top K" v={ev.k} set={v => setEv({ ...ev, k: v })} min={1} max={8} /><Num l="Chunk size" v={ev.size} set={v => setEv({ ...ev, size: v })} min={100} max={600} step={10} />
          <div className="chks">{SETUPS.map(s => <Chk key={s.id} l={s.label} on={ev.setups.includes(s.id)} set={() => setEv({ ...ev, setups: ev.setups.includes(s.id) ? ev.setups.filter(x => x !== s.id) : [...ev.setups, s.id] })} />)}</div>
          <button className="btn" disabled={busy || !doc} onClick={doEval}>{busy ? 'Running…' : 'Run evaluation'}</button></>}
        {st === 8 && <><button className="btn alt" disabled={busy} onClick={() => run(loadHnswRaw)}>Load demo corpus + build graph</button>
          <input type="text" value={hnP.query} onChange={e => setHnP({ ...hnP, query: e.target.value })} /><div className="chips">{HN_QUERIES.map(x => <span key={x} onClick={() => setHnP({ ...hnP, query: x })}>{x}</span>)}</div>
          <Num l="Search width (ef)" v={hnP.ef} set={v => setHnP({ ...hnP, ef: v })} min={2} max={32} />
          <button className="btn" disabled={busy || !stores.hnsw || !hnP.query.trim()} onClick={() => run(traceRaw)}>{hn ? 'Trace again' : 'Trace search'}</button></>}
        {st === 9 && <><div className={'conn ' + (qd?.ok ? 'ok' : 'bad')}>{qd ? qd.text : 'Checking Qdrant…'}</div>
          <button className="btn alt" disabled={busy} onClick={() => run(loadBigRaw)}>Load 1,200-chunk corpus</button>
          <input type="text" value={cmpP.query} onChange={e => setCmpP({ ...cmpP, query: e.target.value })} /><div className="chips">{BIG_QUERIES.map(x => <span key={x} onClick={() => setCmpP({ ...cmpP, query: x })}>{x}</span>)}</div>
          <Num l="Top K" v={cmpP.k} set={v => setCmpP({ ...cmpP, k: v })} min={1} max={10} /><Num l="Search width (ef)" v={cmpP.ef} set={v => setCmpP({ ...cmpP, ef: v })} min={4} max={64} step={4} />
          <button className="btn" disabled={busy || !emb || !qd?.ok} onClick={() => run(compareRaw)}>{busy ? 'Comparing…' : 'Compare engines'}</button></>}
        {st === 10 && <><label>Question<textarea rows={4} value={agP.question} onChange={e => setAgP({ ...agP, question: e.target.value })} /></label>
          <div className="chips">{AGENT_Q.map(x => <span key={x} onClick={() => setAgP({ ...agP, question: x })}>{x}</span>)}</div>
          <Sel l="Brain" v={agP.mode} set={v => setAgP({ ...agP, mode: v })} opts={['rules', 'ollama']} />
          {agP.mode === 'ollama' && <label>Model<input type="text" value={agP.model} onChange={e => setAgP({ ...agP, model: e.target.value })} /></label>}
          <button className="btn" disabled={busy || !agP.question.trim()} onClick={() => run(() => agentRaw(450))}>{busy ? 'Thinking…' : emb ? 'Run agent' : 'Load sample + run agent'}</button></>}
        {st === 11 && <>{fl.cases.map(cs => <button key={cs.id} className={'case' + (fl.sel === cs.id ? ' on' : '')} disabled={busy} onClick={() => run(() => pickCaseRaw(cs.id))}><b>{cs.title}</b><small>{cs.stage}</small></button>)}</>}
        {st < 11 && <button className="btn ghost" disabled={!ready[st + 1]} onClick={() => setSt(st + 1)}>Next →</button>}
      </aside>

      <section className="viz" key={st}>
        {st === 0 && (doc ? <div className="paper pop"><div className="tag">{doc.name} · {doc.chars.toLocaleString()} chars · {doc.words} words</div><div className="lines">{doc.text}</div></div> : <Empty>📄 Upload a document to begin</Empty>)}

        {st === 1 && (ch ? <><div className="stat pop"><b>{ch.stats.count}</b> chunks · avg {ch.stats.avg} chars</div><div className="pills">{ch.chunks.slice(0, 15).map((c, i) => <div className="pill pop" key={c.id} style={{ borderColor: PAL[i % 8], animationDelay: i * 90 + 'ms' }}><b style={{ color: PAL[i % 8] }}>{c.id}</b><small>{c.text.length} chars</small><p>{c.text}</p></div>)}</div></> : <Empty>✂️ Run chunking to split the text</Empty>)}

        {st === 2 && (emb ? <><div className="stat pop"><b>{emb.items.length}</b> vectors × <b>{emb.dim}</b> dimensions · {emb.ms} ms</div>
          {emb.items.slice(0, 8).map((it, i) => <div className="erow pop" key={it.id} style={{ animationDelay: i * 120 + 'ms' }}><b style={{ color: PAL[i % 8] }}>{it.id}</b><Vec v={it.preview} /><div className="chips">{it.trace?.slice(0, 3).map(t => <span key={t.gram}>{t.gram} → dim {t.dim}</span>)}</div></div>)}</> : <Empty>🧬 Run embedding to create vectors</Empty>)}

        {st === 3 && (curStore ? <div className="two"><div><div className="cap2">Chunks on a 2-D map ({curStore.type === 'flat' ? 'flat: no groups' : curStore.type === 'ivf' ? 'coloured by cluster' : curStore.type === 'hnsw' ? 'coloured by top layer' : 'coloured by bucket'})</div><Scatter pts={curStore.points} /></div>
          <div><div className="stat pop"><b>{curStore.count}</b> records indexed in {curStore.ms} ms</div>{curStore.groups.map((g, j) => <div className="grp pop" key={j} style={{ borderColor: PAL[j % 8], animationDelay: j * 120 + 'ms' }}><b style={{ color: PAL[j % 8] }}>{g.label}</b> {g.ids.length} vectors<div className="chips">{g.ids.map(id => <span key={id}>{id}</span>)}</div></div>)}</div></div> : <Empty>🗄️ Build an index to store the vectors</Empty>)}

        {st === 4 && (res && resStore ? <div className="two"><div><div className="cap2">★ is the question. Numbered dots are the best matches.</div><Scatter pts={resStore.points} hits={res.final.map(f => f.id)} q={res.qpoint} /></div>
          <div><div className="big pop">{res.index.examined}<small> of {res.index.total} vectors compared</small></div><div className="stat pop">Recall vs exact search: <b>{Math.round(res.index.recall * 100)}%</b></div>
            {res.index.probed.slice(0, 3).map(p => <div className="grp pop" key={p.label}><b>{p.label}</b> · {p.note}</div>)}
            <div className="cap2" style={{ marginTop: 14 }}>Candidate scores</div>
            {res.stage1.slice(0, 5).map((x, i) => <div className="brow" key={x.id}><b>{x.id}</b><div className="bar" style={{ width: Math.max(4, x.score / res.stage1[0].score * 100) + '%', animationDelay: i * 120 + 'ms' }} /><small>{x.score.toFixed(3)}</small></div>)}</div></div> : <Empty>🔎 Ask a question to search the index</Empty>)}

        {st === 5 && (res ? <><div className="stat pop">Re-ranker: <b>{qp.ranker}</b> · first-stage rank → final rank</div>
          {res.final.map((f, i) => { const d = f.prevRank - f.newRank; return <div className="rrow pop" key={f.id} style={{ animationDelay: i * 200 + 'ms' }}>
            <div className="rk2">#{f.newRank}</div><div className={'mv ' + (d > 0 ? 'up' : d < 0 ? 'down' : '')}>{d > 0 ? '▲' + d : d < 0 ? '▼' + -d : '–'}</div>
            <div><b>{f.id}</b> <small>score {f.score.toFixed(3)}</small><p><Hl t={f.text} terms={f.sharedTerms} /></p></div></div>; })}</> : <Empty>🏆 Run a search to see the ranking</Empty>)}
        {st === 6 && (ans?.sources ? <div className="two"><div><div className="cap2">Prompt sent to the model · {ans.tokens} of {ans.budget} token budget used</div>
          <div className="budget">{ans.sources.map(s => <div key={s.n} style={{ flex: s.tokens, background: PAL[(s.n - 1) % 8] }}>[{s.n}]</div>)}<div className="free" style={{ flex: Math.max(0, ans.budget - ans.tokens) }} /></div>
          {ans.sources.map(s => <div className="src pop" key={s.n} style={{ borderColor: PAL[(s.n - 1) % 8], animationDelay: s.n * 150 + 'ms' }}><b style={{ color: PAL[(s.n - 1) % 8] }}>[{s.n}] {s.id}</b><small>{s.tokens} tokens</small><p>{s.text}</p></div>)}
          {ans.dropped.map(id => <div className="src drop pop" key={id}>✂ {id} left out: over the token budget</div>)}
          <div className="rule">Prompt rule: answer ONLY from the sources, cite like [1], otherwise say you do not know.</div></div>
          <div><div className="cap2">Answer {ans.status === 'writing' ? '(writing…)' : '(each sentence checked against its source)'}</div>
            {ans.sentences ? ans.sentences.map((s, i) => <div className={'sent pop ' + (s.score >= .6 ? 'ok' : 'warn')} key={i} style={{ animationDelay: i * 250 + 'ms' }}><Cite t={s.text} /><small>{s.score >= .6 ? '✓ grounded' : '⚠ check this'} · {Math.round(s.score * 100)}% of its words appear in the {s.cited ? 'cited source' : 'sources'}</small></div>)
              : <div className="atext"><Cite t={ans.text} /><span className="cursor" /></div>}</div></div> : <Empty>💬 Generate an answer from the retrieved chunks</Empty>)}
        {st === 7 && (evRes ? (() => {
          const cols = SETUPS.filter(s => ev.setups.includes(s.id)), rows = [...new Set(evRes.cells.map(x => x.strategy))];
          const best = [...evRes.cells].sort((a, b) => b.recall - a.recall || b.mrr - a.mrr)[0], worst = [...evRes.cells].sort((a, b) => a.recall - b.recall || a.mrr - b.mrr)[0];
          const lo = Math.min(...evRes.cells.map(x => x.recall)), hi = Math.max(...evRes.cells.map(x => x.recall)), rel = v => hi > lo ? (v - lo) / (hi - lo) : .7; // stretch colours across the observed range
          const sel = evRes.cells.find(x => x.strategy + '|' + x.setup === cellKey) || best, lbl = id => SETUPS.find(s => s.id === id)?.label;
          return <><div className="stat pop">Best: <b>{best.strategy} + {lbl(best.setup)}</b> finds the answer in <b>{Math.round(best.recall * 100)}%</b> of {evRes.tests} questions (top {evRes.k}). Worst: {worst.strategy} + {lbl(worst.setup)} at {Math.round(worst.recall * 100)}%.</div>
            <div className="two"><div><table className="heat"><thead><tr><th />{cols.map(s => <th key={s.id}>{s.label}</th>)}</tr></thead><tbody>
              {rows.map((r, ri) => <tr key={r}><th>{r}</th>{cols.map((s, ci) => { const x = evRes.cells.find(z => z.strategy === r && z.setup === s.id); return <td key={s.id} className={'hc pop' + (x === best ? ' best' : '') + (x === sel ? ' sel' : '')} style={{ background: heatColor(rel(x.recall)), animationDelay: (ri * cols.length + ci) * 60 + 'ms' }} onClick={() => setCellKey(r + '|' + s.id)}><b>{Math.round(x.recall * 100)}%</b><small>MRR {x.mrr.toFixed(2)}</small><small>{x.avgLen} chars/chunk</small></td>; })}</tr>)}</tbody></table></div>
            <div><div className="cap2">Click a cell. <b>{sel.strategy} + {lbl(sel.setup)}</b>: {sel.chunks} chunks, average {sel.avgLen} chars</div>
            <div className="dets">{sel.results.map((x, i) => <div className={'drow ' + (x.rank ? 'ok' : 'bad')} key={i}><b>{x.rank ? '✓ #' + x.rank : '✗ miss'}</b><span>{x.q}</span><small>needs “{x.expect}”</small></div>)}</div></div></div></>;
        })() : <Empty>📊 Run the evaluation to compare every strategy</Empty>)}
        {st === 8 && (hn ? (() => {
          const seen = hn.steps.slice(0, hnStep), visited = new Set([hn.entry, ...seen.map(s => s.to)]), done = hnStep >= hn.steps.length, cur = seen.at(-1)?.layer ?? Math.max(...Object.keys(hn.edges).map(Number));
          return <div className="gwrap"><div><Graph hn={hn} step={hnStep} /><div className="legend">{Object.keys(hn.edges).map(Number).sort((a, b) => b - a).map(l => <span key={l} style={{ borderColor: LC[l] }} className={cur === l && !done ? 'on' : ''}>layer {l}</span>)}<span className="mute">entry: {hn.entry}</span></div></div>
            <div><div className="big">{visited.size}<small> of {hn.total} vectors compared</small></div>
              <div className="stat">{done ? 'Done: ' : 'Hopping on layer ' + cur + '…  '}<b>{Math.round(visited.size / hn.total * 100)}%</b> of the data touched</div>
              {done && <>{hn.hits.map((h, i) => <div className="brow pop" key={h.id} style={{ animationDelay: i * 150 + 'ms' }}><b>#{i + 1}</b><div className="bar" style={{ width: Math.max(4, h.score * 100) + '%' }} /><small>{h.id} · {h.score.toFixed(2)}</small></div>)}
                <div className="cap2" style={{ marginTop: 12 }}>Work done on each layer</div>{hn.probed.map(p => <div className="grp pop" key={p.label}><b>{p.label}</b> · {p.size} visited<div className="mute">{p.note}</div></div>)}</>}</div></div>;
        })() : <Empty>🕸️ Load the demo corpus, then trace a search</Empty>)}

        {st === 9 && (cmp ? (() => { const mx = Math.max(...cmp.engines.map(e => e.ms));
          return <><div className="stat pop"><b>{cmp.total}</b> vectors · {cmp.dim} dimensions · same query, same vectors, three engines</div>
            <div className="cmpgrid">{cmp.engines.map((e, i) => <div className="eng pop" key={e.name} style={{ animationDelay: i * 200 + 'ms' }}><h4>{e.name}</h4><div className="big">{e.ms.toFixed(2)}<small> ms per query</small></div><div className="bar" style={{ width: Math.max(6, e.ms / mx * 100) + '%' }} />
              <div className="stat">Recall vs exact: <b>{Math.round(e.recall * 100)}%</b></div>{e.hits.map((h, j) => <div className="hitrow" key={h.id}><span>#{j + 1} {h.id}</span><small>{h.score.toFixed(3)}</small></div>)}</div>)}</div>
            <p className="note">At this size the in-process engines are faster because they skip the network hop. A real database earns its place with persistence, filtering, updates, replication and scale. A hit counts as correct if its score ties the exact k-th best, since many chunks tie exactly.</p></>; })()
          : <Empty>🏛️ Start Qdrant with <code>docker run -p 6333:6333 qdrant/qdrant</code>, load the corpus, then compare</Empty>)}

        {st === 10 && (ag.events.length ? <div className="tl">{ag.events.map((e, i) => <AgentCard key={i} e={e} />)}</div> : <Empty>🤖 Ask a question and watch the agent work</Empty>)}

        {st === 11 && (fl.res ? <div className="fcase"><h3>{fl.res.title}</h3><div className="mute">Question: “{fl.res.q}” · the top results must contain “{fl.res.expect}”</div>
          <div className="two">{[['Broken', 'bad'], ['Fixed', 'fix']].map(([t, k]) => { const r = fl.res[k]; return <div className={'fcol pop ' + (r.rank ? 'ok' : 'bad')} key={k}><h4>{t}</h4>
            <div className="chips">{[r.config.strategy, r.config.size + ' chars', 'overlap ' + r.config.overlap, r.config.setup, 'top ' + r.config.k].map(x => <span key={x}>{x}</span>)}</div>
            <div className="verdict">{r.rank ? '✓ found at rank ' + r.rank : '✗ not in the top ' + r.config.k}</div><small>{r.chunks} chunks, average {r.avgLen} chars</small><p className="topc">Best match: {r.top}…</p></div>; })}</div>
          <div className="why"><b>Why it fails:</b> {fl.res.why}</div><div className="why lesson"><b>Lesson:</b> {fl.res.lesson}</div></div> : <Empty>🧪 Pick a failure case on the left</Empty>)}
      </section>
    </main>
    <footer className="cap"><span key={st}>{CAPTIONS[st]}</span></footer>
  </div>;
}
