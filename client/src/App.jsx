import { useState, useEffect } from 'react';
import './styles.css';

// ---------- helpers ----------
const api = async (p, body, form) => {
  const r = await fetch('/api/' + p, form ? { method: 'POST', body: form } : { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) });
  const j = await r.json(); if (!r.ok) throw new Error(j.error); return j;
};
const sleep = ms => new Promise(r => setTimeout(r, ms));
const SAMPLE = `Solar Energy\n\nSolar panels convert sunlight into electricity using photovoltaic cells made of silicon. Efficiency of commercial panels is typically between 18 and 23 percent. Inverters then convert the direct current output into alternating current for the home grid.\n\nCoffee Brewing\n\nEspresso is brewed by forcing hot water at about nine bars of pressure through finely ground coffee. A pour-over uses gravity instead, and the ideal water temperature is just below boiling. Grind size controls extraction: too fine tastes bitter, too coarse tastes sour.\n\nVector Databases\n\nA vector database stores embeddings, which are lists of numbers that capture the meaning of text. Searching compares the query embedding with stored vectors using cosine similarity. Indexes such as HNSW and IVF trade a little accuracy for much faster search.\n\nRetrieval Augmented Generation\n\nRAG retrieves relevant chunks from a knowledge base and passes them to a language model as context. Good chunking keeps related sentences together. Re-ranking the retrieved chunks improves the quality of the final answer.\n\nMarathon Training\n\nMarathon runners build weekly mileage gradually and include one long run every week. Tapering reduces training volume in the final two weeks before the race. Carbohydrate loading and hydration matter on race day.`;
const QUERIES = ['how does espresso pressure work', 'how are embeddings compared', 'why re-rank retrieved chunks'];
const TABS = ['Upload', 'Chunk', 'Embed', 'Store', 'Retrieve', 'Rank'], ICONS = ['📄', '✂️', '🧬', '🗄️', '🔎', '🏆'];
const CAPTIONS = ['Drop in a document. The server extracts its text.', 'Chunking cuts the text into pieces small enough to embed.', 'Embedding turns every chunk into a vector: a fingerprint made of numbers.', 'The vector DB indexes those vectors so a search can skip most of them.', 'Retrieval embeds the question and matches it against the index.', 'Ranking reorders the candidates before they reach the LLM.'];
const WHY = ['Plain text is pulled from .txt, .md or .pdf files.', 'Pick how to split. Overlap repeats text at the edges so ideas are not cut in half.', 'Blue cells are positive numbers, red are negative. Similar chunks get similar patterns.', 'Flat checks everything. IVF and LSH group vectors and only visit nearby groups.', 'Cosine similarity compares the question vector with the stored ones.', 'MMR adds diversity, lexical checks word coverage, LLM asks a model to grade.'];
const CHUNKERS = ['recursive', 'fixed', 'sentence', 'paragraph', 'semantic'], EMBEDDERS = ['hash', 'hash2', 'ollama', 'openai'], STORES = ['flat', 'ivf', 'lsh'], RANKERS = ['none', 'mmr', 'lexical', 'llm'];
const PAL = ['#38bdf8', '#f472b6', '#4ade80', '#fbbf24', '#a78bfa', '#22d3ee', '#fb7185', '#a3e635'];

// ---------- small components ----------
const Sel = ({ l, v, set, opts }) => <label>{l}<select value={v} onChange={e => set(e.target.value)}>{opts.map(o => <option key={o}>{o}</option>)}</select></label>;
const Num = ({ l, v, set, min, max, step = 1 }) => <label>{l}: <b>{v}</b><input type="range" min={min} max={max} step={step} value={v} onChange={e => set(+e.target.value)} /></label>;
const Vec = ({ v }) => { const m = Math.max(...v.map(Math.abs)) || 1; return <div className="vec">{v.map((x, i) => <i key={i} style={{ animationDelay: i * 9 + 'ms', background: x >= 0 ? `rgba(56,189,248,${.15 + .85 * Math.abs(x) / m})` : `rgba(251,113,133,${.15 + .85 * Math.abs(x) / m})` }} />)}</div>; };
const Hl = ({ t, terms }) => { if (!terms?.length) return t; const re = new RegExp('(' + terms.join('|') + ')', 'gi'); return t.split(re).map((p, i) => i % 2 ? <mark key={i}>{p}</mark> : p); };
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

export default function App() {
  const [st, setSt] = useState(0), [busy, setBusy] = useState(false), [playing, setPlaying] = useState(false), [err, setErr] = useState('');
  const [doc, setDoc] = useState(null), [ch, setCh] = useState(null), [emb, setEmb] = useState(null), [stores, setStores] = useState({}), [res, setRes] = useState(null);
  const [cp, setCp] = useState({ strategy: 'recursive', size: 300, overlap: 30, percentile: 25 });
  const [ep, setEp] = useState({ embedder: 'hash', model: '', dim: 256 });
  const [sp, setSp] = useState({ type: 'ivf', nlist: 3, nbits: 4 });
  const [qp, setQp] = useState({ query: '', store: 'flat', metric: 'cosine', mode: 'vector', fusion: 'rrf', alpha: .5, topK: 4, probe: 1, ranker: 'none', lambda: .7, llmModel: 'llama3.2' });
  const q = (k, v) => setQp(o => ({ ...o, [k]: v }));
  const built = Object.keys(stores), ready = [true, !!doc, !!ch, !!emb, built.length > 0, built.length > 0];
  const clear = (from) => { if (from <= 1) setCh(null); if (from <= 2) setEmb(null); if (from <= 3) setStores({}); setRes(null); };
  const run = async fn => { setBusy(true); setErr(''); try { await fn(); } catch (e) { setErr(e.message); } setBusy(false); };

  const upload = f => run(async () => { const fd = new FormData(); fd.append('file', f); setDoc(await api('upload', null, fd)); clear(1); });
  const doChunk = () => run(async () => { setCh(await api('chunk', cp)); clear(2); });
  const doEmbed = () => run(async () => { setEmb(await api('embed', ep)); clear(3); });
  const doStore = () => run(async () => { const s = await api('store', { type: sp.type, params: { nlist: sp.nlist, nbits: sp.nbits } }); setStores(o => ({ ...o, [sp.type]: s })); q('store', sp.type); });
  const doSearch = () => run(async () => setRes(await api('search', qp)));

  // One-click demo for screen recording: runs the whole pipeline on the sample document.
  const play = async () => {
    setPlaying(true); setErr('');
    try {
      setDoc(null); clear(1); setSt(0); await sleep(1200);
      const fd = new FormData(); fd.append('file', new File([SAMPLE], 'sample.txt', { type: 'text/plain' })); setDoc(await api('upload', null, fd)); await sleep(2400);
      setSt(1); await sleep(500); setCh(await api('chunk', { strategy: 'recursive', size: 300, overlap: 30 })); await sleep(3000);
      setSt(2); await sleep(500); setEmb(await api('embed', { embedder: 'hash', dim: 256 })); await sleep(3000);
      setSt(3); await sleep(500); const s = await api('store', { type: 'ivf', params: { nlist: 3 } }); setStores({ ivf: s }); await sleep(3200);
      setSt(4); const query = QUERIES[0], p = { ...qp, query, store: 'ivf', mode: 'hybrid', ranker: 'lexical', topK: 4 };
      setQp({ ...p, query: '' }); for (let i = 1; i <= query.length; i++) { setQp({ ...p, query: query.slice(0, i) }); await sleep(45); }
      await sleep(400); setRes(await api('search', p)); await sleep(4000);
      setSt(5); await sleep(4500);
    } catch (e) { setErr(e.message); }
    setPlaying(false);
  };
  useEffect(() => { if (location.search.includes('play')) play(); }, []); // open http://localhost:5173/?play to auto-start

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
          <button className="btn" disabled={busy} onClick={doStore}>Build index</button></>}
        {st === 4 && <>{SearchBox}<Sel l="Index" v={qp.store} set={v => q('store', v)} opts={built} /><Sel l="Mode" v={qp.mode} set={v => q('mode', v)} opts={['vector', 'bm25', 'hybrid']} /><Sel l="Metric" v={qp.metric} set={v => q('metric', v)} opts={['cosine', 'dot', 'euclidean']} />
          {qp.store !== 'flat' && <Num l={qp.store === 'ivf' ? 'Clusters visited' : 'Hamming radius'} v={qp.probe} set={v => q('probe', v)} min={1} max={6} />}{RunSearch}</>}
        {st === 5 && <>{SearchBox}<Sel l="Re-ranker" v={qp.ranker} set={v => q('ranker', v)} opts={RANKERS} />{qp.ranker === 'mmr' && <Num l="Relevance ↔ diversity" v={qp.lambda} set={v => q('lambda', v)} min={0} max={1} step={.1} />}
          {qp.ranker === 'llm' && <label>Ollama model<input type="text" value={qp.llmModel} onChange={e => q('llmModel', e.target.value)} /></label>}{RunSearch}</>}
        {st < 5 && <button className="btn ghost" disabled={!ready[st + 1]} onClick={() => setSt(st + 1)}>Next →</button>}
      </aside>

      <section className="viz" key={st}>
        {st === 0 && (doc ? <div className="paper pop"><div className="tag">{doc.name} · {doc.chars.toLocaleString()} chars · {doc.words} words</div><div className="lines">{doc.text}</div></div> : <Empty>📄 Upload a document to begin</Empty>)}

        {st === 1 && (ch ? <><div className="stat pop"><b>{ch.stats.count}</b> chunks · avg {ch.stats.avg} chars</div><div className="pills">{ch.chunks.slice(0, 15).map((c, i) => <div className="pill pop" key={c.id} style={{ borderColor: PAL[i % 8], animationDelay: i * 90 + 'ms' }}><b style={{ color: PAL[i % 8] }}>{c.id}</b><small>{c.text.length} chars</small><p>{c.text}</p></div>)}</div></> : <Empty>✂️ Run chunking to split the text</Empty>)}

        {st === 2 && (emb ? <><div className="stat pop"><b>{emb.items.length}</b> vectors × <b>{emb.dim}</b> dimensions · {emb.ms} ms</div>
          {emb.items.slice(0, 8).map((it, i) => <div className="erow pop" key={it.id} style={{ animationDelay: i * 120 + 'ms' }}><b style={{ color: PAL[i % 8] }}>{it.id}</b><Vec v={it.preview} /><div className="chips">{it.trace?.slice(0, 3).map(t => <span key={t.gram}>{t.gram} → dim {t.dim}</span>)}</div></div>)}</> : <Empty>🧬 Run embedding to create vectors</Empty>)}

        {st === 3 && (curStore ? <div className="two"><div><div className="cap2">Chunks on a 2-D map ({curStore.type === 'flat' ? 'flat: no groups' : curStore.type === 'ivf' ? 'coloured by cluster' : 'coloured by bucket'})</div><Scatter pts={curStore.points} /></div>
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
      </section>
    </main>
    <footer className="cap"><span key={st}>{CAPTIONS[st]}</span></footer>
  </div>;
}
