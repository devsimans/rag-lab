// Three vector indexes. A real vector DB (Qdrant, pgvector, Chroma...) exposes the same three ideas:
//   build(items)                      -> organise the vectors
//   search(query, k, metric, probe)   -> return { hits, examined, probed }
//   groups()                          -> describe the structure so the UI can draw it
// `items` look like { id, vec, payload }.
const { dot, mean, unit, similarity, topK, seededRandom } = require('./math');

// FLAT: no structure. Compare the query with every vector. Always exact, but slow for big data.
class FlatIndex {
  build(items) { this.items = items; }
  search(query, k, metric) {
    return { hits: topK(this.items, query, k, metric), examined: this.items.length, probed: [] };
  }
  groups() {
    return [{ label: 'all vectors', note: 'no structure: every query scans everything', ids: this.items.map(x => x.id) }];
  }
}

// IVF (inverted file): group similar vectors with k-means, then at query time only look inside
// the few clusters whose centre is closest to the query. Faster, but can miss neighbours in other clusters.
class IVFIndex {
  constructor(params) { this.params = params; }

  build(items) {
    const n = items.length, k = Math.max(1, Math.min(+this.params.nlist || 4, n));
    // start with k evenly spaced vectors as the initial cluster centres
    let centroids = Array.from({ length: k }, (_, i) => items[Math.floor(i * n / k)].vec.slice());
    let assignment = [];

    for (let round = 0; round < 10; round++) {
      // assign every vector to its nearest centre...
      assignment = items.map(x => {
        const sims = centroids.map(c => similarity(x.vec, c, 'cosine'));
        return sims.indexOf(Math.max(...sims));
      });
      // ...then move each centre to the average of its members
      centroids = centroids.map((c, j) => {
        const members = items.filter((_, i) => assignment[i] === j);
        return members.length ? unit(mean(members.map(x => x.vec))) : c;
      });
    }
    this.centroids = centroids;
    this.lists = centroids.map(() => []);                       // the "inverted lists": cluster -> members
    items.forEach((x, i) => this.lists[assignment[i]].push(x));
  }

  search(query, k, metric, nprobe = 1) {
    const nearest = this.centroids
      .map((c, j) => ({ j, sim: similarity(query, c, 'cosine') }))  // how close is each cluster centre?
      .sort((a, b) => b.sim - a.sim)
      .slice(0, Math.max(1, +nprobe));                              // visit only the closest `nprobe` clusters
    const candidates = nearest.flatMap(c => this.lists[c.j]);
    return {
      hits: topK(candidates, query, k, metric),
      examined: candidates.length,
      probed: nearest.map(c => ({ label: 'cluster ' + c.j, note: 'centroid cosine ' + c.sim.toFixed(3), size: this.lists[c.j].length })),
    };
  }

  groups() {
    return this.lists.map((members, j) => ({
      label: 'cluster ' + j,
      note: 'centroid [' + this.centroids[j].slice(0, 4).map(x => x.toFixed(2)).join(', ') + ', ...]',
      ids: members.map(x => x.id),
    }));
  }
}

// LSH (locality-sensitive hashing): draw `nbits` random hyperplanes. A vector's signature records which side
// of each plane it falls on (e.g. "0110"). Similar vectors tend to share a signature, so they land in the same bucket.
class LSHIndex {
  constructor(params) { this.nbits = Math.max(1, +params.nbits || 5); }

  signature(vec) { return this.planes.map(plane => dot(plane, vec) > 0 ? '1' : '0').join(''); }

  build(items) {
    const random = seededRandom(7), dims = items[0].vec.length;
    this.planes = Array.from({ length: this.nbits }, () => Array.from({ length: dims }, () => random() - 0.5));
    this.buckets = {};                                               // signature -> items
    items.forEach(x => (this.buckets[this.signature(x.vec)] ||= []).push(x));
  }

  search(query, k, metric, radius = 1) {
    const querySignature = this.signature(query);
    const hamming = sig => [...sig].filter((bit, i) => bit !== querySignature[i]).length; // differing bits
    let candidates = [], probed = [];

    // look in buckets within `radius` bit flips; widen the radius until we have at least k candidates
    for (let r = +radius; r <= this.nbits; r++) {
      candidates = []; probed = [];
      for (const [sig, items] of Object.entries(this.buckets)) {
        const h = hamming(sig);
        if (h <= r) { candidates.push(...items); probed.push({ label: 'bucket ' + sig, note: 'hamming distance ' + h, size: items.length }); }
      }
      if (candidates.length >= k) break;
    }
    return { hits: topK(candidates, query, k, metric), examined: candidates.length, probed, querySignature };
  }

  groups() {
    return Object.entries(this.buckets).sort().map(([sig, items]) => ({
      label: 'bucket ' + sig, note: 'signature of ' + this.nbits + ' hyperplane sides', ids: items.map(x => x.id),
    }));
  }
}

// HNSW (Hierarchical Navigable Small World): the graph index most real vector databases use.
// Every vector is a node linked to its nearest neighbours. Nodes also get a random "height": a few tall nodes
// form sparse upper layers (express lanes with long jumps), while all nodes live on layer 0 (local streets).
// A search enters at the top, hops greedily towards the query, and drops a layer whenever it cannot get closer.
class HNSWIndex {
  constructor(params) { this.M = Math.max(2, +params.M || 4); this.efConstruction = +params.efConstruction || 16; }

  build(items) {
    const random = seededRandom(11), levelScale = 1 / Math.log(this.M);
    this.items = items; this.vecs = items.map(x => x.vec);
    this.links = []; this.levels = []; this.entry = -1; this.maxLevel = -1;   // links[node][layer] = neighbour node numbers

    items.forEach((_, i) => {
      const level = Math.min(4, Math.floor(-Math.log(random() || 1e-9) * levelScale)); // most nodes get level 0
      this.levels.push(level); this.links.push(Array.from({ length: level + 1 }, () => []));
      if (this.entry < 0) { this.entry = i; this.maxLevel = level; return; }        // first node: nothing to connect to

      let entryPoint = this.entry;
      for (let l = this.maxLevel; l > level; l--)                                   // above the new node's height: just coast down
        entryPoint = this.layerSearch(this.vecs[i], [entryPoint], 1, l, 'cosine').results[0].i;
      for (let l = Math.min(level, this.maxLevel); l >= 0; l--) {                   // on its own layers: connect to the closest nodes
        const found = this.layerSearch(this.vecs[i], [entryPoint], this.efConstruction, l, 'cosine').results;
        const maxLinks = l === 0 ? this.M * 2 : this.M;
        for (const near of this.selectNeighbours(found, this.M)) { this.link(i, near.i, l, maxLinks); this.link(near.i, i, l, maxLinks); }
        entryPoint = found[0].i;
      }
      if (level > this.maxLevel) { this.entry = i; this.maxLevel = level; }          // a new tallest node becomes the entry point
    });
  }

  // Neighbour selection with the HNSW "diversity" heuristic: walk candidates from closest to farthest and keep one only if it is
  // closer to the base node than to any neighbour already kept. This spreads links in different directions, which keeps the
  // graph connected (taking just the closest few would link a tight clique of near-duplicates to itself).
  selectNeighbours(candidates, m) {
    const kept = [], skipped = [];
    for (const c of candidates) {                       // candidates: [{ i, s }] sorted by similarity to the base node, best first
      if (kept.length >= m) break;
      const spreadOut = kept.every(k => similarity(this.vecs[c.i], this.vecs[k.i], 'cosine') < c.s);
      (spreadOut ? kept : skipped).push(c);
    }
    return [...kept, ...skipped].slice(0, m);           // top up with skipped ones if fewer than m were spread out
  }

  // add an edge from -> to on one layer; if the node has too many links, keep the best-spread `maxLinks`
  link(from, to, layer, maxLinks) {
    const list = this.links[from][layer];
    if (!list.includes(to)) list.push(to);
    if (list.length > maxLinks) {
      const ranked = list.map(i => ({ i, s: similarity(this.vecs[from], this.vecs[i], 'cosine') })).sort((a, b) => b.s - a.s);
      this.links[from][layer] = this.selectNeighbours(ranked, maxLinks).map(c => c.i);
    }
  }

  // Best-first search inside ONE layer. Keeps the `ef` best nodes found and stops when no candidate can improve them.
  // `log` (optional) records every hop so the UI can replay the search.
  layerSearch(query, entryPoints, ef, layer, metric, log) {
    const visited = new Set(entryPoints);
    const candidates = entryPoints.map(i => ({ i, s: similarity(query, this.vecs[i], metric) }));
    const results = [...candidates];
    while (candidates.length) {
      candidates.sort((a, b) => b.s - a.s);
      const current = candidates.shift();
      if (results.length >= ef && current.s < results[results.length - 1].s) break;  // nothing left that can beat our worst result
      for (const n of this.links[current.i][layer] || []) {
        if (visited.has(n)) continue;
        visited.add(n);
        const s = similarity(query, this.vecs[n], metric);
        log?.push({ layer, from: current.i, to: n, score: s });
        if (results.length < ef || s > results[results.length - 1].s) {
          candidates.push({ i: n, s }); results.push({ i: n, s });
          results.sort((a, b) => b.s - a.s);
          if (results.length > ef) results.pop();
        }
      }
    }
    return { results, visited: visited.size };
  }

  search(query, k, metric, ef = 16, log = null) {
    if (this.entry < 0) return { hits: [], examined: 0, probed: [] };
    let entryPoint = this.entry, examined = 0; const probed = [];
    for (let l = this.maxLevel; l >= 1; l--) {                                       // express lanes: one greedy hop sequence per layer
      const r = this.layerSearch(query, [entryPoint], 1, l, metric, log);
      entryPoint = r.results[0].i; examined += r.visited;
      probed.push({ label: 'layer ' + l, note: 'greedy hops, closest so far ' + this.items[entryPoint].id, size: r.visited });
    }
    const width = Math.max(+ef || 0, k);                                              // base layer: wider search (ef) for accuracy
    const base = this.layerSearch(query, [entryPoint], width, 0, metric, log); examined += base.visited;
    probed.push({ label: 'layer 0', note: 'explored neighbours, search width ef=' + width, size: base.visited });
    return { hits: base.results.slice(0, k).map(r => ({ id: this.items[r.i].id, score: r.s })), examined, probed };
  }

  groups() { // group nodes by their tallest layer
    const out = [];
    for (let l = this.maxLevel; l >= 0; l--)
      out.push({ label: 'top layer ' + l, note: l ? 'express lane: few nodes, long jumps' : 'base layer: every vector, local links', ids: this.items.filter((_, i) => this.levels[i] === l).map(x => x.id) });
    return out;
  }

  graph() { // edges per layer (as chunk ids) for the visualiser
    const edges = {};
    this.links.forEach((byLayer, i) => byLayer.forEach((list, l) => list.forEach(j => {
      if (i < j || !this.links[j][l]?.includes(i)) (edges[l] ||= []).push([this.items[i].id, this.items[j].id]);
    })));
    return { edges, levels: Object.fromEntries(this.items.map((x, i) => [x.id, this.levels[i]])), entry: this.items[this.entry].id };
  }
}

const INDEX_TYPES = { flat: FlatIndex, ivf: IVFIndex, lsh: LSHIndex, hnsw: HNSWIndex };
const createIndex = (type, params) => {
  if (!INDEX_TYPES[type]) throw new Error('Unknown index type: ' + type);
  return new INDEX_TYPES[type](params);
};

module.exports = { createIndex };
