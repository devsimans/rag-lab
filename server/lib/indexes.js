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

const INDEX_TYPES = { flat: FlatIndex, ivf: IVFIndex, lsh: LSHIndex };
const createIndex = (type, params) => {
  if (!INDEX_TYPES[type]) throw new Error('Unknown index type: ' + type);
  return new INDEX_TYPES[type](params);
};

module.exports = { createIndex };
