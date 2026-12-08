// Small vector-math toolbox used by embeddings, indexes and ranking.

const dot = (a, b) => {
  let sum = 0;
  for (let i = 0; i < a.length; i++) sum += a[i] * b[i];
  return sum;
};

const norm = a => Math.sqrt(dot(a, a));            // vector length
const unit = a => { const n = norm(a); return n ? a.map(x => x / n) : a; }; // scale to length 1

// Element-wise average of many vectors (used for k-means centroids and PCA centering)
const mean = vectors => vectors[0].map((_, i) => vectors.reduce((s, v) => s + v[i], 0) / vectors.length);

// Similarity between two vectors. Higher always means "closer".
//   cosine    : angle between vectors, ignores length
//   dot       : raw dot product (same as cosine when vectors are unit length)
//   euclidean : negative straight-line distance (negated so higher = closer)
function similarity(a, b, metric) {
  if (metric === 'dot') return dot(a, b);
  if (metric === 'euclidean') return -Math.sqrt(a.reduce((s, x, i) => s + (x - b[i]) ** 2, 0));
  return dot(a, b) / ((norm(a) * norm(b)) || 1);
}

// Score every item against the query and return the best k as [{id, score}]
const topK = (items, query, k, metric) =>
  items.map(item => ({ id: item.id, score: similarity(query, item.vec, metric) }))
       .sort((a, b) => b.score - a.score)
       .slice(0, k);

// Tiny seeded random generator so LSH hyperplanes are the same on every run
function seededRandom(seed) {
  return () => {
    seed |= 0; seed = (seed + 0x6D2B79F5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Principal Component Analysis down to 2 dimensions, found by power iteration.
// Only used to draw the scatter plot: it squashes e.g. 768 dims onto a flat picture.
function pca2d(vectors) {
  const dims = vectors[0].length, center = mean(vectors);
  const X = vectors.map(v => v.map((x, i) => x - center[i])); // centered copy
  const axes = [];
  for (let c = 0; c < 2; c++) {
    let axis = unit(Array.from({ length: dims }, (_, i) => Math.sin(i + 1 + c))); // arbitrary start
    for (let iter = 0; iter < 30; iter++) {            // repeatedly multiply by the covariance matrix
      const next = Array(dims).fill(0);
      for (const x of X) { const p = dot(x, axis); for (let i = 0; i < dims; i++) next[i] += p * x[i]; }
      axis = unit(next);
    }
    axes.push(axis);
    for (const x of X) { const p = dot(x, axis); for (let i = 0; i < dims; i++) x[i] -= p * axis[i]; } // remove this axis
  }
  return { project: v => { const x = v.map((a, i) => a - center[i]); return [dot(x, axes[0]), dot(x, axes[1])]; } };
}

module.exports = { dot, norm, unit, mean, similarity, topK, seededRandom, pca2d };
