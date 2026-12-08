// BM25: the classic keyword-ranking formula behind most search engines.
// A chunk scores higher when it contains rare query words, often, without being very long.
const { tokenize } = require('./text');

// Build the statistics once per chunk set; returns a function: query -> all chunks sorted by score
function buildBM25(chunks) {
  const docs = chunks.map(c => tokenize(c.text));
  const N = docs.length, avgLen = docs.reduce((a, d) => a + d.length, 0) / N || 1;
  const docFreq = {};                                           // in how many chunks does each word appear?
  docs.forEach(d => new Set(d).forEach(t => docFreq[t] = (docFreq[t] || 0) + 1));
  const K1 = 1.5, B = 0.75;                                     // standard tuning constants

  return query => {
    const queryTerms = [...new Set(tokenize(query))];
    return docs.map((doc, i) => {
      const termFreq = {};
      doc.forEach(t => termFreq[t] = (termFreq[t] || 0) + 1);
      let score = 0;
      for (const t of queryTerms) {
        if (!termFreq[t]) continue;
        const idf = Math.log(1 + (N - docFreq[t] + 0.5) / (docFreq[t] + 0.5));                // rare word = more important
        const tf = termFreq[t] * (K1 + 1) / (termFreq[t] + K1 * (1 - B + B * doc.length / avgLen)); // saturating, length-normalised
        score += idf * tf;
      }
      return { id: chunks[i].id, score };
    }).sort((a, b) => b.score - a.score);
  };
}

module.exports = { buildBM25 };
