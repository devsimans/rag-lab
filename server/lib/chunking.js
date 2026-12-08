// Splitting the document into chunks. Every strategy produces "spans" ({s,e} = start/end character offsets),
// which are then turned into chunk objects at the bottom of chunkText().
const { dot } = require('./math');
const { hashEmbed } = require('./embeddings');

const SENTENCE = /[^.!?\n]+[.!?]*\s*/g;     // one sentence (with trailing space)
const PARAGRAPH = /[\s\S]+?(?:\n\s*\n|$)/g; // text up to the next blank line

// Find every regex match and return its span
const findSpans = (text, regex) => [...text.matchAll(regex)].map(m => ({ s: m.index, e: m.index + m[0].length }));

// Pack small consecutive pieces (sentences, paragraphs...) into chunks of at most `size` characters.
// When a chunk is full, the last few pieces (up to `overlap` characters) are repeated at the start of the next one.
function packPieces(pieces, size, overlap) {
  const chunks = [], length = p => p.e - p.s;
  let current = [], currentLen = 0, newPieces = 0; // newPieces = pieces added since the last overlap carry-over

  for (const piece of pieces) {
    const wouldOverflow = current.length && newPieces && currentLen + length(piece) > size;
    if (wouldOverflow) {
      chunks.push({ s: current[0].s, e: current.at(-1).e });      // close the chunk
      const carried = []; let carriedLen = 0;                      // walk backwards to collect the overlap
      for (let i = current.length - 1; i >= 0 && carriedLen + length(current[i]) <= overlap; i--) {
        carried.unshift(current[i]); carriedLen += length(current[i]);
      }
      current = carried; currentLen = carriedLen; newPieces = 0;
    }
    current.push(piece); currentLen += length(piece); newPieces++;
  }
  if (current.length) chunks.push({ s: current[0].s, e: current.at(-1).e });
  return chunks;
}

// FIXED: cut every `size` characters, moving forward by (size - overlap)
function fixedSpans(text, size, overlap) {
  const spans = [], step = Math.max(1, size - overlap);
  for (let i = 0; i < text.length; i += step) {
    spans.push({ s: i, e: Math.min(text.length, i + size) });
    if (i + size >= text.length) break;
  }
  return spans;
}

// RECURSIVE: try the biggest separator first (blank line), and only fall back to smaller ones
// (newline, sentence end, space) for pieces that are still too big. Finally pack the pieces.
function recursiveSpans(text, size, overlap) {
  const separators = ['\n\n', '\n', '. ', ' '];
  const hardCut = (s, e) => { const out = []; for (let i = s; i < e; i += size) out.push({ s: i, e: Math.min(e, i + size) }); return out; };

  function split(s, e, level) {
    if (e - s <= size) return [{ s, e }];            // already small enough
    if (level >= separators.length) return hardCut(s, e); // no separator left: cut blindly
    const out = []; let pos = s;
    for (const part of text.slice(s, e).split(separators[level])) {
      const end = Math.min(pos + part.length + separators[level].length, e);
      if (end > pos) out.push(...split(pos, end, level + 1)); // recurse with the next, smaller separator
      pos = end;
    }
    return out;
  }
  return packPieces(split(0, text.length, 0), size, overlap);
}

// SEMANTIC: embed every sentence, then start a new chunk wherever the similarity between
// two neighbouring sentences falls in the lowest `percentile` percent (= a topic change).
function semanticSpans(text, size, percentile) {
  const sentences = findSpans(text, SENTENCE);
  if (!sentences.length) return [];
  const vecs = sentences.map(x => hashEmbed(text.slice(x.s, x.e), 256, false).vec);
  const neighbourSim = vecs.slice(1).map((v, i) => dot(v, vecs[i])); // sentence i+1 vs sentence i
  const cutoff = [...neighbourSim].sort((a, b) => a - b)[Math.floor(neighbourSim.length * percentile / 100)] ?? -1;

  const spans = []; let current = [sentences[0]];
  sentences.slice(1).forEach((sentence, i) => {
    const topicChange = neighbourSim[i] <= cutoff, tooLong = sentence.e - current[0].s > size;
    if (topicChange || tooLong) { spans.push({ s: current[0].s, e: current.at(-1).e }); current = [sentence]; }
    else current.push(sentence);
  });
  spans.push({ s: current[0].s, e: current.at(-1).e });
  return spans;
}

// Entry point: returns [{ id: 'c0', start, end, text }, ...]
function chunkText(text, { strategy, size = 400, overlap = 40, percentile = 25 }) {
  size = +size; overlap = Math.min(+overlap, size - 1);
  let spans;
  if (strategy === 'fixed') spans = fixedSpans(text, size, overlap);
  else if (strategy === 'sentence') spans = packPieces(findSpans(text, SENTENCE), size, overlap);
  else if (strategy === 'paragraph') spans = packPieces(findSpans(text, PARAGRAPH), size, 0);
  else if (strategy === 'recursive') spans = recursiveSpans(text, size, overlap);
  else if (strategy === 'semantic') spans = semanticSpans(text, size, +percentile);
  else throw new Error('Unknown chunking strategy: ' + strategy);

  return spans
    .map(x => ({ start: x.s, end: x.e, text: text.slice(x.s, x.e).trim() }))
    .filter(c => c.text)                       // drop empty chunks
    .map((c, i) => ({ id: 'c' + i, ...c }));   // give each chunk an id: c0, c1, ...
}

module.exports = { chunkText };
