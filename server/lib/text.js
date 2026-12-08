// Tokenizer shared by the hash embedder, BM25 and the highlighting logic.
const STOPWORDS = new Set('a an the and or of to in is are was were be for on with as by at it this that from into than then'.split(' '));

// "The Espresso is brewed!" -> ["espresso", "brewed"]
const tokenize = text => (text.toLowerCase().match(/[a-z0-9]+/g) || []).filter(w => !STOPWORDS.has(w));

module.exports = { tokenize };
