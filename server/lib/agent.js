// Agentic RAG: instead of one retrieve-then-answer pass, a loop that PLANS, RETRIEVES, JUDGES whether the
// evidence is good enough, REWRITES the query if not, and only then ANSWERS.
// Default mode is rule-based (runs offline). With mode "ollama" a local LLM does the judging and rewriting.
const { tokenize } = require('./text');
const { extractiveAnswer, groundingScores } = require('./answer');
const { OLLAMA_URL } = require('./config');

const QUESTION_WORDS = new Set('what how why when where which who does do did is are can could would should'.split(' '));
const contentTerms = text => tokenize(text).filter(w => !QUESTION_WORDS.has(w));
const MAX_TRIES = 3;

// PLAN: split a compound question ("A and B") into sub-questions that can each be searched on their own
function plan(question) {
  const parts = question.split(/\band\b|[,;?]/i).map(s => s.trim()).filter(s => contentTerms(s).length >= 2);
  return parts.length ? parts : [question];
}

// "compared" -> compare, compares, comparing... so a word can match another form of itself
const variants = term => {
  const base = term.replace(/(ing|ed|es|s)$/, '');
  return [...new Set([term, base, base + 's', base + 'es', base + 'ed', base + 'ing', base + 'e', base + 'er'])];
};

// JUDGE (rules): do the top chunks contain the question's key words (in any form)?
// If not, propose a REWRITE: replace each missing word by forms that really exist in the documents, or drop it.
function judgeByTerms(subQuestion, hits, vocab) {
  const terms = [...new Set(contentTerms(subQuestion))];
  const seen = new Set(hits.slice(0, 2).flatMap(h => tokenize(h.text)));
  const missing = terms.filter(t => !variants(t).some(v => seen.has(v)));
  const coverage = terms.length ? 1 - missing.length / terms.length : 1;
  if (coverage >= 0.6) return { enough: true, coverage, missing, note: `top chunks contain ${Math.round(coverage * 100)}% of the key words` };
  const rewritten = [...terms.filter(t => !missing.includes(t)), ...missing.flatMap(t => variants(t).filter(v => vocab.has(v)))];
  return { enough: false, coverage, missing, nextQuery: [...new Set(rewritten)].join(' '),
           note: `only ${Math.round(coverage * 100)}% of the key words found; missing: ${missing.join(', ')}` };
}

// JUDGE + REWRITE (LLM): ask the model whether the passages answer the question, and for a better query if not
async function judgeByLLM(subQuestion, hits, model) {
  const prompt = `Question: ${subQuestion}\nPassages:\n${hits.map((h, i) => `[${i + 1}] ${h.text}`).join('\n')}\n\n` +
    'Do the passages contain enough to answer the question? Reply YES, or NO followed by a newline and a better search query.';
  const res = await fetch(OLLAMA_URL + '/api/generate', { method: 'POST', headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ model: model || 'llama3.2', prompt, stream: false, options: { temperature: 0 } }) })
    .catch(() => { throw new Error('Cannot reach Ollama. Run `ollama serve`, or use the rule-based agent'); });
  const reply = ((await res.json()).response || '').trim();
  const enough = /^yes/i.test(reply);
  return { enough, note: 'LLM verdict: ' + reply.split('\n')[0].slice(0, 60), nextQuery: enough ? null : reply.split('\n').slice(1).join(' ').trim() || subQuestion };
}

// The loop. `retrieve(query, k)` does the actual search; `emit(event)` reports each step to the UI.
async function runAgent({ question, mode, model }, { retrieve, vocab, emit }) {
  const subQuestions = plan(question);
  emit({ kind: 'plan', subQuestions });

  const collected = [];
  for (const sq of subQuestions) {
    let query = sq, hits = [];
    for (let attempt = 1; attempt <= MAX_TRIES; attempt++) {
      hits = await retrieve(query, 3);                                                     // RETRIEVE
      emit({ kind: 'retrieve', sq, query, attempt, hits: hits.map(h => ({ id: h.id, text: h.text.slice(0, 120) })) });
      const verdict = mode === 'ollama' ? await judgeByLLM(sq, hits, model) : judgeByTerms(sq, hits, vocab); // JUDGE
      emit({ kind: 'judge', sq, attempt, enough: verdict.enough, note: verdict.note });
      if (verdict.enough || attempt === MAX_TRIES || !verdict.nextQuery || verdict.nextQuery === query) break;
      emit({ kind: 'rewrite', sq, from: query, to: verdict.nextQuery });                  // REWRITE, then loop again
      query = verdict.nextQuery;
    }
    collected.push({ sq, query, hits });
  }

  // ANSWER: number the distinct chunks, then write one cited sentence per sub-question
  const sources = [];
  for (const { hits } of collected) for (const h of hits) if (!sources.some(s => s.id === h.id)) sources.push({ n: sources.length + 1, id: h.id, text: h.text });
  // pick the best sentence using every form of the question's words, so "compared" can match "compares"
  const text = collected.map(({ sq, query, hits }) => {
    const wanted = [...new Set(contentTerms(sq + ' ' + query).flatMap(variants))].join(' ');
    return extractiveAnswer(wanted, sources.filter(s => hits.some(h => h.id === s.id)), 1);
  }).join(' ');
  emit({ kind: 'answer', text, sources: sources.map(s => ({ n: s.n, id: s.id })), grounding: groundingScores(text, sources) });
}

module.exports = { runAgent };
