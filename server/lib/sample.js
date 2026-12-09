// Demo documents. Keep SAMPLE in sync with the one used by the failure lab.
const { seededRandom } = require('./math');

const SAMPLE = `Solar Energy\n\nSolar panels convert sunlight into electricity using photovoltaic cells made of silicon. Efficiency of commercial panels is typically between 18 and 23 percent. Inverters then convert the direct current output into alternating current for the home grid.\n\nCoffee Brewing\n\nEspresso is brewed by forcing hot water at about nine bars of pressure through finely ground coffee. A pour-over uses gravity instead, and the ideal water temperature is just below boiling. Grind size controls extraction: too fine tastes bitter, too coarse tastes sour.\n\nVector Databases\n\nA vector database stores embeddings, which are lists of numbers that capture the meaning of text. Searching compares the query embedding with stored vectors using cosine similarity. Indexes such as HNSW and IVF trade a little accuracy for much faster search.\n\nRetrieval Augmented Generation\n\nRAG retrieves relevant chunks from a knowledge base and passes them to a language model as context. Good chunking keeps related sentences together. Re-ranking the retrieved chunks improves the quality of the final answer.\n\nMarathon Training\n\nMarathon runners build weekly mileage gradually and include one long run every week. Tapering reduces training volume in the final two weeks before the race. Carbohydrate loading and hydration matter on race day.`;

// A SYNTHETIC corpus for index demos: n template sentences drawn from 8 topics with their own vocabulary,
// so vectors form visible clusters. The sentences are grammatical but meaningless on purpose.
const TOPICS = {
  coffee: 'espresso roast grinder crema filter kettle barista beans brew pressure aroma mug',
  space: 'orbit rocket planet telescope comet launch gravity satellite crater galaxy probe nebula',
  ocean: 'reef tide plankton dolphin current trench coral harbor salinity whale wave kelp',
  cooking: 'dough simmer skillet garlic whisk broth oven spice marinade knife sauce butter',
  music: 'guitar chord tempo melody drummer scale harmony chorus rhythm vinyl concert bass',
  health: 'protein sleep vitamin cardio stretching hydration posture fiber marathon recovery stamina muscle',
  code: 'compiler server cache database thread pointer deploy branch queue latency schema socket',
  garden: 'soil compost seedling pruning harvest irrigation mulch tomato orchard pollen trellis weed',
};
// Words every topic shares. Real embeddings are dense, so different topics are always a little similar;
// without shared words the vectors would be perfectly orthogonal and a graph index could not link the topics.
const GENERIC = 'system method process result design pattern balance careful steady simple modern classic daily'.split(' ');
const TEMPLATES = [
  (a, b, c, d, e) => `Every ${a} needs a ${b}, and the ${c} follows the ${d} in a ${e} way.`,
  (a, b, c, d, e) => `The ${a} depends on the ${b} during the ${c} and the ${d} of the ${e}.`,
  (a, b, c, d, e) => `A careful ${a} keeps the ${b} near the ${c} before the ${d} ${e}.`,
  (a, b, c, d, e) => `When the ${a} meets the ${b}, the ${c} changes the ${d} of the ${e}.`,
];
function syntheticDoc(n = 120) {
  const random = seededRandom(5), names = Object.keys(TOPICS), sentences = [];
  for (let i = 0; i < n; i++) {
    const words = TOPICS[names[i % names.length]].split(' ');
    const pick = [...words].sort(() => random() - 0.5).slice(0, 4);
    if (random() < 0.3) { // bridge word: borrow one word from another topic
      const other = TOPICS[names[Math.floor(random() * names.length)]].split(' ');
      pick[3] = other[Math.floor(random() * other.length)];
    }
    const generic = GENERIC[Math.floor(random() * GENERIC.length)];
    sentences.push(TEMPLATES[Math.floor(random() * TEMPLATES.length)](...pick, generic));
  }
  return sentences.sort(() => random() - 0.5).join('\n');           // shuffle so neighbours are not the same topic
}

module.exports = { SAMPLE, syntheticDoc };
