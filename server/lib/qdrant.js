// Adapter for a REAL vector database: Qdrant, over its REST API (no extra npm packages).
// Start one with:  docker run -p 6333:6333 qdrant/qdrant      (or set QDRANT_URL)
const QDRANT_URL = process.env.QDRANT_URL || 'http://localhost:6333';
const COLLECTION = 'rag_lab';

// One REST call. Qdrant (like many servers) closes idle keep-alive connections, and a request that reuses a connection
// at that exact moment fails with a socket error. Retrying once or twice on a fresh connection fixes it.
async function call(path, method = 'GET', body) {
  let lastError;
  for (let attempt = 0; attempt < 3; attempt++) {
    try {
      const res = await fetch(QDRANT_URL + path, { method, headers: { 'content-type': 'application/json' }, body: body ? JSON.stringify(body) : undefined });
      const json = await res.json().catch(() => ({}));
      if (!res.ok) throw Object.assign(new Error('Qdrant: ' + JSON.stringify(json.status?.error || json)), { fromServer: true });
      return json;
    } catch (e) {
      if (e.fromServer) throw e;                       // a real error answer from Qdrant: do not retry
      lastError = e; await new Promise(r => setTimeout(r, 150));
    }
  }
  throw new Error(`Cannot reach Qdrant at ${QDRANT_URL} (${lastError.cause?.code || lastError.message}). Start it with: docker run -p 6333:6333 qdrant/qdrant`);
}

const status = async () => ({ url: QDRANT_URL, version: (await call('/')).version });

// Recreate the collection and upload every record. Qdrant point ids must be integers or UUIDs,
// so the chunk id ("c12") travels in the payload instead.
async function sync(records, metric = 'cosine') {
  const distance = { cosine: 'Cosine', dot: 'Dot', euclidean: 'Euclid' }[metric] || 'Cosine';
  await call('/collections/' + COLLECTION, 'DELETE');
  await call('/collections/' + COLLECTION, 'PUT', { vectors: { size: records[0].vec.length, distance } });
  for (let i = 0; i < records.length; i += 100) {
    const points = records.slice(i, i + 100).map(r => ({ id: +r.id.slice(1), vector: r.vec, payload: { chunkId: r.id, text: r.payload.text } }));
    await call(`/collections/${COLLECTION}/points?wait=true`, 'PUT', { points });
  }
  return records.length;
}

// hnsw_ef is Qdrant's search width: the same knob as `ef` in our own HNSW
async function search(vec, k, ef) {
  const json = await call(`/collections/${COLLECTION}/points/search`, 'POST', { vector: vec, limit: k, with_payload: true, params: { hnsw_ef: ef } });
  return json.result.map(r => ({ id: r.payload.chunkId, score: r.score }));
}

module.exports = { status, sync, search, QDRANT_URL };
