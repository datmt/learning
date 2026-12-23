"""The whole RAG pipeline in plain Python + numpy. No framework, no vector database."""
import hashlib, math, os, pickle, re
from collections import Counter
import numpy as np, requests
from common import *

# ---------- 1. chunking: pack whole lines until a word budget is reached ----------
def chunk_doc(doc, size):
    chunks, cur, n = [], [], 0
    def flush():
        nonlocal cur, n
        if cur: chunks.append("\n".join(cur)); cur, n = [], 0
    for line in doc['text'].split("\n"):
        w = len(line.split())
        if w > size:                                   # one huge line: hard split
            flush(); words = line.split()
            for i in range(0, len(words), size): chunks.append(" ".join(words[i:i+size]))
            continue
        if n + w > size: flush()
        cur.append(line); n += w
    flush()
    return [{"doc": doc['id'], "i": i, "text": t} for i, t in enumerate(chunks) if t.strip()]

def chunk_all(docs, size):
    return [c for d in docs for c in chunk_doc(d, size)]

# ---------- 2. embeddings, cached on disk by text hash ----------
CACHE = "embcache"; os.makedirs(CACHE, exist_ok=True)
def embed_cached(texts, prefix):
    key = hashlib.md5(prefix.encode()).hexdigest()[:6]
    path = f"{CACHE}/{key}.pkl"
    db = pickle.load(open(path, "rb")) if os.path.exists(path) else {}
    todo = [t for t in dict.fromkeys(texts) if hashlib.md5(t.encode()).hexdigest() not in db]
    if todo:
        vecs = embed(todo, prefix)
        for t, v in zip(todo, vecs): db[hashlib.md5(t.encode()).hexdigest()] = v
        pickle.dump(db, open(path, "wb"))
    return np.stack([db[hashlib.md5(t.encode()).hexdigest()] for t in texts])

DOC_PREFIX = "title: none | text: "
QUERY_PREFIX = "task: search result | query: "

class Index:
    def __init__(self, chunks, prefix_doc=DOC_PREFIX, prefix_query=QUERY_PREFIX):
        self.chunks, self.pq = chunks, prefix_query
        self.vecs = embed_cached([c['text'] for c in chunks], prefix_doc)
        self.tok = [tokenize(c['text']) for c in chunks]
        self.df = Counter(w for t in self.tok for w in set(t))
        self.avg = sum(len(t) for t in self.tok) / len(self.tok)
        self.tf = [Counter(t) for t in self.tok]
    # ---------- 3. retrieval ----------
    def dense(self, q, k):
        qv = embed_cached([q], self.pq)[0]
        s = self.vecs @ qv
        idx = np.argsort(-s)[:k]
        return [(int(i), float(s[i])) for i in idx]
    def bm25(self, q, k, k1=1.5, b=0.75):
        N = len(self.chunks); qs = set(tokenize(q)); s = np.zeros(N)
        for w in qs:
            if w not in self.df: continue
            idf = math.log(1 + (N - self.df[w] + .5) / (self.df[w] + .5))
            for i in range(N):
                f = self.tf[i].get(w, 0)
                if f: s[i] += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * len(self.tok[i]) / self.avg))
        idx = np.argsort(-s)[:k]
        return [(int(i), float(s[i])) for i in idx]
    def hybrid(self, q, k, pool=50, c=60):
        r = {}
        for lst in (self.dense(q, pool), self.bm25(q, pool)):
            for rank, (i, _) in enumerate(lst): r[i] = r.get(i, 0) + 1 / (c + rank + 1)
        return sorted(r.items(), key=lambda x: -x[1])[:k]
    def rerank(self, q, k, first="hybrid", pool=20):
        cand = getattr(self, first)(q, pool)
        docs = [self.chunks[i]['text'] for i, _ in cand]
        res = requests.post(RERANK, json={"query": q, "documents": docs}, timeout=600).json()["results"]
        sc = sorted(((cand[r["index"]][0], r["relevance_score"]) for r in res), key=lambda x: -x[1])
        return sc[:k]

def tokenize(t):
    return re.findall(r"[a-z0-9_.\-]+", t.lower())

# ---------- 4. generation ----------
PROMPT_PLAIN = "Use this context to answer the question.\n\nContext:\n{ctx}\n\nQuestion: {q}"
PROMPT_STRICT = ("Answer the question using only the context below. If the context does not contain the answer, "
                 "reply exactly: I don't know.\n\nContext:\n{ctx}\n\nQuestion: {q}")
PROMPT_NORAG = "Answer briefly: {q}"
def answer(q, chunks=None, prompt=PROMPT_PLAIN):
    if chunks is None: content = PROMPT_NORAG.format(q=q)
    else: content = prompt.format(ctx="\n\n---\n\n".join(c['text'] for c in chunks), q=q)
    txt, r = chat([{"role": "user", "content": content}], max_tokens=600)
    return txt, content

def hit(chunks, facts):
    blob = norm(" ".join(c['text'] for c in chunks))
    return all(norm(f) in blob for f in facts)
