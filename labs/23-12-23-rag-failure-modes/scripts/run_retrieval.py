"""Retrieval-only experiments (no generation). Writes evidence/retrieval_results.json.
hit@k = every gold fact string appears in the text of the top-k retrieved chunks."""
import json, random, sys, time
from collections import defaultdict
from common import *
from rag import *

docs = load_corpus(); byid = {d['id']: d for d in docs}
gold = [g for g in json.load(open("evidence/gold.json")) if g['type'] != 'D']
KS = (1, 3, 5)
def rate(hits): return round(sum(hits) / len(hits), 4) if hits else None

def evaluate(idx, method, ks=KS, qs=gold):
    """returns {k: {type: rate}}, plus per-question first-hit info"""
    per = defaultdict(lambda: defaultdict(list)); detail = []
    for g in qs:
        fn = {"dense": idx.dense, "bm25": idx.bm25, "hybrid": idx.hybrid, "rerank": idx.rerank}[method]
        res = fn(g['question'], max(ks))
        rec = {"id": g['id'], "type": g['type'], "hits": {}}
        for k in ks:
            ch = [idx.chunks[i] for i, _ in res[:k]]
            h = hit(ch, g['facts']); rec["hits"][k] = h
            per[k][g['type']].append(h); per[k]['ALL'].append(h)
            per[k]['A+B'].extend([h] if g['type'] in 'AB' else [])
        rec["top_docs"] = [idx.chunks[i]['doc'].split('/')[-1][:40] for i, _ in res[:3]]
        rec["top_scores"] = [round(s, 4) for _, s in res[:3]]
        detail.append(rec)
    return {k: {t: rate(v) for t, v in per[k].items()} for k in ks}, detail

out = {}
t0 = time.time()
# ---- E0: do the embedding-model prefixes matter? (chunk 250, whole corpus) ----
chunks250 = chunk_all(docs, 250)
print("chunks@250:", len(chunks250), flush=True)
out["E0_prefix"] = {}
for label, dp, qp in [("with_prefixes", DOC_PREFIX, QUERY_PREFIX), ("no_prefix", "", "")]:
    idx = Index(chunks250, dp, qp); r, _ = evaluate(idx, "dense"); out["E0_prefix"][label] = r
    print("E0", label, r[5], round(time.time() - t0), "s", flush=True)

# ---- E3: retrieval method (chunk 250, whole corpus) ----
idx250 = Index(chunks250)
out["E3_method"] = {}; out["E3_detail"] = {}
for m in ("dense", "bm25", "hybrid", "rerank"):
    r, det = evaluate(idx250, m); out["E3_method"][m] = r; out["E3_detail"][m] = det
    print("E3", m, r[5], r[3], round(time.time() - t0), "s", flush=True)

# ---- E2: chunk size (dense, whole corpus) ----
out["E2_chunk"] = {}
for size in (100, 250, 500, 1000):
    ch = chunk_all(docs, size); idx = Index(ch)
    r, _ = evaluate(idx, "dense")
    avg = round(sum(len(c['text'].split()) for c in ch) / len(ch), 1)
    out["E2_chunk"][size] = {"n_chunks": len(ch), "avg_words": avg, "dense": r}
    r2, _ = evaluate(idx, "rerank", ks=(3, 5)); out["E2_chunk"][size]["rerank"] = r2
    print("E2", size, len(ch), avg, r[3], round(time.time() - t0), "s", flush=True)

# ---- E1: corpus growth (chunk 250). Gold docs always present; distractor posts added at random ----
gold_docs = sorted({g['doc'] for g in gold}); others = sorted(set(byid) - set(gold_docs))
out["E1_growth"] = {"n_gold_docs": len(gold_docs)}
for N in sorted({len(gold_docs), 100, 150, 200, 250, len(docs)}):
    runs = {m: [] for m in ("dense", "hybrid", "rerank")}
    draws = 1 if N in (len(gold_docs), len(docs)) else 4
    for seed in range(draws):
        random.seed(1000 + seed)
        ids = set(gold_docs) | set(random.sample(others, N - len(gold_docs)))
        sub = [c for c in chunks250 if c['doc'] in ids]; idx = Index(sub)
        for m in runs:
            r, _ = evaluate(idx, m, ks=(1, 5)); runs[m].append(r)
    agg = {}
    for m, rs in runs.items():
        agg[m] = {k: round(sum(r[k]['ALL'] for r in rs) / len(rs), 4) for k in (1, 5)}
        agg[m]["draws"] = len(rs); agg[m]["n_chunks"] = len(sub) if draws == 1 else None
    out["E1_growth"][N] = agg
    print("E1", N, {m: agg[m][5] for m in agg}, round(time.time() - t0), "s", flush=True)
json.dump(out, open("evidence/retrieval_results.json", "w"), indent=1)
print("done", round(time.time() - t0), "s")
