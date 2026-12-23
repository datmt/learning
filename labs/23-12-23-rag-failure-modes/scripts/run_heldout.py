"""Held-out run. Prompts, k, and the gate threshold (0.3, tuned on the 'tune' half of the main set) are frozen before this runs."""
import json, re, time
from common import *
from rag import *
docs = load_corpus(); H = json.load(open("evidence/gold_heldout.json")); idx = Index(chunk_all(docs, 250))
PROMPT_SOFT = "Answer the question using the context below. If the context does not contain the answer, say \"I don't know.\"\n\nContext:\n{ctx}\n\nQuestion: {q}"
CONFIGS = {"g0_no_rag": (None, None), "g1_dense5_plain": ("dense", PROMPT_PLAIN), "g2_dense5_strict": ("dense", PROMPT_STRICT),
           "g4_rerank5_plain": ("rerank", PROMPT_PLAIN), "g5_dense5_soft": ("dense", PROMPT_SOFT)}
out = []; t0 = time.time()
for h in H:
    rec = {k: h[k] for k in ("id", "type", "question", "facts")}; rec["runs"] = {}
    d = idx.dense(h['question'], 5); r = idx.rerank(h['question'], 5); rec["rerank_top1"] = round(r[0][1], 4); rec["dense_top1"] = round(d[0][1], 4)
    for name, (m, p) in CONFIGS.items():
        chunks = None if m is None else [idx.chunks[i] for i, _ in (d if m == "dense" else r)]
        ans, _ = answer(h['question'], chunks, p or PROMPT_NORAG)
        run = {"answer": ans, "idk_start": ans.strip().startswith("I don't know")}
        if h['type'] == 'A':
            run["correct"] = all(norm(f) in norm(ans) for f in h['facts'])
            if chunks is not None: run["retrieval_hit"] = hit(chunks, h['facts'])
        rec["runs"][name] = run
    out.append(rec); print(h['id'], h['type'], {n: (x.get("correct"), x["idk_start"]) for n, x in rec["runs"].items()}, round(time.time() - t0), "s", flush=True)
    json.dump(out, open("evidence/heldout_results.json", "w"), indent=1)
print("done")
