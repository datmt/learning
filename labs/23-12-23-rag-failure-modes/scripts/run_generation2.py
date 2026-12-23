"""Second generation pass, written AFTER seeing run_generation.py's results (so g5 is a post-hoc variant, not held-out).
g4: rerank top-5 + plain prompt (used with a rerank-score gate in analyze.py).  g5: dense top-5 + a softer 'say I don't know' prompt."""
import json, re, time
from common import *
from rag import *
docs = load_corpus(); gold = json.load(open("evidence/gold.json")); idx = Index(chunk_all(docs, 250))
ABSTAIN = re.compile(r"i don'?t know|does not (contain|mention|provide|include|cover|have)|doesn'?t (contain|mention|provide|include|cover|have)|"
                     r"not (mentioned|provided|found|covered|specified|included|available)|no information|cannot (find|answer|determine)|can'?t (find|answer|determine)|unable to (find|answer)|isn'?t (mentioned|covered)", re.I)
PROMPT_SOFT = "Answer the question using the context below. If the context does not contain the answer, say \"I don't know.\"\n\nContext:\n{ctx}\n\nQuestion: {q}"
CONFIGS = {"g4_rerank5_plain": ("rerank", PROMPT_PLAIN), "g5_dense5_soft": ("dense", PROMPT_SOFT)}
out = []; t0 = time.time()
for g in gold:
    rec = {"id": g['id'], "runs": {}}
    d = idx.dense(g['question'], 5); r = idx.rerank(g['question'], 5)
    for name, (m, p) in CONFIGS.items():
        chunks = [idx.chunks[i] for i, _ in (d if m == "dense" else r)]
        ans, prompt = answer(g['question'], chunks, p)
        run = {"answer": ans, "abstained": bool(ABSTAIN.search(ans)), "prompt_words": len(prompt.split())}
        if g['type'] != 'D':
            run["correct"] = all(norm(f) in norm(ans) for f in g['facts']); run["retrieval_hit"] = hit(chunks, g['facts'])
        rec["runs"][name] = run
    out.append(rec); print(g['id'], {n: (x.get("correct"), x["abstained"]) for n, x in rec["runs"].items()}, round(time.time() - t0), "s", flush=True)
    json.dump(out, open("evidence/generation_results_2.json", "w"), indent=1)
print("done")
