"""Generation experiments on all 70 questions. Writes evidence/generation_results.json (raw answers included)."""
import json, re, time
from common import *
from rag import *
docs = load_corpus()
gold = json.load(open("evidence/gold.json"))
idx = Index(chunk_all(docs, 250))
ABSTAIN = re.compile(r"i don'?t know|does not (contain|mention|provide|include|cover|have)|doesn'?t (contain|mention|provide|include|cover|have)|"
                     r"not (mentioned|provided|found|covered|specified|included|available)|no information|cannot (find|answer|determine)|can'?t (find|answer|determine)|unable to (find|answer)|isn'?t (mentioned|covered)", re.I)
def correct(ans, facts): return bool(facts) and all(norm(f) in norm(ans) for f in facts)

CONFIGS = {
  "g0_no_rag":        dict(retr=None,     prompt=None),
  "g1_dense5_plain":  dict(retr="dense",  prompt=PROMPT_PLAIN),
  "g2_dense5_strict": dict(retr="dense",  prompt=PROMPT_STRICT),
  "g3_rerank5_strict":dict(retr="rerank", prompt=PROMPT_STRICT),
}
results = []; t0 = time.time()
for g in gold:
    rec = {"id": g['id'], "type": g['type'], "split": g['split'], "question": g['question'], "facts": g['facts'], "runs": {}}
    # retrieval scores used later for the abstain-threshold experiment
    d = idx.dense(g['question'], 5); r = idx.rerank(g['question'], 5)
    rec["dense_top1"] = round(d[0][1], 4); rec["rerank_top1"] = round(r[0][1], 4)
    for name, c in CONFIGS.items():
        if c["retr"] is None: chunks = None
        else: chunks = [idx.chunks[i] for i, _ in (d if c["retr"] == "dense" else r)]
        ans, prompt = answer(g['question'], chunks, c["prompt"] or PROMPT_NORAG)
        run = {"answer": ans, "abstained": bool(ABSTAIN.search(ans)), "prompt_words": len(prompt.split())}
        if g['type'] != 'D':
            run["correct"] = correct(ans, g['facts'])
            if chunks is not None: run["retrieval_hit"] = hit(chunks, g['facts'])
        if chunks is not None: run["top_docs"] = [c_['doc'].split('/')[-1][:45] for c_ in chunks]
        rec["runs"][name] = run
    results.append(rec)
    print(g['id'], g['type'], {n: (r_.get("correct"), r_["abstained"]) for n, r_ in rec["runs"].items()}, round(time.time() - t0), "s", flush=True)
    json.dump(results, open("evidence/generation_results.json", "w"), indent=1)
print("done")
