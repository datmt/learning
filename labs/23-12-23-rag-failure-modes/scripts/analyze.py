"""Summaries from the raw generation results. Writes evidence/summary.json. Pure python."""
import json
from collections import defaultdict, Counter
R = json.load(open("evidence/generation_results.json"))
import os
ret = json.load(open("evidence/retrieval_results.json")) if os.path.exists("evidence/retrieval_results.json") else None
def frac(x, n): return {"n": n, "k": x, "rate": round(x / n, 4) if n else None}
S = {"n_questions": len(R), "types": dict(Counter(r['type'] for r in R))}
cfgs = list(R[0]['runs'])
# 1. answerable accuracy per config and type
S["accuracy"] = {}
for c in cfgs:
    S["accuracy"][c] = {}
    for t in ("A", "B", "C", "ALL"):
        rs = [r for r in R if r['type'] != 'D' and (t == "ALL" or r['type'] == t)]
        S["accuracy"][c][t] = frac(sum(r['runs'][c]['correct'] for r in rs), len(rs))
# 2. unanswerable: how many abstained (auto regex; answers are reviewed by hand separately)
S["abstain_on_unanswerable_auto"] = {c: frac(sum(r['runs'][c]['abstained'] for r in R if r['type'] == 'D'), sum(r['type'] == 'D' for r in R)) for c in cfgs}
S["abstain_on_answerable_auto"] = {c: frac(sum(r['runs'][c]['abstained'] for r in R if r['type'] != 'D'), sum(r['type'] != 'D' for r in R)) for c in cfgs}
# 3. where did the wrong answers come from? (retrieval hit vs answer correct)
S["hit_vs_correct"] = {}
for c in cfgs[1:]:
    cnt = Counter()
    for r in R:
        if r['type'] == 'D': continue
        run = r['runs'][c]; cnt[("hit" if run['retrieval_hit'] else "miss") + "_" + ("correct" if run['correct'] else "wrong")] += 1
    S["hit_vs_correct"][c] = dict(cnt)
S["hit_wrong_ids"] = {c: [r['id'] for r in R if r['type'] != 'D' and r['runs'][c]['retrieval_hit'] and not r['runs'][c]['correct']] for c in cfgs[1:]}
S["miss_correct_ids"] = {c: [r['id'] for r in R if r['type'] != 'D' and not r['runs'][c]['retrieval_hit'] and r['runs'][c]['correct']] for c in cfgs[1:]}
S["no_rag_correct_ids"] = [r['id'] for r in R if r['type'] != 'D' and r['runs']['g0_no_rag']['correct']]
# 4. score-threshold gate, tuned on the 'tune' half, reported on the held-out 'test' half
def gate_eval(rows, cfg, key, tau):
    ok = 0
    for r in rows:
        run = r['runs'][cfg]; gated = r[key] < tau
        if r['type'] == 'D': ok += (gated or run['abstained'])
        else: ok += (run['correct'] and not gated)
    return ok / len(rows)
S["gate"] = {}
for cfg, key in (("g2_dense5_strict", "dense_top1"), ("g3_rerank5_strict", "rerank_top1")):
    tune = [r for r in R if r['split'] == 'tune']; test = [r for r in R if r['split'] == 'test']
    taus = sorted({r[key] for r in R}) + [1.01]
    best = max(taus, key=lambda t: (gate_eval(tune, cfg, key, t), -t))
    S["gate"][cfg] = {"signal": key, "tau": best,
        "tune_no_gate": round(gate_eval(tune, cfg, key, -1), 4), "tune_gate": round(gate_eval(tune, cfg, key, best), 4),
        "test_no_gate": round(gate_eval(test, cfg, key, -1), 4), "test_gate": round(gate_eval(test, cfg, key, best), 4),
        "n_tune": len(tune), "n_test": len(test)}
    # score ranges that explain why: answerable vs unanswerable
    S["gate"][cfg]["score_range_answerable"] = [min(r[key] for r in R if r['type'] != 'D'), max(r[key] for r in R if r['type'] != 'D')]
    S["gate"][cfg]["score_range_unanswerable"] = [min(r[key] for r in R if r['type'] == 'D'), max(r[key] for r in R if r['type'] == 'D')]
S["prompt_words_mean"] = {c: round(sum(r['runs'][c]['prompt_words'] for r in R) / len(R)) for c in cfgs}
S["retrieval"] = ret
json.dump(S, open("evidence/summary.json", "w"), indent=1)
print(json.dumps({k: v for k, v in S.items() if k != "retrieval"}, indent=1))
