"""Final tables -> evidence/summary.json.  Inputs: generation_results.json (g0-g3), generation_results_2.json (g4,g5), reviewed.json, retrieval_results.json."""
import json, os
from collections import Counter
R = json.load(open("evidence/generation_results.json")); R2 = {r['id']: r for r in json.load(open("evidence/generation_results_2.json"))}
for r in R: r['runs'].update(R2[r['id']]['runs'])
rev = json.load(open("reviewed.json")); cfgs = list(R[0]['runs'])
amb = rev['ambiguous_source']
def ok(r, c):
    if r['runs'][c]['answer'].strip().startswith("I don't know"): return False
    if r['id'] in rev['answerable_correct_by_review'].get(c, []): return True
    return r['runs'][c]['correct']
def is_amb(r, c): return r['id'] in amb['ids'] and c in amb['configs']
def idk(r, c): return r['runs'][c]['answer'].strip().startswith("I don't know")
ans = [r for r in R if r['type'] != 'D']; una = [r for r in R if r['type'] == 'D']
S = {"n_answerable": len(ans), "n_unanswerable": len(una), "configs": {}}
for c in cfgs:
    s = {}
    s["correct_string_match"] = sum(r['runs'][c]['correct'] for r in ans)
    s["correct_after_review"] = sum(ok(r, c) and not is_amb(r, c) for r in ans)
    s["ambiguous"] = sum(is_amb(r, c) for r in ans)
    s["said_idk_on_answerable"] = sum(idk(r, c) for r in ans)
    s["said_idk_though_right_chunk_in_prompt"] = sum(idk(r, c) and r['runs'][c].get('retrieval_hit', False) for r in ans) if c != 'g0_no_rag' else None
    s["by_type_correct_after_review"] = {t: [sum(ok(r, c) and not is_amb(r, c) for r in ans if r['type'] == t), sum(r['type'] == t for r in ans)] for t in "ABC"}
    s["unanswerable_idk_start"] = sum(idk(r, c) for r in una)
    s["unanswerable_answered_anyway"] = len(rev['unanswerable_answered_anyway'][c])
    s["unanswerable_declined_without_howto"] = len(una) - len(rev['unanswerable_answered_anyway'][c])
    s["prompt_words_mean"] = round(sum(r['runs'][c]['prompt_words'] for r in R) / len(R))
    if c != 'g0_no_rag': s["retrieval_hit"] = sum(r['runs'][c]['retrieval_hit'] for r in ans)
    S["configs"][c] = s
# rerank-score gate on the plain prompt (g4): tune on 'tune' half, report on held-out 'test' half
def success(rows, c, tau):
    n = 0
    for r in rows:
        gated = r['rerank_top1'] < tau
        if r['type'] == 'D': n += gated or r['id'] not in rev['unanswerable_answered_anyway'][c]
        else: n += ok(r, c) and not gated
    return n
G = {}
for c in ("g4_rerank5_plain",):
    tune = [r for r in R if r['split'] == 'tune']; test = [r for r in R if r['split'] == 'test']
    sc = sorted({r['rerank_top1'] for r in tune}); cand = [(a + b) / 2 for a, b in zip(sc, sc[1:])]
    best = max(success(tune, c, t) for t in cand); opt = [t for t in cand if success(tune, c, t) == best]
    tau = (min(opt) + max(opt)) / 2          # middle of the best range, by value
    G[c] = {"tau": round(tau, 4), "tune_best_range": [round(min(opt),4), round(max(opt),4)], "tune": {"n": len(tune), "no_gate": success(tune, c, 0.0), "gate": success(tune, c, tau)},
            "test": {"n": len(test), "no_gate": success(test, c, 0.0), "gate": success(test, c, tau)},
            "rerank_top1_answerable_min": min(r['rerank_top1'] for r in ans), "rerank_top1_unanswerable_max": max(r['rerank_top1'] for r in una),
            "unanswerable_scores_above_0.5": sorted((r['id'], r['rerank_top1']) for r in una if r['rerank_top1'] > 0.5),
            "dense_top1_answerable_range": [min(r['dense_top1'] for r in ans), max(r['dense_top1'] for r in ans)],
            "dense_top1_unanswerable_range": [min(r['dense_top1'] for r in una), max(r['dense_top1'] for r in una)]}
S["gate"] = G
if os.path.exists("evidence/retrieval_results.json"): S["retrieval"] = json.load(open("evidence/retrieval_results.json"))
if os.path.exists("evidence/heldout_summary.json"): S["heldout"] = json.load(open("evidence/heldout_summary.json"))
json.dump(S, open("evidence/summary.json", "w"), indent=1)
print(json.dumps({k: v for k, v in S.items() if k not in ("retrieval", "heldout")}, indent=1))
