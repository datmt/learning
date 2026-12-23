import json
H = json.load(open("evidence/heldout_results.json")); rev = json.load(open("reviewed_heldout.json")); TAU = json.load(open("evidence/summary.json"))["gate"]["g4_rerank5_plain"]["tau"]
A = [h for h in H if h['type'] == 'A']; D = [h for h in H if h['type'] == 'D']
def good(h, c):
    r = h['runs'][c]
    return (r['correct'] or h['id'] in rev['answerable_correct_by_review'].get(c, [])) and not r['idk_start']
S = {"n_answerable": len(A), "n_unanswerable": len(D), "gate_tau_frozen_from_main_tune_half": TAU, "configs": {}}
for c in H[0]['runs']:
    s = {"correct_string_match": sum(h['runs'][c]['correct'] for h in A), "correct_after_review": sum(good(h, c) for h in A),
         "said_idk_on_answerable": sum(h['runs'][c]['idk_start'] for h in A),
         "unanswerable_idk_start": sum(h['runs'][c]['idk_start'] for h in D),
         "unanswerable_answered_anyway": len(rev['unanswerable_answered_anyway'][c])}
    if c != "g0_no_rag": s["retrieval_hit"] = sum(h['runs'][c]['retrieval_hit'] for h in A)
    S["configs"][c] = s
c = "g4_rerank5_plain"
S["gate_on_g4"] = {"answerable_gated_away": sum(h['rerank_top1'] < TAU for h in A),
                   "unanswerable_gated": sum(h['rerank_top1'] < TAU for h in D),
                   "unanswerable_answered_anyway_after_gate": sum((h['rerank_top1'] >= TAU) and h['id'] in rev['unanswerable_answered_anyway'][c] for h in D)}
S["rerank_top1"] = {"answerable_min": min(h['rerank_top1'] for h in A), "unanswerable_max": max(h['rerank_top1'] for h in D),
                    "unanswerable_scores": {h['id']: h['rerank_top1'] for h in D}}
json.dump(S, open("evidence/heldout_summary.json", "w"), indent=1); print(json.dumps(S, indent=1))
