"""Held-out set: questions from posts NOT used in gold.json, written after all prompts/thresholds were fixed."""
import json
from common import norm
docs = [json.loads(l) for l in open("evidence/corpus.jsonl")]; byid = {d['id']: d for d in docs}
dr = json.load(open("evidence/question_drafts_heldout.json"))
A_IDX = [0,1,6,7,14,15,16,18,19,24,25,26,27,29,30,32,36,38,39,44]
H = [{"type": "A", "question": dr[i]['question'], "facts": [dr[i]['key_fact']], "doc": dr[i]['doc']} for i in A_IDX]
D = [("How do I configure @Retryable with exponential backoff in Spring Retry?", ["@retryable", "spring retry"]),
     ("How do I set up Okta as the OIDC provider for a Spring Boot resource server?", ["okta"]),
     ("How do I configure a dead letter exchange in RabbitMQ?", ["dead letter", "dead-letter", "x-dead-letter"]),
     ("How do I use ArgoCD sync waves to order Kubernetes deployments?", ["argocd", "sync wave"]),
     ("How do I write an Ansible playbook with handlers to restart Nginx?", ["ansible"]),
     ("How do I configure the RabbitMQ Shovel plugin to move messages between brokers?", ["shovel"]),
     ("How do I schedule a HashiCorp Nomad batch job?", ["nomad"]),
     ("How do I read from a Redis Stream with XREADGROUP?", ["xreadgroup"])]
for q, terms in D:
    n = {t: sum(t in d['text'].lower() for d in docs) for t in terms}; assert sum(n.values()) == 0, (q, n)
    H.append({"type": "D", "question": q, "facts": [], "doc": None})
for i, h in enumerate(H):
    h['id'] = 1000 + i
    if h['type'] == 'A':
        assert norm(h['facts'][0]) in norm(byid[h['doc']]['text']), h
        h['n_docs_with_fact'] = sum(norm(h['facts'][0]) in norm(d['text']) for d in docs)
used = {json.loads(l)['doc'] for l in []}
g = {x['doc'] for x in json.load(open("evidence/gold.json")) if x['doc']}
assert not ({h['doc'] for h in H if h['doc']} & g), "held-out doc overlaps the main gold set"
json.dump(H, open("evidence/gold_heldout.json", "w"), indent=1); print(len(H), "held-out questions OK")
