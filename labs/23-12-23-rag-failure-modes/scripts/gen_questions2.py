"""Draft question candidates with the local LLM. Each must carry a key_fact that is a verbatim string of the source post.
Drafts are only drafts: gold.json is curated by hand afterwards."""
import json, random, re, sys
from common import *
docs = load_corpus()
random.seed(99)
used = {g['doc'] for g in json.load(open('evidence/gold.json')) if g['doc']} | {x['doc'] for x in json.load(open('evidence/question_drafts.json'))}
pool = [d for d in docs if 250 <= len(d['text'].split()) <= 2500 and 'rag' not in d['id'] and d['id'] not in used]
sample = random.sample(pool, 45)
PROMPT = """Below is a technical blog post. Write ONE question that a developer could type into a search box, whose answer is a single concrete fact stated in the post (a number, a flag, a name, a command, a value).
Rules:
- The question must make sense on its own: name the tool/library/topic. Never write "the post", "the article", "the author" or "the text".
- key_fact: 1-6 words copied EXACTLY (same characters) from the post, which is the answer.
- Reply with JSON only: {"question": "...", "key_fact": "..."}

TITLE: %s

%s"""
import os; os.makedirs("evidence", exist_ok=True)
out = []
for d in sample:
    body = d['text'][:7000]
    txt, r = chat([{"role": "user", "content": PROMPT % (d['title'], body)}], max_tokens=300)
    m = re.search(r'\{.*\}', txt, re.S)
    try: j = json.loads(m.group(0))
    except Exception: print("bad json", d['id'], txt[:80]); continue
    kf = j.get("key_fact", "")
    ok = bool(kf) and norm(kf) in norm(d['text'])
    n_docs = sum(norm(kf) in norm(x['text']) for x in docs) if ok else 0
    out.append({"doc": d['id'], "question": j.get("question", ""), "key_fact": kf, "verbatim": ok, "docs_containing_key_fact": n_docs})
    print(len(out), ok, n_docs, '|', j.get("question", "")[:90], '=>', kf)
json.dump(out, open("evidence/question_drafts_heldout.json", "w"), indent=1)
