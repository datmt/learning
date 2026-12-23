"""How many tokens is a 'N-word' chunk? Tokenise every chunk with the embedding model's own tokenizer."""
import json, statistics, requests
from common import *
from rag import *
docs = load_corpus(); out = {}
for size in (100, 250, 500, 1000):
    toks = []
    for c in chunk_all(docs, size):
        r = requests.post("http://127.0.0.1:18101/tokenize", json={"content": DOC_PREFIX + c['text']}).json()
        toks.append((len(r["tokens"]), len(c['text'].split())))
    t = sorted(x[0] for x in toks); w = [x[1] for x in toks]
    out[size] = {"n_chunks": len(t), "tokens_median": t[len(t)//2], "tokens_p95": t[int(len(t)*.95)], "tokens_max": t[-1],
                 "chunks_over_2048_tokens": sum(x > 2048 for x in t), "chunks_over_8192_tokens": sum(x > 8192 for x in t),
                 "tokens_per_word_overall": round(sum(t) / sum(w), 2), "max_words_in_a_chunk": max(w),
                 "tokens_per_word_worst_chunk": round(max(a / max(b, 1) for a, b in toks if b >= 50), 2)}
    print(size, out[size], flush=True)
json.dump(out, open("evidence/chunk_tokens.json", "w"), indent=1)
