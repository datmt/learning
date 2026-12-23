import json, re, requests, numpy as np
ROUTER = "http://127.0.0.1:8082/v1/chat/completions"
GEN_MODEL = "qwen4-35b-a3b-abliterated"
EMBED = "http://127.0.0.1:18101/v1/embeddings"
RERANK = "http://127.0.0.1:18102/v1/rerank"

def load_corpus(path="corpus.jsonl"):
    return [json.loads(l) for l in open(path)]

def norm(s):
    return re.sub(r'\s+', ' ', s.lower().replace('`', '').replace('**', '')).strip()

def chat(messages, max_tokens=1500, temperature=0.0, thinking=False):
    body = {"model": GEN_MODEL, "messages": messages, "max_tokens": max_tokens, "temperature": temperature,
            "chat_template_kwargs": {"enable_thinking": thinking}}
    r = requests.post(ROUTER, json=body, timeout=600).json()
    m = r["choices"][0]["message"]
    return (m.get("content") or "").strip(), r

def embed(texts, prefix=""):
    out = []
    for i in range(0, len(texts), 16):
        r = requests.post(EMBED, json={"model": "x", "input": [prefix + t for t in texts[i:i+16]]}, timeout=600).json()
        out += [d["embedding"] for d in r["data"]]
    a = np.array(out, dtype=np.float32)
    return a / np.linalg.norm(a, axis=1, keepdims=True)
