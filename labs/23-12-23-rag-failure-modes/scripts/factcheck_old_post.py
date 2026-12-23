"""Re-run the toy example of 'Building RAG: A Hello World Example' with GGUF builds of the same two models
(nomic-embed-text v1.5 f16, gemma-3-1b-it Q4_K_M), served by llama-server instead of Ollama. Same text, same chunking
(split on '.'), same top-1 cosine retrieval, same prompt."""
import json, requests, numpy as np, subprocess, time, os, signal, sys
B = "/data/engines/llama.cpp-v1.1.1/build/bin/llama-server"; M = os.path.expanduser("~/lab/rag-failures/models/")
procs = [subprocess.Popen([B, "--host", "127.0.0.1", "--port", p, "--model", M + m, *a, "--n-gpu-layers", "99"],
         stdout=open(f"evidence/server_{p}.log","w"), stderr=subprocess.STDOUT)
         for p, m, a in [("18103", "nomic-embed-text-v1.5.f16.gguf", ["--embeddings", "--ctx-size", "2048"]),
                         ("18104", "gemma-3-1b-it-Q4_K_M.gguf", ["--ctx-size", "4096"])]]
try:
    for p in (18103, 18104):
        for _ in range(90):
            try:
                if requests.get(f"http://127.0.0.1:{p}/health", timeout=2).ok: break
            except Exception: pass
            time.sleep(1)
    full_text = """
The Apollo 11 mission launched on July 16, 1969. 
Neil Armstrong was the first person to walk on the moon. 
Buzz Aldrin joined him 19 minutes later. 
Michael Collins stayed in orbit in the command module. 
Michael Jackson also stayed at home, in his ship too.
The total duration of the lunar surface EVA was 2 hours and 31 minutes.
"""
    chunks = [c.strip() for c in full_text.split('.') if c.strip()]
    q = "Who stayed in the ship that was docked in the orbit?"
    def emb(t): return np.array(requests.post("http://127.0.0.1:18103/v1/embeddings", json={"input": t, "model": "x"}).json()["data"][0]["embedding"])
    res = {"chunks": chunks, "query": q}
    for label, dp, qp in [("no_prefix (as in the post)", "", ""), ("search_document/search_query prefixes", "search_document: ", "search_query: ")]:
        qv = emb(qp + q)
        sc = [float(np.dot(emb(dp + c), qv) / (np.linalg.norm(emb(dp + c)) * np.linalg.norm(qv))) for c in chunks]
        order = sorted(range(len(chunks)), key=lambda i: -sc[i])
        res[label] = [{"rank": r + 1, "score": round(sc[i], 4), "chunk": chunks[i]} for r, i in enumerate(order)]
    best = res["no_prefix (as in the post)"][0]["chunk"]
    prompt = f"\nUse this context to answer the question.\nContext: {best}\nQuestion: {q}\n"
    res["prompt"] = prompt; res["answers_temp0.8"] = []
    for _ in range(10):
        r = requests.post("http://127.0.0.1:18104/v1/chat/completions", json={"messages": [{"role": "user", "content": prompt}], "temperature": 0.8, "max_tokens": 200}).json()
        res["answers_temp0.8"].append(r["choices"][0]["message"]["content"])
    # no-RAG: what does the 1B model say without context?
    res["no_rag_answers_temp0.8"] = [requests.post("http://127.0.0.1:18104/v1/chat/completions", json={"messages": [{"role": "user", "content": q}], "temperature": 0.8, "max_tokens": 200}).json()["choices"][0]["message"]["content"] for _ in range(3)]
    json.dump(res, open("evidence/factcheck_old_post.json", "w"), indent=1)
    print(json.dumps(res, indent=1))
finally:
    for p in procs: p.send_signal(signal.SIGTERM)
