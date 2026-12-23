# RAG failure modes lab

Code and small result files behind the post
[RAG Failure Modes for Beginners: What Breaks After the Hello World Demo](https://datmt.com/ai-development/rag-failure-modes-after-hello-world/).

A plain Python and numpy RAG pipeline (chunk, embed, cosine top-k, optional rerank, prompt, generate), run over the 303 posts of datmt.com with llama.cpp servers on a local GPU box. No framework, no vector database.

## Layout

- `scripts/` the pipeline and the experiments, in this order: `build_corpus.py`, `servers.sh start`, `gen_questions.py`, `build_gold.py`, `run_retrieval.py`, `run_generation.py`, `run_generation2.py`, `gen_questions2.py`, `build_heldout.py`, `run_heldout.py`, `chunk_tokens.py`, `factcheck_old_post.py`, `check_absence.py`, then `analyze*.py`. `common.py` and `rag.py` are the library code.
- `data/` the 70-question main set (`gold.json`), the 28-question held-out set (`gold_heldout.json`), my hand labels for every answer the string matcher marked wrong and every answer to an unanswerable question (`reviewed*.json`), and the summaries the post's numbers come from.

## Running it

The scripts were run on one machine and still contain its layout: they expect `evidence/corpus.jsonl` (made by `build_corpus.py` from a checkout of the blog posts), an embedding server on port 18101, a reranker on 18102 and a chat model behind an OpenAI-compatible endpoint. `servers.sh` starts the first two from `LLAMA_SERVER` and `MODELS`; set the model file names inside it to your own. Expect to adjust paths and ports. I have not re-run the scripts from this folder after copying them here.

Models used: embeddinggemma-2 (UD-Q4_K_XL), Qwen3-Reranker-0.6B (Q8_0), and one generator, an abliterated Qwen4-35B-A3B, at temperature 0 with thinking off.

## What this does not show

One corpus, one embedding model, one generator; small question sets. The soft prompt was written after I saw the main-set results, so the held-out set is its fair test. Speed, larger corpora, multi-turn chat and prompt injection were not tested.
