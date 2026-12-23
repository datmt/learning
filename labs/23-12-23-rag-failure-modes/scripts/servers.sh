#!/usr/bin/env bash
# usage: servers.sh start|stop   (own throwaway servers on spare ports; never touches the router on :8082)
B=${LLAMA_SERVER:-llama-server}
M=${MODELS:-./models}   # folder holding the two GGUF files
D=${WORKDIR:-.}; mkdir -p $D/logs
case $1 in
start)
  $B --host 127.0.0.1 --port 18101 --model $M/unsloth--embeddinggemma-2-GGUF/embeddinggemma-2-UD-Q4_K_XL.gguf \
     --embeddings --pooling mean --ctx-size 16384 -b 16384 -ub 16384 --parallel 1 --n-gpu-layers 99 --flash-attn on \
     > $D/logs/embed.log 2>&1 & echo $! > $D/embed.pid
  $B --host 127.0.0.1 --port 18102 --model $M/ggml-org--Qwen3-Reranker-0.6B-GGUF/qwen3-reranker-0.6b-q8_0.gguf \
     --reranking --ctx-size 16384 -b 16384 -ub 16384 --parallel 1 --n-gpu-layers 99 --flash-attn on \
     > $D/logs/rerank.log 2>&1 & echo $! > $D/rerank.pid
  for p in 18101 18102; do for i in $(seq 1 60); do curl -sf localhost:$p/health >/dev/null && break; sleep 2; done; done
  echo started $(cat $D/embed.pid) $(cat $D/rerank.pid);;
stop)
  for f in embed rerank; do [ -f $D/$f.pid ] && kill $(cat $D/$f.pid) 2>/dev/null; rm -f $D/$f.pid; done; echo stopped;;
esac
