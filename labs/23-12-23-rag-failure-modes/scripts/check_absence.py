"""For each unanswerable question, count posts mentioning its key terms. 0 = absent; small counts = passing mentions only."""
import json
docs=[json.loads(l) for l in open("corpus/corpus.jsonl")]
terms={"main:redis sentinel":["sentinel"],"main:kafka streams state stores":["state store","ktable"],"main:spring cloud gateway":["spring cloud gateway","cloud gateway"],
"main:elasticsearch tls":["xpack.security","http.ssl"],"main:kotlin coroutines":["kotlin","coroutine"],"main:rabbitmq max message size":["max_message_size","max message size"],
"main:hibernate ehcache":["ehcache","second-level","second level"],"main:nginx limit_req":["limit_req","limit_conn"],"main:redis cluster":["cluster-enabled","redis cluster"],
"main:istio":["istio"],"main:alertmanager":["alertmanager"],"main:horizontalpodautoscaler":["horizontalpodautoscaler"],"main:mysql binlog":["binlog"],
"main:kafka tiered storage":["tiered storage"],"main:micrometer":["micrometer"],
"heldout:spring retry":["@retryable","spring retry"],"heldout:okta":["okta"],"heldout:dead letter":["dead letter","dead-letter"],"heldout:argocd":["argocd","sync wave"],
"heldout:ansible":["ansible"],"heldout:rabbitmq shovel":["shovel"],"heldout:nomad":["nomad"],"heldout:xreadgroup":["xreadgroup"]}
out={k:{t:sum(t in d["text"].lower() for d in docs) for t in ts} for k,ts in terms.items()}
json.dump(out,open("evidence/absence_check.json","w"),indent=1); print(json.dumps(out))
