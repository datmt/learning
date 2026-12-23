"""Assemble gold.json: curated questions + verified facts. Every fact must appear verbatim in its source post.
A = natural-language questions (drafted by the local LLM, picked and checked by me)
B = questions containing an exact identifier / error string
C = two facts needed, from distant parts of one post
D = unanswerable: topic is NOT in the blog (checked by searching the corpus)"""
import json, random
from common import norm
docs = json.load(open("evidence/corpus.jsonl")) if False else [json.loads(l) for l in open("evidence/corpus.jsonl")]
byid = {d['id']: d for d in docs}
def find(sub): 
    m = [d for d in docs if sub in d['id']]; assert len(m) == 1, (sub, len(m)); return m[0]['id']
drafts = json.load(open("evidence/question_drafts.json"))
A_IDX = [3,14,17,20,22,23,25,30,31,33,34,38,39,41,47,49,50,55,56,64,67,68,78,79,80,81,86,87,91,93,95,96,100,103, 94,108,72]
gold = []
for i in A_IDX:
    x = drafts[i]; gold.append({"type": "A", "question": x['question'], "facts": [x['key_fact']], "doc": x['doc']})
B = [
 ("fix-error-gpgme", "pacman says 'error: GPGME error: No data' and 'failed to synchronize all databases'. How do I fix it?", "pacman-key --init"),
 ("fix-403-forbidden", "I get 403 Forbidden when my Keycloak service account client creates users. Which role is missing?", "user-management"),
 ("how-to-fix-openvpn", "OpenVPN fails with 'option_error: sorry, unsupported options present in configuration'. Which option was the culprit?", "ncp-disabled"),
 ("fix-angular-404", "My Angular app returns 404 on page reload behind Nginx. Which location block fixes it?", "try_files $uri $uri/ /index.html"),
 ("fix-obs-only", "OBS Display Capture shows only part of my high resolution screen. How do I fix it?", "Fit To screen"),
 ("fixing-exec-format", "I get 'exec format error' running a Docker image built for ARM on an Intel machine. Which image registers the QEMU emulators?", "tonistiigi/binfmt"),
 ("create-a-kafka-cluster-with-docker", "What does the CONNECT_VALUE_CONVERTER setting use in the Kafka cluster docker compose setup?", "org.apache.kafka.connect.json.JsonConverter"),
 ("clm-8b-system-one", "Where does clm-serve download its checkpoint to on first start?", "~/.cache/clm/CLM_v0.1-8B.pt"),
 ("add-cors-configure", "What is the CORS_ALLOWED_ORIGINS default in the Spring Boot CORS configuration?", "localhost:5173"),
 ("oauth-2-0-extensibility", "In the OAuth introspection demo, why is the tok_stranger token rejected?", "sub/client_id not authorized for this client"),
 ("spring-cloud-config-server", "What is spring.cloud.config.server.native.search-locations set to in the Config Server example?", "classpath:/config"),
 ("how-to-fix-developer-error", "Firebase Google login on Android fails with Developer Error code 10. What do I need to add in the Firebase console?", "SHA1"),
 ("using-transaction-with-jdbc", "In which class is the DataSourceTransactionManager bean configured?", "AppConfig"),
]
for sub, q, f in B: gold.append({"type": "B", "question": q, "facts": [f], "doc": find(sub)})
C = [
 ("thread-pool-sizing", "In the Java thread pool sizing benchmark, how many logical cores did the test machine have, and what CPU-bound throughput did pool size 8 reach?", ["16 logical cores", "15,420"]),
 ("thread-pool-sizing", "What formula does the thread pool sizing post give for I/O-bound pools, and what throughput did the CPU-bound test reach with a single thread?", ["wait_time / compute_time", "2,583"]),
 ("ssd-benchmarking", "In the fio SSD benchmark, which I/O engine was used and what was the sequential read throughput in MiB/s?", ["libaio", "6360 MiB/s"]),
 ("ssd-benchmarking", "In the fio SSD benchmark, what does --direct=1 do and how many read IOPS did the mixed 70/30 test reach?", ["bypass the page cache", "76.6k read"]),
 ("llm-memory-requirements", "In the LLM memory post, how many parameters does Qwen3-8B have, and how many bytes per element does the calculator assume for a q8_0 KV cache?", ["8.19 B parameters", "34 / 32"]),
]
for sub, q, f in C: gold.append({"type": "C", "question": q, "facts": f, "doc": find(sub)})
D = ["How do I configure Redis Sentinel for automatic failover?",
 "How do I use Kafka Streams state stores with changelog topics?",
 "How do I set up rate limiting in Spring Cloud Gateway?",
 "How do I enable TLS for the HTTP layer in Elasticsearch 8?",
 "How do I use Kotlin coroutines with Spring WebFlux?",
 "What is the default maximum message size in RabbitMQ?",
 "How do I configure Hibernate's second-level cache with Ehcache?",
 "How do I limit requests per IP with limit_req in Nginx?",
 "How do I create a Redis Cluster with cluster-enabled yes?",
 "How do I configure Istio traffic splitting between two versions of a service?",
 "How do I write a Prometheus Alertmanager rule for high JVM heap usage?",
 "How do I scale pods with a Kubernetes HorizontalPodAutoscaler on custom metrics?",
 "How do I enable MySQL binary logging for replication?",
 "How do I configure Kafka tiered storage?",
 "How do I add Micrometer tracing with Zipkin to a Spring Boot app?"]
for q in D: gold.append({"type": "D", "question": q, "facts": [], "doc": None})
# verification
bad = 0
for g in gold:
    if g['type'] == 'D': continue
    text = norm(byid[g['doc']]['text'])
    g['facts_in_doc'] = all(norm(f) in text for f in g['facts'])
    g['n_docs_with_all_facts'] = sum(all(norm(f) in norm(d['text']) for f in g['facts']) for d in docs)
    if g['type'] == 'C':
        pos = [text.find(norm(f)) for f in g['facts']]; g['span_chars'] = abs(pos[0] - pos[1])
    if not g['facts_in_doc']: bad += 1; print("NOT VERBATIM:", g)
random.seed(11)
for t in "ABCD":
    ix = [i for i, g in enumerate(gold) if g['type'] == t]; random.shuffle(ix)
    for j, i in enumerate(ix): gold[i]['split'] = 'tune' if j % 2 == 0 else 'test'
for i, g in enumerate(gold): g['id'] = i
json.dump(gold, open("evidence/gold.json", "w"), indent=1)
from collections import Counter
print(len(gold), Counter(g['type'] for g in gold), Counter((g['type'], g['split']) for g in gold), "unverbatim:", bad)
print("C spans:", [g['span_chars'] for g in gold if g['type'] == 'C'])
print("docs per fact (A/B):", Counter(g['n_docs_with_all_facts'] for g in gold if g['type'] in 'AB'))
