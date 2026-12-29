#!/usr/bin/env python3
"""Runs on the lab machine against the Spring Boot app on :18095 (talking to the Postgres container from lab fts-01)."""
import json, time, statistics, threading, http.client, urllib.parse, os
H = '127.0.0.1'; PORT = 18095
def get(path, conn=None):
    c = conn or http.client.HTTPConnection(H, PORT, timeout=120)
    t = time.perf_counter(); c.request('GET', path); r = c.getresponse(); body = r.read()
    ms = (time.perf_counter() - t) * 1000
    if conn is None: c.close()
    return r.status, body.decode('utf8', 'replace'), ms
def q(**kw): return '/search?' + urllib.parse.urlencode(kw)
R = {}
R['db_info'] = json.loads(get('/db-info')[1]); print(R['db_info'], flush=True)

# A. what a user can type: three parsers, hostile inputs
inputs = ['volcano', 'volcano eruption', '"volcanic eruption"', 'volcano -lava', 'volcano OR river', 'volcano &', '"unclosed quote',
          "O'Brien", 'c++', '(((', 'a:b', '!!!', '']
R['inputs'] = []
for text in inputs:
    row = {'q': text}
    for parser in ('plain', 'websearch', 'raw'):
        st, body, ms = get(q(q=text, parser=parser, size=3))
        try: j = json.loads(body)
        except Exception: j = {}
        row[parser] = {'status': st, 'hits': len(j.get('hits', [])), 'first': (j.get('hits') or [{}])[0].get('title'),
                       'error': None if st == 200 else (j.get('message') or j.get('error') or body[:100])}
    R['inputs'].append(row); print(row, flush=True)

# B. query config different from the one the stored column was built with
R['config'] = {}
for word in ('running', 'volcano', 'runners'):
    for cfg in ('english', 'simple'):
        st, body, ms = get(q(q=word, config=cfg, count='true', size=1)); j = json.loads(body)
        R['config'][f'{word}/{cfg}'] = j['total']; print('config', word, cfg, j['total'], flush=True)

# C. highlight variants, client-side time through HTTP, median of 5 (first call dropped)
def timed(path, n=5):
    get(path); xs = [get(path) for _ in range(n)]
    return {'client_ms_median': round(statistics.median(x[2] for x in xs), 1),
            'server_ms_median': statistics.median(json.loads(x[1])['tookMs'] for x in xs)}
R['highlight'] = {}
for word in ('volcano', 'river'):
    for hl in ('none', 'inline', 'after'):
        R['highlight'][f'{word}/{hl}'] = timed(q(q=word, highlight=hl)); print('highlight', word, hl, R['highlight'][f'{word}/{hl}'], flush=True)
st, body, ms = get(q(q='volcano', highlight='after', size=2)); R['highlight_sample'] = json.loads(body)['hits']

# D. pagination and the total count (river: 87,949 matches)
R['paging'] = {}
for pg in (0, 10, 100, 1000, 8000):
    R['paging'][f'page{pg}'] = timed(q(q='river', page=pg), n=3); print('page', pg, R['paging'][f'page{pg}'], flush=True)
R['paging']['page0_with_count'] = timed(q(q='river', count='true'), n=3); print('count', R['paging']['page0_with_count'], flush=True)
st, body, ms = get(q(q='river', page=8000)); R['paging']['page8000_first_title'] = (json.loads(body)['hits'] or [{}])[0].get('title')

# E. concurrency: N client threads, keep-alive connections, fixed duration
def load(path, conc, secs=15):
    lat, errs, stop = [], [0], time.time() + secs
    def worker():
        c = http.client.HTTPConnection(H, PORT, timeout=120)
        while time.time() < stop:
            st, _, ms = get(path, c)
            if st != 200: errs[0] += 1
            lat.append(ms)
        c.close()
    ths = [threading.Thread(target=worker) for _ in range(conc)]
    t0 = time.time(); [t.start() for t in ths]; [t.join() for t in ths]; el = time.time() - t0
    lat.sort()
    return {'conc': conc, 'requests': len(lat), 'req_per_s': round(len(lat)/el, 1), 'p50_ms': round(lat[len(lat)//2], 1),
            'p95_ms': round(lat[int(len(lat)*0.95)], 1), 'errors': errs[0]}
R['load'] = {}
for word, concs in (('sourdough', (1, 10, 50)), ('volcano', (1, 10, 50)), ('river', (1, 10))):
    for c in concs:
        R['load'][f'{word}/{c}'] = load(q(q=word), c); print('load', word, c, R['load'][f'{word}/{c}'], flush=True)
json.dump(R, open('results/experiments.json', 'w'), indent=1)
