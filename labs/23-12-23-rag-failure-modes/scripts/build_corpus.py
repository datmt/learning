"""Turn the blog's markdown files into corpus.jsonl (one doc per post): id, title, path, text."""
import glob, json, re, sys, os
root = sys.argv[1]; out = sys.argv[2]
docs = []
for f in sorted(glob.glob(os.path.join(root, '**/*.md'), recursive=True)):
    t = open(f, encoding='utf-8').read()
    m = re.match(r'^---\n(.*?)\n---\n', t, re.S)
    fm, body = (m.group(1), t[m.end():]) if m else ('', t)
    title = (re.search(r'^title:\s*"?(.*?)"?\s*$', fm, re.M) or [None, os.path.basename(f)])[1].replace('\\"', '"')
    body = re.sub(r'!\[[^\]]*\]\([^)]*\)', '', body)      # drop image refs
    body = re.sub(r'\n{3,}', '\n\n', body).strip()
    docs.append({"id": os.path.relpath(f, root), "title": title, "text": body})
with open(out, 'w') as fh:
    for d in docs: fh.write(json.dumps(d) + '\n')
print(len(docs), "docs,", sum(len(d['text'].split()) for d in docs), "words")
