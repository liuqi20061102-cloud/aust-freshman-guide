"""Optional CPU scoring. Use a private input from prepare.mjs and local model files."""
import json
from pathlib import Path
import sys
from time import perf_counter
import statistics
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

data = json.loads(Path(sys.argv[1]).read_text())
folder = Path(sys.argv[2])
tok = Tokenizer.from_file(str(folder / 'tokenizer.json'))
tok.enable_truncation(max_length=512)
opts = ort.SessionOptions()
opts.intra_op_num_threads = 4
model = ort.InferenceSession(str(folder / 'sentence_transformers_int8.onnx'),
                             sess_options=opts, providers=['CPUExecutionProvider'])


def encode(text):
    ids = np.array([tok.encode(text).ids], dtype=np.int64)
    inputs = {'input_ids': ids, 'attention_mask': np.ones_like(ids)}
    vec = model.run(['sentence_embedding'], inputs)[0][0]
    return vec / np.linalg.norm(vec)


def build(docs, cache):
    start = perf_counter()
    result = {}
    count = 0
    for doc in docs:
        key = doc['key'], doc['hash']
        if key not in cache:
            count += 1
            result[key] = encode(doc['text'])
        else:
            result[key] = cache[key]
    return result, count, round(1000 * (perf_counter() - start), 2)


docs = data['docs']
encode('预热')
base, n, initial_ms = build(docs, {})
changed = docs.copy()
changed[10] = data['change']
full, nf, full_ms = build(changed, {})
inc, ni, inc_ms = build(changed, base)
assert (n,nf,ni) == (61,61,1) and full.keys() == inc.keys()
for key in full:
    np.testing.assert_allclose(full[key],inc[key],atol=1e-5)
deleted, nd, delete_ms = build(docs[:-1], base)
assert nd == 0 and list(deleted) == list(base)[:-1]
print(dict(initial_ms=initial_ms,full_ms=full_ms,incremental_ms=inc_ms,delete_ms=delete_ms),flush=True)
matrix = np.stack(list(base.values()))
cos, times = [], []
for q in data['questions']:
    start = perf_counter()
    vec = encode('Represent this sentence for searching relevant passages: ' + q)
    cos.append((matrix @ vec).round(6).tolist())
    times.append(1000 * (perf_counter()-start))
out = Path(__file__).resolve().parent
for filename, rows in [('lexical',data['lex']),('cosine',cos)]:
    with (out / (filename + '.tsv')).open('w') as f:
        for row in rows:
            print(*(round(x,6) for x in row),sep='\t',file=f)
info = dict(model='Xenova/bge-m3 INT8',threads=4,maxTokens=512,
            initial_ms=initial_ms,full_ms=full_ms,incremental_ms=inc_ms,
            full_count=nf,incremental_count=ni,deletion_ms=delete_ms,remaining=len(deleted),
            query_vector_mean_ms=round(statistics.mean(times),3),
            query_vector_ms=[round(t,3) for t in times])
(out / '../results/cpu.json').write_text(json.dumps(info,indent=2)+'\n')
(out / 'titles.json').write_text(json.dumps([d['title'] if d['searchable'] else None for d in docs],
                                           indent=2,ensure_ascii=False)+'\n')
print('questions',len(times),'mean ms', info['query_vector_mean_ms'])
