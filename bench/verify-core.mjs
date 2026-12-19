// Optional check with the original authorized data. No text is exported.
import assert from 'node:assert/strict';
import {performance} from 'node:perf_hooks';
import {readFileSync} from 'node:fs';
import {semanticKey} from '../embed.mjs';
import {setArticles, retrieve, fuseScores, shouldUseSemantic} from '../retrieval.mjs';

const lines = name => readFileSync(new URL(name,import.meta.url),'utf8').trim().split('\n');
const articles = JSON.parse(readFileSync(process.argv[2])).categories.flatMap(c=>c.articles);
setArticles(articles);
const cases = lines('../results/predictions.tsv').slice(1).map(line=>line.split('\t'));
const vectors = lines('cosine.tsv').map(line=>new Map(line.split('\t').map((v,i)=>
  [semanticKey(articles[i].categorySlug,articles[i].slug), Number(v)])));
const avgEncode = JSON.parse(lines('../results/cpu.json').join('\n')).query_vector_mean_ms;
const operations = [
  q=>retrieve(q),
  (_,scores)=>articles.filter(a=>a.retrievable!==false).map(a=>({
    title:a.title,score:60*Math.max(0,scores.get(semanticKey(a.categorySlug,a.slug)))
  })).filter(a=>a.score>=5).sort((a,b)=>b.score-a.score)
    .filter((a,i,all)=>a.score>=0.2*all[0].score).slice(0,4),
  (q,scores)=>fuseScores(q,scores,60),
  (q,scores)=>shouldUseSemantic(scores,0.45)?fuseScores(q,scores,60):retrieve(q)
];
console.log('mode\tqueries\tmean_search_ms\tmean_encode_cos_ms\tsum_ms');
for (const [k,op] of operations.entries()) {
  for (const [i,row] of cases.entries()) {
    assert.equal(op(row[1],vectors[i]).map(x=>x.title).join(' / ')||'—',row[3+k]);
  }
  const start = performance.now();
  for (let round=0;round<3;round++) {
    for (const [i,row] of cases.entries()) op(row[1],vectors[i]);
  }
  const ms = (performance.now()-start)/(cases.length*3);
  const vector = k===0 ? 0 : avgEncode;
  console.log([['lexical','vector','hybrid','gated'][k],cases.length,ms.toFixed(3),vector,(ms+vector).toFixed(3)].join('\t'));
}
