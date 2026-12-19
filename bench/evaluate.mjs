// Recompute rankings from pre-truncation scores, without source text or model keys.
import {readFileSync} from 'node:fs';
import assert from 'node:assert/strict';
import {shouldUseSemantic} from '../retrieval.mjs';

const file = path => readFileSync(new URL(path,import.meta.url),'utf8').trim();
const matrix = path => file(path).split('\n').map(line=>line.split('\t').map(Number));
const lex = matrix('lexical.tsv');
const cos = matrix('cosine.tsv');
const titles = JSON.parse(file('titles.json'));
const ids = titles.flatMap((title,i)=>title ? [i] : []);
const cases = [];
let group;
for (const line of file('questions.txt').split('\n')) {
  if (!line.includes(' ')) {group = line; continue;}
  const id = line.slice(0,line.indexOf(' ')), q = line.slice(line.indexOf(' ')+1);
  if (id !== '-') assert.ok(titles[Number(id)]);
  cases.push({group,q,target:id==='-' ? -1 : Number(id)});
}
assert.deepEqual([cases.length,new Set(cases.map(c=>c.q)).size,ids.length,lex.length,cos.length],
                 [100,100,51,100,100]);
const groups = [...new Set(cases.map(c=>c.group))];
assert.deepEqual(groups.map(g=>cases.filter(c=>c.group===g).length),[30,25,15,10,10,10]);
const modes = ['lexical','vector','hybrid','gated'];
function top(i,mode) {
  const semantic = mode==='gated' ? shouldUseSemantic(new Map(cos[i].entries()),0.45) : mode!=='lexical';
  const ranked = ids.map((id,j)=>({
    id, score: (mode==='vector' ? 0 : lex[i][j]) + (semantic ? 60*Math.max(0,cos[i][id]) : 0)
  })).filter(x=>x.score>=5).sort((a,b)=>b.score-a.score);
  return ranked.filter(x=>x.score>=0.2*ranked[0].score).slice(0,4).map(x=>x.id);
}
const rows = cases.map((c,i)=>{
  assert.equal(lex[i].length,ids.length);
  assert.equal(cos[i].length,titles.length);
  assert.ok([...lex[i],...cos[i]].every(Number.isFinite));
  const predictions = modes.map(m=>top(i,m));
  return {...c,predictions};
});
if (process.argv.includes('--detail')) {
  console.log(['group','query','target',...modes].join('\t'));
  for (const {group,q,target,predictions} of rows) {
    console.log([group,q,titles[target]||'—',...predictions.map(p=>p.map(id=>titles[id]).join(' / ')||'—')].join('\t'));
  }
} else {
  console.log('group\tmethod\thit@1\thit@4\tMRR@4\tfalse positives');
  for (const g of ['全部',...groups]) {
    const set = rows.filter(r=>g==='全部'||r.group===g);
    for (const [i,mode] of modes.entries()) {
      const ranks = set.filter(c=>c.target>=0).map(c=>c.predictions[i].indexOf(c.target)+1);
      const neg = set.filter(c=>c.target<0);
      const count = n => ranks.length ? n+'/'+ranks.length : '—';
      console.log([g,mode,count(ranks.filter(x=>x===1).length),count(ranks.filter(Boolean).length),
        ranks.length ? (ranks.reduce((n,r)=>n+(r?1/r:0),0)/ranks.length).toFixed(3) : '—',
        neg.length ? neg.filter(c=>c.predictions[i].length).length+'/'+neg.length : '—'].join('\t'));
    }
  }
}
