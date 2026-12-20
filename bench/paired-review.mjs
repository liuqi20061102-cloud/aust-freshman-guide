// Compare the same questions under the existing vector and hybrid rankings.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';

const read = name => readFileSync(new URL(name,import.meta.url),'utf8').trim();
const table = name => read(name).split('\n').map(line=>line.split('\t'));
const titles = JSON.parse(read('titles.json'));
const ids = titles.flatMap((title,id)=>title ? [id] : []);
const lexical = table('lexical.tsv').map(row=>row.map(Number));
const cosine = table('cosine.tsv').map(row=>row.map(Number));
const predictions = table('../results/predictions.tsv');
assert.deepEqual(predictions.shift(), ['group','query','target','lexical','vector','hybrid','gated']);
assert.equal(predictions.length,100);

function contribution(row,title) {
  const id=titles.indexOf(title), col=ids.indexOf(id);
  assert.ok(col>=0, title);
  const lex=lexical[row][col], sem=60*Math.max(0,cosine[row][id]);
  return {title, lexical:lex, cosine:cosine[row][id],
    weightedSemantic:Number(sem.toFixed(6)), total:Number((lex+sem).toFixed(6))};
}
const paired=[];
for (const [i,[group,query,target,,v,h]] of predictions.entries()) {
  if (target==='—') continue;
  const vector=v.split(' / '), hybrid=h.split(' / ');
  const vr=vector.indexOf(target)+1, hr=hybrid.indexOf(target)+1;
  paired.push({group,query,target,vectorRank:vr||null,hybridRank:hr||null,
    targetScore:contribution(i,target),
    vectorFirst:contribution(i,vector[0]),hybridFirst:contribution(i,hybrid[0])});
}
assert.equal(paired.length,90);
const count = predicate => paired.filter(predicate).length;
const gains = paired.filter(r=>r.vectorRank!==1 && r.hybridRank===1);
const losses = paired.filter(r=>r.vectorRank===1 && r.hybridRank!==1);
const hits = paired.filter(r=>r.vectorRank===null && r.hybridRank!==null);
const misses = paired.filter(r=>r.vectorRank!==null && r.hybridRank===null);
const summary={related:paired.length,
  vector:{hit1:count(r=>r.vectorRank===1),hit4:count(r=>r.vectorRank!==null)},
  hybrid:{hit1:count(r=>r.hybridRank===1),hit4:count(r=>r.hybridRank!==null)},
  firstGained:gains.length,firstLost:losses.length,
  top4Gained:hits.length,top4Lost:misses.length};
assert.equal(summary.hybrid.hit1-summary.vector.hit1,gains.length-losses.length);
assert.equal(summary.hybrid.hit4-summary.vector.hit4,hits.length-misses.length);
console.log(JSON.stringify({summary,firstGains:gains,firstLosses:losses,top4Gains:hits,top4Losses:misses},null,2));
