// 基于离线实验保存的候选排名复算指标，不发起模型请求。
import {readFile} from 'node:fs/promises';
import assert from 'node:assert/strict';
import {shouldUseSemantic} from '../retrieval.mjs';

const rows = JSON.parse(await readFile(new URL('../results/rankings.json',import.meta.url),'utf8'));
const positive = rows.filter(r => r.want.length);
const negative = rows.filter(r => !r.want.length);
const spoken = positive.filter(r => r.g === 'B 口语改述');
assert.deepEqual([positive.length, negative.length, spoken.length], [28,6,12]);

function measure(threshold) {
  // 只需最大余弦值即可重放 shouldUseSemantic 的决策。
  const select = r => shouldUseSemantic(new Map([['top', r.topCos]]), threshold)
    ? r.rawHybridTitles : r.lexTitles;
  const rank = r => select(r).slice(0,4).findIndex(title => r.want.includes(title)) + 1;
  const ranks = positive.map(rank);
  const hit1 = ranks.filter(x => x === 1).length;
  const hit4 = ranks.filter(Boolean).length;
  const mrr = (ranks.reduce((sum,x) => sum + (x ? 1/x : 0),0) / ranks.length).toFixed(3);
  const colloquial = spoken.filter(rank).length;
  const falseHits = negative.filter(r => select(r).length).length;
  const label = threshold === Infinity ? 'lexical' : threshold.toFixed(2);
  console.log([label,hit1+'/28',hit4+'/28',mrr,colloquial+'/12',falseHits+'/6'].join('\t'));
  return [hit4,colloquial,falseHits];
}

console.log('gate\tHit@1\tHit@4\tMRR@4\tspoken4\tfalse');
assert.deepEqual(measure(Infinity),[21,5,2]);
for (const t of [0,0.40,0.42,0.44,0.45,0.46,0.48,0.50,0.52]) {
  const result = measure(t);
  if (t === 0) assert.equal(result[2],6);
  if (t === 0.45) assert.deepEqual(result,[26,10,2]);
}
