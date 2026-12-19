import {readFile,writeFile,mkdtemp,rm} from 'node:fs/promises';
import {join} from 'node:path';
import {tmpdir} from 'node:os';

import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import { fixtures } from '../fixtures.mjs';
const temp=await mkdtemp(join(tmpdir(),'index-verify-'));
process.env.APP_ENV_FILE=join(temp,'no-env');
const {buildEmbeddings}=await import('../build-embeddings.mjs');
const contentFile=join(temp,'content.json'), shared=join(temp,'initial.json');
const data=fixtures();
const docs=data.categories.flatMap(c=>c.articles);
assert.equal(docs.length,61);
const log=console.log; console.log=()=>{};
const model='BAAI/bge-m3';
async function run(name,force=false){
  const outputFile=join(temp,name);
  const sizes=[];
  const res=await buildEmbeddings({contentFile,outputFile,model,force,apiKey:'mock',baseUrl:'https://mock.invalid',
    fetchImpl:async(_,opts)=>{
      const {input}=JSON.parse(opts.body);sizes.push(input.length);
      return {ok:true,json:async()=>({data:input.map((s,index)=>({index,embedding:[...createHash('sha256').update(s).digest()]}))})};
    }});
  assert.equal(res.pending,sizes.reduce((a,b)=>a+b,0));
  return {result:JSON.parse(await readFile(outputFile,'utf8')).articles,requests:sizes.length,pending:res.pending,reused:res.reused};
}
try{
  await writeFile(contentFile,JSON.stringify(data));
  const initial=await run('initial.json');
  await run('warm.json',true);
  const warm=await run('warm.json');
  assert.equal(warm.requests,0);
  const original=await readFile(shared);
  let count=0;
  for (const doc of docs){
    const saved=doc.searchText;
    doc.searchText=(saved||'')+'（离线测试修改）';
    await writeFile(contentFile,JSON.stringify(data));
    doc.searchText=saved;
    await writeFile(join(temp,'incremental.json'),original);
    const full=await run('full.json',true),inc=await run('incremental.json');
    assert.deepEqual(full.result,inc.result);
    assert.deepEqual([full.requests,full.pending,inc.requests,inc.pending,inc.reused],[8,61,1,1,60]);
    count++;
  }
  log(JSON.stringify({mode:'offline deterministic mock',n:docs.length,changedPerTrial:1,batchSize:8,trials:count,identicalArticleOutputs:count,full:{batchCalls:initial.requests,embedded:initial.pending},incremental:{batchCalls:1,embedded:1,reused:60},unchanged:{batchCalls:warm.requests},realNetworkRequests:0},null,2));
}finally{
  console.log=log;
  await rm(temp,{recursive:true,force:true});
}
