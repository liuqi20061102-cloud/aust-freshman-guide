import { fixtures } from '../fixtures.mjs';
// 语义检索端到端集成测试：启动本地 server.mjs，用 mock 同时扮演向量接口和 DeepSeek。
//
// 用法：node tests/semantic-integration.test.mjs
//
//
// 关键用例：'zqvopaquequery' 在合成 61 篇里字面得分为 0，
// 只有语义向量能把它指向「缴费、选宿舍」——这正是加语义检索要解决的问题。

import http from 'node:http';
import { spawn } from 'node:child_process';
import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const appRoot = path.resolve(here, '..');
const MOCK_PORT = 4402;
const APP_PORT = 4403;

let passed = 0;
const failures = [];

function check(name, condition, detail = '') {
  if (condition) {
    passed += 1;
    console.log(`PASS  ${name}`);
  } else {
    failures.push({ name, detail });
    console.log(`FAIL  ${name}${detail ? `\n      ${detail}` : ''}`);
  }
}

const state = {
  lastSystemPrompt: '',
  embeddingCalls: [],
  failEmbeddings: false,
  lowSimilarity: false,
  chatCalls: 0
};

// ---- mock：按路径分别扮演 SiliconFlow /v1/embeddings 与 DeepSeek /chat/completions ----
const mock = http.createServer((req, res) => {
  let body = '';
  req.on('data', chunk => { body += chunk; });
  req.on('end', () => {
    let parsed = {};
    try { parsed = JSON.parse(body); } catch { /* 忽略 */ }

    if (req.url === '/v1/embeddings') {
      state.embeddingCalls.push({ input: parsed.input, model: parsed.model });
      if (state.failEmbeddings) {
        res.writeHead(500, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ error: 'mock embedding failure' }));
        return;
      }
      // 正常：query 向量 = [1, 0]，只有目标文章与它余弦为 1。
      // lowSimilarity：返回 [0, 0, 1]，与所有 2 维文档向量正交，余弦全为 0，
      // 用来验证余弦闸门会把无关提问退回纯字面。
      const vector = state.lowSimilarity ? [0, 0, 1] : [1, 0];
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ data: [{ index: 0, embedding: vector }] }));
      return;
    }

    if (req.url === '/chat/completions') {
      state.chatCalls += 1;
      state.lastSystemPrompt = parsed?.messages?.[0]?.content || '';
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ choices: [{ message: { content: '（语义集成测试固定回答）' } }] }));
      return;
    }

    res.writeHead(404);
    res.end();
  });
});

function listen(server, port) {
  return new Promise((resolve, reject) => {
    server.once('error', reject);
    server.listen(port, '127.0.0.1', resolve);
  });
}

async function waitReady(url, tries = 50) {
  for (let i = 0; i < tries; i += 1) {
    try {
      const res = await fetch(url);
      if (res.ok) return true;
    } catch { /* 还没起来 */ }
    await new Promise(resolve => setTimeout(resolve, 200));
  }
  return false;
}

async function ask(message) {
  const res = await fetch(`http://127.0.0.1:${APP_PORT}/api/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ message })
  });
  return { status: res.status, data: await res.json() };
}

async function main() {
  const tmpDir = await mkdtemp(path.join(os.tmpdir(), 'aust-sem-int-'));
  const vectorFile = path.join(tmpDir, 'vectors.json');

  // 用合成 61 篇的 key 生成向量文件：只有「缴费、选宿舍」与 query 同向。
  const content = fixtures();
  const allArticles = content.categories.flatMap(category => category.articles);
  const target = allArticles.find(a => a.title === '缴费、选宿舍');
  const TARGET_KEY = `${target.categorySlug}::${target.slug}`;
  await writeFile(vectorFile, JSON.stringify({
    version: 1,
    model: 'BAAI/bge-m3',
    count: allArticles.length,
    dimensions: 2,
    articles: allArticles.map(article => {
      const key = `${article.categorySlug}::${article.slug}`;
      return {
        key,
        categorySlug: article.categorySlug,
        slug: article.slug,
        hash: 'integration',
        vector: key === TARGET_KEY ? [1, 0] : [0, 1]
      };
    })
  }));
  check('向量文件覆盖合成 61 篇且含目标文章',
    allArticles.length === 61 && allArticles.some(a => `${a.categorySlug}::${a.slug}` === TARGET_KEY),
    `实际 ${allArticles.length} 篇`);

  await listen(mock, MOCK_PORT);

  const child = spawn(process.execPath, ['server.mjs'], {
    cwd: appRoot,
    env: {
      PORT: String(APP_PORT),
      HOST: '127.0.0.1',
      SILICONFLOW_API_KEY: 'integration-test',
      SILICONFLOW_BASE_URL: `http://127.0.0.1:${MOCK_PORT}`,
      EMBEDDINGS_FILE: vectorFile,
      DEEPSEEK_API_KEY: 'integration-test',
      DEEPSEEK_BASE_URL: `http://127.0.0.1:${MOCK_PORT}`,
      RATE_LIMIT_PER_MIN: '100',
      GLOBAL_RATE_LIMIT_PER_MIN: '100'
    },
    stdio: 'ignore'
  });

  try {
    const ready = await waitReady(`http://127.0.0.1:${APP_PORT}/api/health`);
    if (!ready) throw new Error('服务端未能启动');
    check('真实服务启动成功', true);

    const health = await (await fetch(`http://127.0.0.1:${APP_PORT}/api/health`)).json();
    check('health 报告语义检索已就绪',
      health.retrieval?.semanticReady === true && /hybrid/.test(health.retrieval?.mode || ''),
      JSON.stringify(health.retrieval));
    check('health 报告 61 页文章', health.articleCount === 61, `实际 ${health.articleCount}`);

    // 核心用例：字面无命中，靠语义救回
    const answer = await ask('zqvopaquequery');
    const titles = (answer.data.sources || []).map(source => source.title);
    check('字面无命中时语义召回返回 200', answer.status === 200, `status=${answer.status}`);
    check('语义召回命中「缴费、选宿舍」', titles.includes('缴费、选宿舍'), `实际 sources：${titles.join(' | ') || '（空）'}`);
    check('召回资料确实拼进了 system prompt', state.lastSystemPrompt.includes('缴费、选宿舍'));
    check('提问向量化带 BGE-M3 检索前缀',
      state.embeddingCalls.some(call => String(call.input || '').startsWith('Represent this sentence for searching relevant passages: ')),
      JSON.stringify(state.embeddingCalls.slice(-1)));
    check('向量请求使用配置的 BGE-M3 模型',
      state.embeddingCalls.every(call => call.model === 'BAAI/bge-m3'));

    // 降级：向量接口 500，问答仍应 200，且退回字面（该 query 字面为空）
    state.failEmbeddings = true;
    state.lastSystemPrompt = '';
    const degraded = await ask('zqvopaquequery');
    const degradedTitles = (degraded.data.sources || []).map(source => source.title);
    check('向量接口故障时问答仍返回 200', degraded.status === 200, `status=${degraded.status}`);
    check('向量接口故障时无损退回字面（sources 为空）', degradedTitles.length === 0, `实际：${degradedTitles.join(' | ') || '（空）'}`);
    check('降级时仍调用模拟生成接口', state.chatCalls >= 2, `chatCalls=${state.chatCalls}`);

    // 余弦闸门：全部相似度都很低时，不该给无关/弱相关问题塞不相关资料
    state.failEmbeddings = false;
    state.lowSimilarity = true;
    const gated = await ask('zqvopaquequery');
    const gatedTitles = (gated.data.sources || []).map(s => s.title);
    check('低余弦时闸门退回纯字面（不塞 4 篇不相关资料）',
      gated.status === 200 && gatedTitles.length === 0,
      `status=${gated.status} sources=${gatedTitles.join(' | ') || '（空）'}`);
    state.lowSimilarity = false;

    // 恢复正常后，字面能命中的 query 不应被语义带偏
    const normal = await ask('怎么缴费');
    check('常规提问不受语义影响仍命中「缴费、选宿舍」',
      (normal.data.sources || []).some(source => source.title === '缴费、选宿舍'),
      `实际：${(normal.data.sources || []).map(s => s.title).join(' | ') || '（空）'}`);
  } finally {
    child.kill();
    mock.close();
    await rm(tmpDir, { recursive: true, force: true });
  }

  console.log(`\n结果：${passed}/${passed + failures.length} 通过`);
  if (failures.length) {
    console.log('\n失败用例：');
    for (const item of failures) console.log(`  - ${item.name}: ${item.detail}`);
  }
  process.exit(failures.length ? 1 : 0);
}

main().catch(error => {
  console.error('集成测试异常：', error);
  process.exit(1);
});
