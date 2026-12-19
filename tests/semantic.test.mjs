// 语义检索测试：零 npm 依赖、零真实 API 调用。
//
// 用法：node tests/semantic.test.mjs
//
// 覆盖：
//  - 向量文本的构造与内容 hash（增量构建的依据）
//  - buildEmbeddings 的批量 / 增量 / 强制重算 / 模型变更 / 缺 key（全部走 mock fetch）
//  - embed.mjs 的加载、query 前缀、余弦计算、各种降级路径
//  - retrieval.mjs 的纯字面、融合打分、语义救回、字段完整性

import assert from 'node:assert/strict';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';

import { semanticKey, loadEmbeddings, semanticScores, embeddingsReady } from '../embed.mjs';
import { embeddingText, contentHash, buildEmbeddings } from '../build-embeddings.mjs';
import { setArticles, retrieve, fuseScores, retrieveHybrid, shouldUseSemantic } from '../retrieval.mjs';

let passed = 0;
const failures = [];

function check(name, fn) {
  try {
    fn();
    passed += 1;
    console.log(`PASS  ${name}`);
  } catch (error) {
    failures.push({ name, error: error.message });
    console.log(`FAIL  ${name}\n      ${error.message}`);
  }
}

async function checkAsync(name, fn) {
  try {
    await fn();
    passed += 1;
    console.log(`PASS  ${name}`);
  } catch (error) {
    failures.push({ name, error: error.message });
    console.log(`FAIL  ${name}\n      ${error.message}`);
  }
}

// ---------------------------------------------------------------- 测试数据
const ARTICLES = [
  {
    title: '学费标准', slug: '学费标准', categorySlug: 'fees', categoryName: '费用与资助',
    aliases: ['一年多少钱', '收费'], summary: '本科学费按学年收取。',
    searchText: '本科学费按学年收取，具体金额见录取通知书。',
    sources: ['来源：🏛 官方来源 · ✅ 已核验 · 2026-09-08 · 财务处']
  },
  {
    title: '缴费方式', slug: '缴费方式', categorySlug: 'fees', categoryName: '费用与资助',
    // 故意不含「交钱」：后面要用「怎么交钱」验证「字面完全无命中、靠语义救回」。
    aliases: ['在线支付', '现场刷卡'], summary: '可在线缴费或现场刷卡。',
    searchText: '可通过迎新系统在线缴费，也可到财务处现场刷卡。',
    sources: ['来源：📋 网络整理 · ⚠️ 待核实 · 2024-07-19']
  },
  {
    title: '宿舍条件', slug: '宿舍条件', categorySlug: 'dorm', categoryName: '住宿与餐饮',
    aliases: ['几人间', '住的地方'], summary: '四到六人间，有空调。',
    searchText: '宿舍为四到六人间，配有空调和独立卫生间。',
    sources: []
  }
];

const VECTORS = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];

function mockFetch(records, queryVector = [1, 0, 0]) {
  return async (url, options) => {
    const body = JSON.parse(options.body);
    records.push({ url, headers: options.headers, model: body.model, count: body.input.length, input: body.input });
    return {
      ok: true,
      text: async () => '',
      json: async () => ({
        data: body.input.map((_, index) => ({ index, embedding: queryVector }))
      })
    };
  };
}

// mock 构建脚本的返回向量是固定的 queryVector，三篇会拿到相同向量；
// 这只影响「语义」测试用例，构建链路测试不关心向量内容。
function mockFetchPerArticle(records) {
  return async (url, options) => {
    const body = JSON.parse(options.body);
    records.push({ url, headers: options.headers, model: body.model, count: body.input.length });
    return {
      ok: true,
      text: async () => '',
      json: async () => ({ data: body.input.map((_, index) => ({ index, embedding: VECTORS[index % 3] })) })
    };
  };
}

const tmpDir = await mkdtemp(path.join(os.tmpdir(), 'aust-embed-test-'));
const contentFile = path.join(tmpDir, 'content.full.json');
const outputFile = path.join(tmpDir, 'embeddings.json');

async function writeContent(articles = ARTICLES) {
  await writeFile(contentFile, JSON.stringify({
    articleCount: articles.length,
    categories: [{
      slug: 'fees', name: '费用与资助',
      articles: articles
    }]
  }));
}

async function main() {
  delete process.env.SILICONFLOW_API_KEY;
  delete process.env.EMBEDDINGS_FILE;
  await writeContent();

  // ---- 1. 文本构造与 hash ----
  console.log('--- 向量文本与内容 hash ---');
  const text = embeddingText(ARTICLES[0]);
  await checkAsync('embeddingText 含标题', async () => assert.ok(text.includes('学费标准')));
  await checkAsync('embeddingText 含别名（别名是新生常用说法）', async () => assert.ok(text.includes('一年多少钱')));
  await checkAsync('embeddingText 含分类', async () => assert.ok(text.includes('费用与资助')));
  await checkAsync('embeddingText 含正文', async () => assert.ok(text.includes('录取通知书')));
  await checkAsync('contentHash 稳定且为 16 位', async () => {
    assert.equal(contentHash(text), contentHash(text));
    assert.equal(contentHash(text).length, 16);
  });
  await checkAsync('contentHash 随内容变化', async () => {
    assert.notEqual(contentHash(text), contentHash(`${text}改了一个字`));
  });
  await checkAsync('semanticKey 用分类::文章唯一键', async () => {
    assert.equal(semanticKey('fees', '学费标准'), 'fees::学费标准');
  });

  // ---- 2. 构建链路（mock，无真实 API）----
  console.log('\n--- 离线构建（mock）---');
  await checkAsync('dry-run 不写文件、不调 API', async () => {
    const records = [];
    const result = await buildEmbeddings({
      contentFile, outputFile, apiKey: '', dryRun: true, fetchImpl: mockFetch(records)
    });
    assert.equal(result.total, 3);
    assert.equal(result.pending, 3);
    assert.equal(result.written, false);
    assert.equal(records.length, 0);
    assert.equal(existsSync(outputFile), false);
  });

  await checkAsync('缺 API key 且非 dry-run 时明确报错', async () => {
    await assert.rejects(
      () => buildEmbeddings({ contentFile, outputFile, apiKey: '', fetchImpl: mockFetch([]) }),
      /SILICONFLOW_API_KEY/
    );
  });

  const buildOptions = {
    contentFile, outputFile, apiKey: 'test-key', model: 'BAAI/bge-m3',
    batchSize: 2, fetchImpl: mockFetchPerArticle
  };
  let records = [];
  const first = await buildEmbeddings({ ...buildOptions, fetchImpl: mockFetchPerArticle(records) });
  await checkAsync('首轮构建全量计算 3 篇', async () => {
    assert.equal(first.total, 3);
    assert.equal(first.pending, 3);
    assert.equal(first.reused, 0);
    assert.equal(first.written, true);
    assert.equal(first.dimensions, 3);
  });
  await checkAsync('按 batchSize=2 分 2 批请求', async () => {
    assert.equal(records.length, 2);
    assert.deepEqual(records.map(r => r.count), [2, 1]);
  });
  await checkAsync('请求打到 /v1/embeddings 且带 Bearer 与模型名', async () => {
    assert.ok(records[0].url.endsWith('/v1/embeddings'));
    assert.equal(records[0].headers.Authorization, 'Bearer test-key');
    assert.equal(records[0].model, 'BAAI/bge-m3');
  });

  await checkAsync('输出文件结构完整（含 key/hash/vector）', async () => {
    const out = JSON.parse(await readFile(outputFile, 'utf8'));
    assert.equal(out.version, 1);
    assert.equal(out.model, 'BAAI/bge-m3');
    assert.equal(out.count, 3);
    assert.equal(out.dimensions, 3);
    assert.equal(out.articles.length, 3);
    for (const item of out.articles) {
      assert.ok(item.key && item.categorySlug && item.slug && item.hash);
      assert.ok(Array.isArray(item.vector) && item.vector.length === 3);
    }
  });
  await checkAsync('输出顺序与文章顺序一致，key 无重复', async () => {
    const out = JSON.parse(await readFile(outputFile, 'utf8'));
    assert.deepEqual(out.articles.map(a => a.slug), ARTICLES.map(a => a.slug));
    assert.equal(new Set(out.articles.map(a => a.key)).size, 3);
  });

  let secondRecords = [];
  const second = await buildEmbeddings({ ...buildOptions, fetchImpl: mockFetchPerArticle(secondRecords) });
  await checkAsync('增量：内容未变时全部复用、零 API 调用', async () => {
    assert.equal(second.pending, 0);
    assert.equal(second.reused, 3);
    assert.equal(secondRecords.length, 0);
  });

  let forceRecords = [];
  const forced = await buildEmbeddings({ ...buildOptions, force: true, fetchImpl: mockFetchPerArticle(forceRecords) });
  await checkAsync('--force 强制全量重算', async () => {
    assert.equal(forced.pending, 3);
    assert.equal(forceRecords.length, 2);
  });

  let modelRecords = [];
  const changedModel = await buildEmbeddings({ ...buildOptions, model: 'another-model', fetchImpl: mockFetchPerArticle(modelRecords) });
  await checkAsync('模型变更触发全量重算', async () => {
    assert.equal(changedModel.pending, 3);
    assert.ok(modelRecords.length > 0);
  });

  // 恢复到默认模型，再改一篇文章验证只重算 1 篇
  await buildEmbeddings({ ...buildOptions, fetchImpl: mockFetchPerArticle([]) });
  const modified = ARTICLES.map((a, i) => i === 1 ? { ...a, searchText: `${a.searchText} 新增了说明。` } : a);
  await writeContent(modified);
  let changedRecords = [];
  const incremental = await buildEmbeddings({ ...buildOptions, fetchImpl: mockFetchPerArticle(changedRecords) });
  await checkAsync('改 1 篇只重算 1 篇', async () => {
    assert.equal(incremental.pending, 1);
    assert.equal(incremental.reused, 2);
    assert.equal(changedRecords.length, 1);
    assert.deepEqual(incremental.changed, ['fees::缴费方式']);
  });

  // ---- 3. embed.mjs 降级与加载 ----
  console.log('\n--- 运行时加载与降级 ---');
  await checkAsync('无 API key 时 loadEmbeddings 返回 false', async () => {
    delete process.env.SILICONFLOW_API_KEY;
    const ok = await loadEmbeddings(3);
    assert.equal(ok, false);
    assert.equal(embeddingsReady, false);
  });
  await checkAsync('未就绪时 semanticScores 返回 null（不发网络）', async () => {
    const scores = await semanticScores('随便问一句');
    assert.equal(scores, null);
  });

  // 用 EMBEDDINGS_FILE 指向临时文件，验证成功路径不需要碰项目真实 data/。
  // 单独写一份正交向量，余弦结果可精确断言，不受构建脚本 mock 向量的影响。
  const runtimeVectorFile = path.join(tmpDir, 'runtime-vectors.json');
  await writeFile(runtimeVectorFile, JSON.stringify({
    version: 1, model: 'BAAI/bge-m3', count: 3, dimensions: 3,
    articles: [
      { key: 'fees::学费标准', categorySlug: 'fees', slug: '学费标准', vector: [1, 0, 0] },
      { key: 'fees::缴费方式', categorySlug: 'fees', slug: '缴费方式', vector: [0, 1, 0] },
      { key: 'dorm::宿舍条件', categorySlug: 'dorm', slug: '宿舍条件', vector: [0, 0, 1] }
    ]
  }));
  process.env.EMBEDDINGS_FILE = runtimeVectorFile;
  process.env.SILICONFLOW_API_KEY = 'runtime-test-key';
  await checkAsync('配置齐全时加载向量成功', async () => {
    const ok = await loadEmbeddings(3);
    assert.equal(ok, true);
    assert.equal(embeddingsReady, true);
  });
  await checkAsync('文章数多于向量数时仍可用（新增文章走字面）', async () => {
    assert.equal(await loadEmbeddings(99), true);
  });

  // 临时替换全局 fetch，验证 query 前缀与余弦
  const originalFetch = globalThis.fetch;
  let queryCall = null;
  globalThis.fetch = async (url, options) => {
    queryCall = { url, body: JSON.parse(options.body) };
    return { ok: true, text: async () => '', json: async () => ({ data: [{ index: 0, embedding: [1, 0, 0] }] }) };
  };
  try {
    await checkAsync('query 向量化带 BGE-M3 检索前缀、文档不带', async () => {
      const scores = await semanticScores('怎么交钱');
      assert.ok(scores instanceof Map);
      assert.equal(scores.size, 3);
      assert.ok(queryCall.body.input.startsWith('Represent this sentence for searching relevant passages: '));
      assert.ok(queryCall.body.input.endsWith('怎么交钱'));
    });
    await checkAsync('余弦相似度计算正确', async () => {
      const scores = await semanticScores('任意问题');
      assert.equal(scores.get('fees::学费标准'), 1);
      assert.equal(scores.get('fees::缴费方式'), 0);
      assert.equal(scores.get('dorm::宿舍条件'), 0);
    });
    await checkAsync('向量接口报错时 semanticScores 返回 null', async () => {
      globalThis.fetch = async () => ({ ok: false, status: 500, text: async () => 'boom' });
      assert.equal(await semanticScores('任意问题'), null);
    });
  } finally {
    globalThis.fetch = originalFetch;
  }

  // ---- 4. retrieval.mjs 纯逻辑 ----
  console.log('\n--- 检索与融合 ---');
  delete process.env.SEMANTIC_WEIGHT;
  setArticles([]);
  await checkAsync('无文章时 retrieve 返回空数组', async () => assert.deepEqual(retrieve('学费'), []));

  setArticles(ARTICLES);
  await checkAsync('字面检索命中正确文章', async () => {
    const result = retrieve('学费一年多少钱');
    assert.ok(result.length > 0);
    assert.equal(result[0].title, '学费标准');
  });
  await checkAsync('检索结果字段完整（grade/url/四个布尔字段）', async () => {
    const row = retrieve('学费一年多少钱')[0];
    assert.equal(row.grade, '官方已核实');
    assert.equal(row.url, '#/fees/%E5%AD%A6%E8%B4%B9%E6%A0%87%E5%87%86');
    assert.equal(row.official, true);
    assert.equal(row.verified, true);
    for (const field of ['personal', 'pendingVerification', 'context', 'provenance', 'summary']) {
      assert.ok(field in row, `缺少字段 ${field}`);
    }
  });
  await checkAsync('空语义分与纯字面结果完全一致', async () => {
    for (const q of ['学费一年多少钱', '宿舍几人间', '怎么交钱']) {
      assert.deepEqual(fuseScores(q, new Map()), retrieve(q));
    }
  });

  await checkAsync('字面完全无命中时，语义分能把相关资料召回', async () => {
    // '怎么交钱' 的切词（怎么/么交/交钱）都不在文章文本中，字面得分为 0
    assert.equal(retrieve('怎么交钱').length, 0);
    const scores = new Map([
      ['fees::缴费方式', 0.9], ['fees::学费标准', 0.2], ['dorm::宿舍条件', 0.1]
    ]);
    const result = fuseScores('怎么交钱', scores);
    assert.ok(result.length > 0);
    assert.equal(result[0].title, '缴费方式');
  });
  await checkAsync('负余弦不加分也不减分', async () => {
    const scores = new Map([['fees::缴费方式', -0.8]]);
    assert.deepEqual(fuseScores('怎么交钱', scores), []);
  });
  await checkAsync('语义分可以改变排序（不只是补漏）', async () => {
    const q = '收费';
    const before = retrieve(q)[0].title;
    const scores = new Map([['dorm::宿舍条件', 1.0]]);
    const after = fuseScores(q, scores, 200)[0].title;
    assert.equal(before, '学费标准');
    assert.equal(after, '宿舍条件');
  });
  await checkAsync('SEMANTIC_WEIGHT=0 时语义不参与打分', async () => {
    process.env.SEMANTIC_WEIGHT = '0';
    const scores = new Map([['fees::缴费方式', 0.9]]);
    assert.deepEqual(fuseScores('怎么交钱', scores), retrieve('怎么交钱'));
    delete process.env.SEMANTIC_WEIGHT;
  });
  await checkAsync('retrieveHybrid 未就绪时退回字面且不发网络', async () => {
    delete process.env.SILICONFLOW_API_KEY;
    await loadEmbeddings(3); // 变回未就绪
    const hybrid = await retrieveHybrid('学费一年多少钱');
    assert.deepEqual(hybrid, retrieve('学费一年多少钱'));
  });

  // 余弦闸门：挡住「无关问题被塞满不相关资料」的副作用（由 34 条评测集驱动）
  console.log('\n--- 余弦闸门 ---');
  delete process.env.SEMANTIC_MIN_COSINE;
  await checkAsync('空语义分不开闸门', async () => assert.equal(shouldUseSemantic(new Map()), false));
  await checkAsync('无 map 不开闸门', async () => assert.equal(shouldUseSemantic(null), false));
  await checkAsync('最高余弦 0.39（地板相似度）不开闸门', async () => {
    assert.equal(shouldUseSemantic(new Map([['a', 0.39], ['b', 0.36]])), false);
  });
  await checkAsync('最高余弦 0.60 开闸门', async () => {
    assert.equal(shouldUseSemantic(new Map([['a', 0.60], ['b', 0.41]])), true);
  });
  await checkAsync('阈值可显式覆盖', async () => {
    assert.equal(shouldUseSemantic(new Map([['a', 0.39]]), 0.30), true);
    assert.equal(shouldUseSemantic(new Map([['a', 0.60]]), 0.70), false);
  });
  await checkAsync('阈值可由环境变量覆盖', async () => {
    process.env.SEMANTIC_MIN_COSINE = '0.70';
    assert.equal(shouldUseSemantic(new Map([['a', 0.60]])), false);
    delete process.env.SEMANTIC_MIN_COSINE;
  });

  await rm(tmpDir, { recursive: true, force: true });
  delete process.env.EMBEDDINGS_FILE;
  delete process.env.SILICONFLOW_API_KEY;

  console.log(`\n结果：${passed}/${passed + failures.length} 通过`);
  if (failures.length) {
    console.log('\n失败用例：');
    for (const item of failures) console.log(`  - ${item.name}: ${item.error}`);
  }
  process.exit(failures.length ? 1 : 0);
}

main().catch(error => {
  console.error('测试异常：', error);
  process.exit(1);
});
