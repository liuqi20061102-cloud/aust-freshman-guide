// 离线构建语义向量：把手册文章向量化，写进 data/embeddings.json。
//
// 为什么是「离线」：平台无持久卷、也不该在冷启动时现算全部向量。
// 这个文件随部署包一起上传，server 启动时 embed.mjs 一次性读进内存即可。
// 运行时只向量化「用户提问」这 1 次，所以每次问答仅多一次轻量 API 调用。
//
// 用法：
//   node build-embeddings.mjs              # 增量：只算新增/改过的文章
//   node build-embeddings.mjs --force      # 全量重算
//   node build-embeddings.mjs --dry-run    # 只打印将要算几篇，不写文件、不调 API
//
// 前置：.env 里配好 SILICONFLOW_API_KEY（自备有权使用的 content.full.json）。
// 零 npm 依赖；fetchImpl 可注入，供测试用 mock 跑通整条构建链路。

import { createHash } from 'node:crypto';
import { readFile, writeFile, mkdir } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.dirname(fileURLToPath(import.meta.url));
const envFile = process.env.APP_ENV_FILE || path.join(root, '.env');
if (existsSync(envFile)) process.loadEnvFile(envFile);
const defaultContentFile = path.join(root, 'data', 'content.full.json');
const defaultOutputFile = path.join(root, 'data', 'embeddings.json');

const SCHEMA_VERSION = 1;

// 一篇文章的完整语义文本。标题、别名、分类、摘要都进了向量，
// 因为新生提问常常只说别名（「要带什么」）而不说正式标题（「材料清单」）。
export function embeddingText(article) {
  const parts = [
    article.title,
    article.aliases?.length ? `又称：${article.aliases.join('、')}` : '',
    article.categoryName ? `所属分类：${article.categoryName}` : '',
    article.summary || '',
    article.searchText || ''
  ];
  return parts.filter(Boolean).join('\n');
}

export function contentHash(text) {
  return createHash('sha256').update(text).digest('hex').slice(0, 16);
}

function articleKey(article) {
  return `${article.categorySlug}::${article.slug}`;
}

function roundVector(vector) {
  // 6 位小数对余弦相似度的影响 < 1e-6，但能把 JSON 体积压掉约一半。
  return vector.map(value => Number(value.toFixed(6)));
}

async function requestBatch(input, { fetchImpl, apiKey, baseUrl, model, timeoutMs }) {
  let lastError;
  for (let attempt = 0; attempt < 2; attempt += 1) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    try {
      const res = await fetchImpl(`${baseUrl}/v1/embeddings`, {
        method: 'POST',
        headers: {
          Authorization: `Bearer ${apiKey}`,
          'Content-Type': 'application/json'
        },
        body: JSON.stringify({ model, input, encoding_format: 'float' }),
        signal: controller.signal
      });
      if (!res.ok) {
        const detail = await res.text().catch(() => '');
        throw new Error(`HTTP ${res.status}: ${detail.slice(0, 200)}`);
      }
      const json = await res.json();
      const rows = [...(json?.data || [])].sort((a, b) => (a.index ?? 0) - (b.index ?? 0));
      if (rows.length !== input.length) throw new Error(`expected ${input.length} vectors, got ${rows.length}`);
      return rows.map(row => {
        const vec = row.embedding;
        if (!Array.isArray(vec) || !vec.length) throw new Error('empty or non-float embedding');
        return vec;
      });
    } catch (error) {
      lastError = error;
      if (attempt < 1) await new Promise(resolve => setTimeout(resolve, 500 * (attempt + 1)));
    } finally {
      clearTimeout(timer);
    }
  }
  throw lastError;
}

// 可注入版本：测试用 mock fetchImpl 验证批量、增量、维度校验，全程不产生真实调用。
export async function buildEmbeddings(options = {}) {
  const {
    fetchImpl = fetch,
    apiKey = process.env.SILICONFLOW_API_KEY || '',
    baseUrl = (process.env.SILICONFLOW_BASE_URL || 'https://api.siliconflow.cn').replace(/\/$/, ''),
    model = process.env.EMBEDDING_MODEL || 'BAAI/bge-m3',
    contentFile = defaultContentFile,
    outputFile = defaultOutputFile,
    batchSize = 8,
    timeoutMs = 30000,
    force = false,
    dryRun = false
  } = options;

  const data = JSON.parse(await readFile(contentFile, 'utf8'));
  const articles = data.categories.flatMap(category => category.articles);
  const prepared = articles.map(article => {
    const text = embeddingText(article);
    return { article, key: articleKey(article), text, hash: contentHash(text) };
  });

  const existing = new Map();
  if (!force && existsSync(outputFile)) {
    try {
      const previous = JSON.parse(await readFile(outputFile, 'utf8'));
      if (previous.model === model && previous.version === SCHEMA_VERSION) {
        for (const item of previous.articles || []) {
          if (Array.isArray(item.vector) && item.vector.length) existing.set(item.key, item);
        }
      }
    } catch { /* 旧文件损坏就全量重算 */ }
  }

  const reused = [];
  const pending = [];
  for (const item of prepared) {
    const old = existing.get(item.key);
    if (old && old.hash === item.hash) reused.push({ ...item, vector: old.vector });
    else pending.push(item);
  }

  if (dryRun) {
    return { total: prepared.length, reused: reused.length, pending: pending.length, changed: [], written: false, model };
  }
  if (pending.length && !apiKey) {
    throw new Error('缺少 SILICONFLOW_API_KEY：请在 .env 中配置后再运行');
  }

  const changed = [];
  for (let offset = 0; offset < pending.length; offset += batchSize) {
    const batch = pending.slice(offset, offset + batchSize);
    const vectors = await requestBatch(batch.map(item => item.text), { fetchImpl, apiKey, baseUrl, model, timeoutMs });
    for (const [index, item] of batch.entries()) {
      const vector = roundVector(vectors[index]);
      reused.push({ ...item, vector });
      changed.push(item.key);
    }
    console.log(`[embed] ${Math.min(offset + batchSize, pending.length)}/${pending.length}`);
  }

  // 按 prepared 顺序输出，保证与内容版本一一对应，便于 diff。
  const byKey = new Map(reused.map(item => [item.key, item]));
  const output = {
    version: SCHEMA_VERSION,
    model,
    createdAt: new Date().toISOString(),
    count: prepared.length,
    dimensions: prepared.length ? byKey.get(prepared[0].key).vector.length : 0,
    articles: prepared.map(item => {
      const found = byKey.get(item.key);
      return {
        key: item.key,
        categorySlug: item.article.categorySlug,
        slug: item.article.slug,
        hash: item.hash,
        vector: found.vector
      };
    })
  };

  await mkdir(path.dirname(outputFile), { recursive: true });
  await writeFile(outputFile, `${JSON.stringify(output)}\n`);
  return { total: prepared.length, reused: prepared.length - pending.length, pending: pending.length, changed, written: true, model, dimensions: output.dimensions };
}

async function main() {
  const args = process.argv.slice(2);
  const result = await buildEmbeddings({
    force: args.includes('--force'),
    dryRun: args.includes('--dry-run')
  });
  console.log(`\n[embed] 共 ${result.total} 篇：复用 ${result.reused}，新算 ${result.pending}`);
  if (result.written) console.log(`[embed] 已写入 data/embeddings.json（模型 ${result.model}，${result.dimensions} 维）`);
  else console.log('[embed] dry-run：未写文件、未调用 API');
}

// 只有被直接执行时才跑 CLI；被测试 import 时不触发网络与文件写入。
if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main().catch(error => {
    console.error(`[embed] 构建失败：${error.message}`);
    process.exit(1);
  });
}
