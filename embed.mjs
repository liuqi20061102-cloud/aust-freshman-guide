// 语义向量模块：把文章和用户提问映射到同一向量空间，做余弦相似度召回。
//
// 设计约束（与项目一致）：
//  - 零 npm 依赖，只用 node 内置 fetch / fs。
//  - 不引入向量数据库：文档向量在「构建期」离线算好，存进 data/embeddings.json
//    随部署包走（平台无持久卷，但部署包本身会保留），运行时只向量化「用户提问」。
//  - 全程优雅降级：没有 API Key、没有向量文件、或向量化接口超时/报错，
//    都自动退回字面检索，绝不让问答功能整体不可用。
//
// 默认用硅基流动（SiliconFlow）的 BGE-M3：国内服务、新加坡节点延迟低、
// 中文检索 SOTA、1024 维、OpenAI 兼容的 /v1/embeddings 接口。
// 模型可经 EMBEDDING_MODEL 替换；接口地址可经 SILICONFLOW_BASE_URL 替换。

import { existsSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.dirname(fileURLToPath(import.meta.url));

// 必须惰性读环境变量：ESM 静态 import 会在 server.mjs 的模块体之前求值，
// 而 server.mjs 是在模块体里才 process.loadEnvFile('.env')。
// 顶层缓存 apiKey 会导致 .env 里配的密钥读不到（只在部署平台注入 env 时才正常）。
function config() {
  return {
    // 测试/排障用的一键关闭：spawn 真实服务的测试不应触碰真实向量接口。
    disabled: process.env.DISABLE_SEMANTIC === '1',
    apiKey: process.env.SILICONFLOW_API_KEY || '',
    baseUrl: (process.env.SILICONFLOW_BASE_URL || 'https://api.siliconflow.cn').replace(/\/$/, ''),
    model: process.env.EMBEDDING_MODEL || 'BAAI/bge-m3',
    timeoutMs: Number(process.env.EMBEDDING_TIMEOUT_MS || 8000),
    // 可用绝对路径覆盖，方便测试/灰度用另一份向量文件。
    file: process.env.EMBEDDINGS_FILE
      ? path.resolve(root, process.env.EMBEDDINGS_FILE)
      : path.join(root, 'data', 'embeddings.json')
  };
}

// BGE-M3 检索场景下，给 query 加这个前缀能显著抬高召回质量；文档端不加。
const QUERY_PREFIX = 'Represent this sentence for searching relevant passages: ';

// 向量用「分类 slug :: 文章 slug」做键，与 content.full.json 的 article 对齐。
export function semanticKey(categorySlug, slug) {
  return `${categorySlug}::${slug}`;
}

// 运行时加载好的文章向量：Map<semanticKey, number[]>。无 key/无文件时为 null。
let embeddingStore = null;
export let embeddingsReady = false;

// 在 server 启动时调用一次：读取离线生成的向量文件。任何失败都降级为「未就绪」。
// expectedCount 用来发现「知识库改了但没重跑 build-embeddings.mjs」这类陈旧数据。
export async function loadEmbeddings(expectedCount = 0) {
  embeddingStore = null;
  embeddingsReady = false;
  const { apiKey, model, file, disabled } = config();
  if (disabled) {
    console.log('[embed] DISABLE_SEMANTIC=1，语义检索关闭（测试/排障用）');
    return false;
  }
  if (!apiKey) {
    console.log('[embed] 未配置 SILICONFLOW_API_KEY，语义检索关闭（仅字面检索）');
    return false;
  }
  if (!existsSync(file)) {
    console.log('[embed] 未找到 data/embeddings.json，语义检索关闭（请先运行 node build-embeddings.mjs）');
    return false;
  }
  try {
    const data = JSON.parse(await readFile(file, 'utf8'));
    const map = new Map();
    for (const item of data.articles || []) {
      if (Array.isArray(item.vector) && item.vector.length) {
        map.set(semanticKey(item.categorySlug, item.slug), item.vector);
      }
    }
    if (!map.size) {
      console.log('[embed] 向量文件为空，语义检索关闭');
      return false;
    }
    if (data.model && data.model !== model) {
      console.warn(`[embed] 注意：向量文件模型 ${data.model} 与当前配置 ${model} 不一致，建议重跑 build-embeddings.mjs --force`);
    }
    if (expectedCount && map.size < expectedCount) {
      console.warn(`[embed] 注意：仅 ${map.size}/${expectedCount} 篇文章有向量，新增文章暂用字面检索，请重跑 build-embeddings.mjs`);
    }
    embeddingStore = map;
    embeddingsReady = true;
    console.log(`[embed] 已加载 ${map.size} 条向量（模型 ${model}）`);
    return true;
  } catch (error) {
    console.error('[embed] 加载向量文件失败，语义检索关闭：', error.message);
    return false;
  }
}

// 把一段文本向量化。asQuery=true 时加 BGE-M3 检索前缀。
export async function embedText(text, { asQuery = false } = {}) {
  const { apiKey, baseUrl, model, timeoutMs } = config();
  if (!apiKey) throw new Error('EMBEDDING_NOT_CONFIGURED');
  const input = asQuery ? `${QUERY_PREFIX}${text}` : text;
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch(`${baseUrl}/v1/embeddings`, {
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
      throw new Error(`EMBEDDING_API_${res.status}: ${detail.slice(0, 200)}`);
    }
    const json = await res.json();
    const vec = json?.data?.[0]?.embedding;
    if (!Array.isArray(vec) || !vec.length) throw new Error('EMBEDDING_EMPTY');
    return vec;
  } finally {
    clearTimeout(timer);
  }
}

// 余弦相似度：两向量不一定已归一化，按定义算。
function cosine(a, b) {
  let dot = 0;
  let na = 0;
  let nb = 0;
  const len = Math.min(a.length, b.length);
  for (let i = 0; i < len; i += 1) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  if (na === 0 || nb === 0) return 0;
  return dot / (Math.sqrt(na) * Math.sqrt(nb));
}

// 把用户提问向量化后，与全部已加载文章算余弦相似度。
// 返回 Map<semanticKey, cosine>；不可用时（无向量 / 接口失败）返回 null，
// 调用方据此退回字面检索。
export async function semanticScores(question) {
  if (!embeddingsReady || !embeddingStore) return null;
  let vec;
  try {
    vec = await embedText(question, { asQuery: true });
  } catch (error) {
    console.error('[embed] 提问向量化失败，本次退回字面检索：', error.message);
    return null;
  }
  const result = new Map();
  for (const [key, stored] of embeddingStore) {
    result.set(key, cosine(vec, stored));
  }
  return result;
}
