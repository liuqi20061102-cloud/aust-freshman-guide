// 检索模块（纯逻辑，无副作用、不会起服务，可被单测直接 import）。
//
// 提供两条召回路径：
//  - retrieve()        ：纯字面加权打分（原有逻辑，保持行为不变）
//  - retrieveHybrid()  ：字面分 + 语义分（余弦）融合，用于语义检索生效时
//
// 文章数据由 server.mjs 在加载内容后通过 setArticles() 注入，避免本模块反向依赖 server。

import { gradeOf, parseSourceMeta } from './sources.mjs';
import { semanticScores, embeddingsReady, semanticKey } from './embed.mjs';

// 语义分在融合时的权重。语义余弦约在 0~1（取非负部分），乘权重后与字面分（常见 0~100）
// 处于同一量级。调小更偏字面、调大更偏语义；领域窄、语义易串味时宜保守。
// 用函数惰性读，避免顶层缓存时 .env 尚未被 server.mjs 加载。
function semanticWeight() {
  const value = Number(process.env.SEMANTIC_WEIGHT);
  return Number.isFinite(value) && value >= 0 ? value : 60;
}

// 余弦闸门：无关问题在这个窄领域语料上也能拿到 0.35~0.50 的「地板相似度」，
// 若照常融合，每个无关问题都会被塞满 4 篇不相关资料（评测集 6/6 误召回）。
// 只有最高余弦明显超过地板时才启用语义通道；否则整条 query 退回纯字面。
// 默认 0.45 由 tests/recall-eval.mjs 的 34 条评测集扫描得出。
function semanticMinCosine() {
  const value = Number(process.env.SEMANTIC_MIN_COSINE);
  return Number.isFinite(value) && value >= 0 ? value : 0.45;
}

export function shouldUseSemantic(semanticMap, threshold = semanticMinCosine()) {
  if (!semanticMap || !semanticMap.size) return false;
  let top = 0;
  for (const value of semanticMap.values()) {
    if (typeof value === 'number' && value > top) top = value;
  }
  return top >= threshold;
}

let articles = [];

export function setArticles(list) {
  articles = Array.isArray(list) ? list.filter(article => article.retrievable !== false) : [];
}

const stopTerms = new Set(['什么', '怎么', '如何', '多少', '可以', '需要', '办理', '新生', '学校', '大学', '安徽', '理工', '入学', '指南', '请问', '一下', '是否', '有没有', '的', '了', '吗', '呢', '啊', '费多', '少钱']);

function normalize(value) {
  return value.toLowerCase().replace(/\s+/g, '').trim();
}

const typoMap = {
  '雪费': '学费', '血费': '学费', '学废': '学费', '学费费': '学费',
  '住宿位': '住宿费', '助住宿费': '住宿费',
  '转专页': '转专业', '转业': '转专业',
  '选课保作': '选课操作', '选课草作': '选课操作',
  '校园卡弄': '校园卡',
  '助贷': '助学贷款', '货款': '贷款', '带款': '贷款',
  '绿SE': '绿色通道', '绿色通道': '绿色通道',
  '体检表': '体检', '军训动': '军训',
  '心机': '心理', '心里咨询': '心理咨询', '心理咨旬': '心理咨询',
  '急事电话': '紧急电话', '报警电话': '紧急电话',
  '食堂饭': '食堂', '饭卡': '校园卡',
  '宿舍关': '宿舍', '睡房': '宿舍',
  '宽带': '校园网', 'wifi': '校园网', '无线': '校园网',
  '选课系统': '选课', '教务外系统': '教务系统'
};

const pinyinMap = {
  xuefei: '学费', duoshao: '多少', zhusu: '住宿', feiyong: '费用',
  zhuanzhuanye: '转专业', zhuanye: '专业', xuanke: '选课', kaoshi: '考试',
  sushe: '宿舍', shitang: '食堂', xiaoyuan: '校园', yibao: '医保',
  junxun: '军训', tijian: '体检', xinli: '心理', xinlizixun: '心理咨询',
  banli: '办理', jiaofei: '缴费', tuifei: '退费', daikuan: '贷款',
  shengyuandi: '生源地', xueji: '学籍', xuehao: '学号', xuesheng: '学生',
  wangluo: '网络', xiaoyuanwang: '校园网', jinji: '紧急', baowei: '保卫',
  jingwuzhan: '警务站', yiyuan: '医院', kuaidi: '快递', qingjia: '请假',
  zizhu: '资助', jiangxuejin: '奖学金', butie: '补助', fuxue: '复学',
  chushi: '储物', zhuye: '助业', yingxin: '迎新', baodao: '报到',
  zhinan: '指南', rusheng: '新生', shenghuofei: '生活费', yinhangka: '银行卡',
  shoujika: '手机卡', dianhuaka: '电话卡', yuanyang: '校园',
  tupian: '图片', tushuguan: '图书馆', jiaowu: '教务', chengji: '成绩',
  biye: '毕业', shixi: '实习', jingxi: '竞赛', chao: '早',
  menjin: '门禁', chongwu: '宠物', yiliao: '医疗'
};

function correctQuery(question) {
  let text = question.trim();
  for (const [wrong, right] of Object.entries(typoMap)) {
    text = text.replaceAll(wrong, right);
  }
  const lower = text.toLowerCase();
  if (/^[a-z0-9\s]+$/.test(lower)) {
    const joined = normalize(lower);
    let replaced = false;
    let mapped = joined;
    const keys = Object.keys(pinyinMap).sort((a, b) => b.length - a.length);
    for (const key of keys) {
      if (mapped.includes(key)) { mapped = mapped.replaceAll(key, pinyinMap[key]); replaced = true; }
    }
    if (replaced) return mapped;
  }
  return text;
}

function queryTerms(question) {
  const normalized = normalize(question);
  const terms = new Set();
  for (const part of normalized.match(/[a-z0-9]+|[\u4e00-\u9fff]+/g) || []) {
    if (/^[\u4e00-\u9fff]+$/.test(part)) {
      if (part.length <= 4 && !stopTerms.has(part)) terms.add(part);
      for (let index = 0; index < part.length - 1; index += 1) {
        const term = part.slice(index, index + 2);
        if (!stopTerms.has(term)) terms.add(term);
      }
    } else if (part.length > 1) {
      terms.add(part);
    }
  }
  return [...terms];
}

// 单篇字面打分（原 retrieve 内联逻辑抽出来的纯函数）。
function scoreArticleLexical(article, normalized, terms) {
  const title = normalize(article.title);
  const aliases = article.aliases.map(normalize).filter(Boolean);
  const category = normalize(article.categoryName);
  const text = normalize(article.searchText);
  let score = 0;

  if (normalized.includes(title)) score += 40;
  if (title.includes(normalized)) score += 45;
  for (const alias of aliases) {
    if (alias.length > 1 && normalized.includes(alias)) score += 20;
    if (alias.includes(normalized)) score += 18;
  }
  if (category.includes(normalized) || normalized.includes(category)) score += 8;

  for (const term of terms) {
    if (title.includes(term)) score += 8;
    if (aliases.some(alias => alias.includes(term))) score += 5;
    if (category.includes(term)) score += 2;
    if (text.includes(term)) score += 1.5;
  }
  return score;
}

// 全部文章的字面分（不过滤、不截断），供融合时使用。
export function lexicalAll(rawQuestion) {
  const question = correctQuery(rawQuestion);
  const normalized = normalize(question);
  const terms = queryTerms(question);
  return articles.map(article => ({
    article,
    score: scoreArticleLexical(article, normalized, terms)
  }));
}

// 把 { article, score } 渲染成喂给 DeepSeek 的资料对象，字段与原 retrieve 完全一致。
function evidenceFor(article, rawQuestion) {
  if (!article.paragraphs?.length) return { context: article.searchText.slice(0, 2200), evidence: [] };
  const question = correctQuery(rawQuestion);
  const normalized = normalize(question);
  const terms = queryTerms(question);
  const ranked = article.paragraphs.filter(p => p.kind !== 'navigation').map((p, index) => {
    const text = normalize(p.text);
    const relevance = terms.reduce((sum, term) => sum + (text.includes(term) ? Math.min(term.length, 4) : 0), 0) + (text.includes(normalized) ? 20 : 0);
    return { ...p, index, relevance };
  }).sort((a, b) => b.relevance - a.relevance || a.index - b.index);
  const chosen = [];
  let length = 0;
  for (const p of ranked) {
    if (chosen.length >= 4 || (chosen.length && length + p.text.length > 2800)) continue;
    chosen.push(p); length += p.text.length;
  }
  chosen.sort((a, b) => a.index - b.index);
  return { context: chosen.map(p => p.text).join('\n\n'), evidence: chosen.map(p => ({ blockId: p.blockId, text: p.text, kind: p.kind, imageSrc: p.imageSrc })) };
}

function toSource({ article, score }, question) {
  const provenance = article.sources.map(source => source.replace(/<[^>]+>/g, '')).join('；');
  const metas = article.sources.map(parseSourceMeta);
  return {
    title: article.title,
    categoryName: article.categoryName,
    categorySlug: article.categorySlug,
    slug: article.slug,
    summary: article.summary,
    url: `#/${article.categorySlug}/${encodeURIComponent(article.slug)}`,
    score,
    grade: gradeOf(article.sources),
    ...evidenceFor(article, question),
    sourceUrl: article.sourceUrl,
    capturedAt: article.capturedAt,
    provenance,
    official: metas.some(meta => meta.kind === 'official'),
    personal: metas.some(meta => meta.kind === 'personal'),
    verified: metas.length > 0 && metas.every(meta => meta.verification === 'verified'),
    pendingVerification: metas.some(meta => meta.verification === 'pending')
  };
}

// 纯字面召回（行为与原 retrieve 一致：阈值 5、取 top 的 20%、最多 limit 篇）。
export function retrieve(rawQuestion, limit = 4) {
  if (!articles.length) return [];
  const ranked = lexicalAll(rawQuestion)
    .filter(item => item.score >= 5)
    .sort((a, b) => b.score - a.score);
  if (!ranked.length) return [];
  const topScore = ranked[0].score;
  return ranked
    .filter(item => item.score >= topScore * 0.2)
    .slice(0, limit)
    .map(item => toSource(item, rawQuestion));
}

// 融合打分（纯函数，便于单测）：字面分 + max(0,语义余弦) * 权重。
// semanticMap 为 Map<semanticKey, cosine>；缺失或为空时语义部分记 0。
export function fuseScores(rawQuestion, semanticMap, weight = semanticWeight(), limit = 4) {
  if (!articles.length) return [];
  const blended = lexicalAll(rawQuestion).map(({ article, score }) => {
    const key = semanticKey(article.categorySlug, article.slug);
    const sem = semanticMap?.get(key);
    const semPart = sem == null ? 0 : Math.max(0, sem) * weight;
    return { article, score: score + semPart };
  });
  const ranked = blended
    .filter(item => item.score >= 5)
    .sort((a, b) => b.score - a.score);
  if (!ranked.length) return [];
  const topScore = ranked[0].score;
  return ranked
    .filter(item => item.score >= topScore * 0.2)
    .slice(0, limit)
    .map(item => toSource(item, rawQuestion));
}

// 语义召回：先向量化提问拿到各篇余弦分，再与字面分融合。
// 任何一步不可用（无向量 / 接口失败）都退回纯字面，保证问答不中断。
export async function retrieveHybrid(rawQuestion, limit = 4) {
  if (!embeddingsReady) return retrieve(rawQuestion, limit);
  const semanticMap = await semanticScores(rawQuestion).catch(() => null);
  if (!shouldUseSemantic(semanticMap)) return retrieve(rawQuestion, limit);
  return fuseScores(rawQuestion, semanticMap, semanticWeight(), limit);
}
