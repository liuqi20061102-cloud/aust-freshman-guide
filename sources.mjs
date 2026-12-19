// 来源元数据解析（纯函数，无副作用，可被测试直接 import）
//
// 来源行格式：`来源：<类型> · <核验状态> · <日期> · <机构> | <链接>`
// 例：`来源：🏛 官方来源 · ⚠️ 待核实 · 2024-07-19 | <a href=...>`
//
// 关键约束：类型只按「第一个字段」判定，绝不整行 includes('官方')。
// 曾经因为说明文字里写了「非学校官方说明」，整行判断把个人经验误判成官方来源，
// 导致来源统计与 AI 语气同时出错。结构化解析才能挡住这类误判。

export const SOURCE_KINDS = [
  { key: 'official', pattern: /官方来源/ },
  { key: 'personal', pattern: /个人经验/ },
  { key: 'aggregated', pattern: /网络整理/ }
];

export function parseSourceMeta(raw) {
  const text = String(raw ?? '').replace(/<[^>]+>/g, '').trim();
  const [metaPart = ''] = text.split('|');
  const body = metaPart.replace(/^来源[:：]\s*/, '');
  const fields = body.split('·').map(field => field.trim()).filter(Boolean);

  // 只取第一字段作为类型，第二字段作为核验状态；其余字段一律不参与类型判定。
  const kindField = fields[0] || '';
  const verifiedField = fields[1] || '';
  const kind = SOURCE_KINDS.find(item => item.pattern.test(kindField))?.key || 'unknown';

  let verification = 'unknown';
  if (verifiedField.includes('已核验')) verification = 'verified';
  else if (verifiedField.includes('待核实')) verification = 'pending';

  const rest = fields.slice(2);
  const date = rest.find(field => /^\d{4}-\d{2}-\d{2}$/.test(field)) || '';
  const publisher = rest.filter(field => field && !/^\d{4}-\d{2}-\d{2}$/.test(field)).join(' · ');

  return { kind, verification, date, publisher, kindField, verifiedField };
}

// 整篇等级取「最保守」：只要有一条不是官方，就不能算作官方已核实。
export function gradeOf(sources) {
  const metas = (sources || []).map(parseSourceMeta);
  if (!metas.length) return '无来源标注';
  const kinds = new Set(metas.map(meta => meta.kind));
  const allOfficial = [...kinds].every(kind => kind === 'official');
  const allVerified = metas.every(meta => meta.verification === 'verified');

  if (allOfficial && allVerified) return '官方已核实';
  if (allOfficial) return '官方来源·待核实';
  if (kinds.has('official')) return '部分官方·含未核实来源';
  if (kinds.has('personal') || kinds.has('aggregated')) return '学生经验·待核实';
  return '来源性质不明';
}
