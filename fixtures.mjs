// 人工构造的最小数据，供 HTTP 测试和索引差分测试使用。无真实办事信息。
export function fixtures() {
  const topics = ['缴费、选宿舍', '转专业', '图书馆', '新生军训', '校园卡', '报到材料'];
  return {categories: [{articles: Array.from({length: 61}, (_, i) => {
    const title = topics[i] ?? '测试条目 ' + i;
    const searchText = title + '的合成测试段落，编号 ' + i;
    return {
      title, categoryName: '模拟手册', categorySlug: 'demo', slug: 'doc-' + i,
      aliases: [], sources: ['来源：学生经验 · 未核实 · 合成示例'],
      searchText, summary: title + '示例', paragraphs: [{kind:'text',text:searchText}]
    };
  })}]};
}
