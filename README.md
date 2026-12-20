# 安徽理工大学新生 AI 助手

**Node.js · BGE-M3 · DeepSeek**　[在线体验](https://aust-freshman-guide.app.workbuddy.host/guide.html?sharecode=OB7IG53AKQ#/chat) · [测试报告](docs/test-report.md) · [逐题结果](results/predictions.tsv) · [收益与退化复盘](docs/retrieval-review.md) · [核心代码](retrieval.mjs)

新生常用口语提问，手册里却是正式的办事名称。比如“挂科了还能再考一次吗”要找到“补考、缓考、重修等相关”。系统先筛选文章和证据段落，再把资料交给模型，回答附带可核对的来源。个人项目，AI 辅助开发，具体政策请以学校最新通知为准。

## 检索效果

固定 61 篇手册版本，51 篇参加排序。另编 100 道测试题，固定检索参数后比较四种方案。下表衡量文章检索，生成答案的正确性需要另行评估。

| 检索方案 | 首条命中 | 前四条命中 | 无关问题返回资料 |
| --- | ---: | ---: | ---: |
| 关键词 | 53/90 | 57/90 | 2/10 |
| 向量 | 71/90 | 86/90 | 10/10 |
| 混合 | 76/90 | 86/90 | 10/10 |
| **混合 + 0.45 阈值** | **76/90** | **86/90** | **2/10** |

相对纯向量，混合检索在 90 道相关题中的首条命中从 71 道增至 76 道，前四条命中均为 86 道。口语题中单用向量多命中 1 道，融合排序仍有损失。无关问题也可能有相近向量，因此在最高余弦相似度低于 0.45 时回退到关键词检索。[样本、失败案例与耗时](docs/test-report.md)

## 问答流程

```mermaid
flowchart LR
    Q["新生提问"] --> L["关键词打分"]
    Q --> V["BGE-M3 查询向量"]
    V --> D{"相似度足够？"}
    D -->|是| F["融合打分"]
    L --> F
    D -->|否或接口失败| K["只用关键词"]
    L --> K
    K --> R["最多 4 篇资料"]
    F --> R
    R --> E["筛选证据段落"]
    E --> M["DeepSeek 生成"]
    M --> A["回答与来源"]
```

- **内容更新**　[索引构建](build-embeddings.mjs#L93) 先检查模型、索引版本、文章键和内容哈希。单篇更新只需重新编码 1 篇，其余 60 篇复用。删除文章时按当前目录重新组装索引。
- **召回与降级**　[检索策略](retrieval.mjs#L217) 将关键词分与非负余弦分加权相加。[向量服务](embed.mjs#L145) 异常时继续走关键词路径。
- **引用与来源**　[证据筛选](retrieval.mjs#L158) 从每篇候选里选择相关段落。[问答服务](server.mjs#L85) 区分已核实来源和经验信息，返回标题、定位字段和证据片段。

## 本地验证

在仓库根目录用 Node.js 22 运行。无需安装 npm 包、提供密钥或访问外部模型。

```bash
node bench/evaluate.mjs
node bench/evaluate.mjs --detail
node tests/semantic.test.mjs
node tests/semantic-integration.test.mjs
node tests/index-check.mjs
```

前两条从已保存的关键词分和余弦分复算排名。后三条用合成资料和模拟接口验证核心逻辑。集成测试临时占用本机 4402 和 4403 端口，结束后退出。公开版仅包含问答核心、实验与示例数据，未打包完整站点、手册正文、用户提问或部署配置。

[评测脚本与本地模型说明](bench/README.md) · [40 项单测](results/unit.txt) · [14 项集成检查](results/integration.txt) · [61 轮索引对照](results/index.json)
