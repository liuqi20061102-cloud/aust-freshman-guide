# 复算与重新编码

## 直接复算

从仓库根目录运行 `node bench/evaluate.mjs` 或 `node bench/evaluate.mjs --detail`。输入文件如下。

- [questions.txt](questions.txt) 每行是从 0 开始的文章序号和问题，减号代表无关题。仅有分类名称的行不参与计数。
- [titles.json](titles.json) 按原文章顺序记录标题，null 表示不参加排序。
- [lexical.tsv](lexical.tsv) 按题保存 51 篇候选文章的原始关键词分，列顺序跳过 null。
- [cosine.tsv](cosine.tsv) 按题保存全部 61 篇的余弦分，保留 6 位小数。

向量分为 60 × max(0, cos)，混合分为关键词分加向量分。阈值版本在最高余弦分低于 0.45 时仅用关键词分。各方案均要求总分至少 5 且不小于首条得分的 20%，最多取 4 篇。排序分相同时保留资料次序。可直接检查 [复算逻辑](evaluate.mjs) 和 [服务实现](../retrieval.mjs#L201)。

## 可选的完整实验

手册原文和模型文件没有发布。仅有公开仓库时能复算名次、指标并用合成资料执行测试。若有相同的合法语料及顺序，可重新编码。换库需要重新标注题目和目标序号。下列命令会重写分数与结果，请在副本内执行。

使用 Python 3.12、NumPy 2.5.5、onnxruntime 1.32.0、tokenizers 0.22.1。模型为 [Xenova/bge-m3 指定版本](https://huggingface.co/Xenova/bge-m3/tree/4de13258303883538bd53b696b452bf8099f0858)，将 tokenizer.json 和 onnx/sentence_transformers_int8.onnx 放入同一目录。CPU 推理，4 线程，截断到 512 tokens，向量归一化。查询沿用 [线上前缀](../embed.mjs)，文档使用 [索引文本构造函数](../build-embeddings.mjs)。

```bash
node bench/prepare.mjs "$CONTENT_FILE" "$PRIVATE_INPUT"
python3 bench/encode.py "$PRIVATE_INPUT" "$MODEL_DIR"
node bench/evaluate.mjs > results/metrics.tsv
node bench/evaluate.mjs --detail > results/predictions.tsv
node bench/verify-core.mjs "$CONTENT_FILE" > results/timing.tsv
```

CONTENT_FILE 指向原始 content.full.json。PRIVATE_INPUT 应为仓库外尚不存在的文件，包含正文，仅供本地计算。MODEL_DIR 指向上述模型目录。最后一步按题比对四组排名与本地核心检索输出，任何不一致将触发断言。

## 成对变化分析

运行 `node bench/paired-review.mjs` 可从相同问题中提取改善和退化项，连同关键词分、余弦分及融合总分一起输出。[分析报告](../docs/retrieval-review.md) 记录了已知退化案例。
