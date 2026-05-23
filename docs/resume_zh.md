# 简历项目描述：Multi-source RAG Knowledge Assistant

## 项目名称

Multi-source RAG Knowledge Assistant｜多源知识库问答 Agent

## 推荐简历写法

构建多源 RAG 知识问答 Agent，支持 PDF、HTML、Word 文档、Markdown/Text 与网页内容接入；设计 Query Rewriting、BM25 + Dense Embedding 混合检索、Reranker 重排、引用返回、答案可信度评估与 RAGAS-style 指标评估流程，提升知识问答的可追溯性与可评估性。

## 可展开技术点

- 设计统一文档抽取层，支持 PDF、HTML、DOCX、TXT/MD 与 URL 内容归一化，保留 source_uri、title、chunk_id 等可追溯元数据。
- 实现混合检索链路：BM25 负责关键词精确召回，Dense Embedding 负责语义召回，并通过分数归一化进行融合排序。
- 实现 Query Rewrite Agent，将用户问题改写为更适合检索的多路子查询，提高召回覆盖率。
- 实现 Reranker Agent，对候选上下文按关键词覆盖、短语匹配和元数据相关性进行二次排序。
- 实现带引用的答案生成，输出 `[S1]`、`[S2]` 等 citation，并返回来源标题、路径与 chunk_id。
- 实现答案评估与 RAGAS-style metrics，包括 faithfulness、context precision、context recall proxy、answer relevancy、citation coverage、unsupported claim rate。

## 面试讲解重点

这个项目不是简单调用大模型回答问题，而是把 RAG 系统拆成可审计的 Agent Workflow：文档解析、分块、索引、Query 改写、混合检索、重排、引用生成、答案评估。重点在于降低幻觉风险，让每个答案都能回溯到具体来源，并用评估指标判断回答质量。

## 不建议夸大的内容

- 不要写“达到生产级准确率”。
- 不要写“使用真实客户数据”。
- 不要写“训练了大模型”。
- 可以写“预留生产向量库、真实 embedding 模型、cross-encoder reranker 的替换接口”。
