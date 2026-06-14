# Enterprise RAG Assistant

一个可本地运行的企业知识库 RAG 助手。项目支持多文档知识库、文档上传删除、混合检索、rerank、引用原文、检索过程解释，以及检索评估和端到端问答评估。

## 功能亮点

- 多文档 txt 知识库
- Streamlit 网页聊天界面
- 文档上传、删除、预览
- 分块统计和 `chunk_size / chunk_overlap` 调节
- 向量检索 + BM25 混合检索
- 轻量业务 rerank
- 引用来源过滤和引用原文查看
- 检索过程解释
- 聊天历史本地保存
- 评估用例新增、删除
- 检索评估和端到端问答评估
- 评估报告导出和历史对比

## 技术栈

- Python
- Streamlit
- LangChain
- Chroma
- sentence-transformers
- BM25 / rank_bm25
- jieba
- DeepSeek API

## 项目结构

```text
enterprise-rag-assistant/
├── app/
│   ├── streamlit_app.py
│   └── rag_utils.py
├── data/
│   └── docs/
│       ├── company_intro.txt
│       ├── employee_policy.txt
│       └── test.txt
├── eval_cases.json
├── DEMO_SCRIPT.md
├── RESUME_PROJECT.md
├── PROJECT_REVIEW.md
├── GITHUB_PREP_CHECKLIST.md
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

运行后会自动生成：

```text
runtime/
├── chat_history.json
└── eval_reports/
```

这些运行时文件已被 `.gitignore` 忽略。

## 安装

```bash
cd enterprise-rag-assistant
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 配置

复制环境变量模板：

```bash
cp .env.example .env
```

编辑 `.env`：

```text
DEEPSEEK_API_KEY=你的 DeepSeek API Key
```

如果你已经把 embedding 模型下载到本地，也可以设置：

```text
LOCAL_EMBEDDING_MODEL_PATH=/path/to/paraphrase-multilingual-MiniLM-L12-v2
```

## 运行

```bash
streamlit run app/streamlit_app.py
```

浏览器打开：

```text
http://localhost:8501
```

## 示例问题

```text
蓝海科技有哪些产品？
蓝海科技的目标用户是谁？
蓝海科技的办公时间是什么？
蓝海科技的年假制度是什么？
蓝海科技的 CEO 是谁？
```

当资料中没有答案时，系统应回答：

```text
根据已有资料无法回答。
```

## RAG 流程

```mermaid
flowchart TD
    A["用户提问"] --> B["读取 data/docs 文档"]
    B --> C["文本切块"]
    C --> D["向量检索"]
    C --> E["BM25 检索"]
    D --> F["混合检索"]
    E --> F
    F --> G["rerank 重排序"]
    G --> H["构造 Prompt"]
    H --> I["DeepSeek 生成回答"]
    I --> J["展示答案、引用来源和原文证据"]
    G --> K["检索评估"]
    I --> L["端到端问答评估"]
```

## 评估

评估用例保存在：

```text
eval_cases.json
```

页面支持两种评估：

- 检索评估：只判断正确资料是否被找回，不调用大模型。
- 端到端问答评估：调用 DeepSeek 生成答案，再检查回答是否符合预期。

评估报告可以下载，也可以保存到：

```text
runtime/eval_reports/
```

## 文档

- `DEMO_SCRIPT.md`：面试或录屏演示流程
- `RESUME_PROJECT.md`：简历项目描述和 1 分钟介绍
- `PROJECT_REVIEW.md`：项目复盘、问题排查和解决方案
- `GITHUB_PREP_CHECKLIST.md`：提交 GitHub 前检查清单

## 注意事项

- 不要提交 `.env`
- 不要提交 `.venv`
- 不要提交 `runtime/`
- 如果本地首次加载 embedding 模型较慢，属于正常现象
