# GitHub 提交前检查清单

这份清单用于把当前目录作为独立作品集项目上传 GitHub。

## 项目目录

```text
enterprise-rag-assistant/
```

## 建议提交的文件

```text
app/
data/docs/
eval_cases.json
README.md
DEMO_SCRIPT.md
RESUME_PROJECT.md
PROJECT_REVIEW.md
GITHUB_PREP_CHECKLIST.md
requirements.txt
.env.example
.gitignore
```

## 不建议提交的文件

```text
.env
.venv/
__pycache__/
*.pyc
.DS_Store
runtime/
chroma/
chroma_db/
.cache/
```

## 提交前检查命令

### 1. 语法检查

```bash
python -m py_compile app/rag_utils.py
python -m py_compile app/streamlit_app.py
```

### 2. JSON 检查

```bash
python -m json.tool eval_cases.json
```

### 3. 运行检查

```bash
streamlit run app/streamlit_app.py
```

打开：

```text
http://localhost:8501
```

### 4. 功能检查

- 能看到知识库文档数量和分块数量。
- 能提问“蓝海科技有哪些产品？”并得到正确答案。
- 能展开引用原文片段。
- 能运行检索评估。
- 能运行端到端问答评估。
- 能导出评估 JSON。

### 5. 密钥检查

确认没有真实 API Key：

```bash
rg -n "sk-[A-Za-z0-9]|DEEPSEEK_API_KEY=sk-" . \
  -g '!**/.venv/**' \
  -g '!**/.env'
```

`.env.example` 里只能保留占位符，不能写真实 Key。

## 第一次提交命令

如果当前目录还没有 Git：

```bash
git init
git add .
git commit -m "Initial enterprise RAG assistant"
```

之后可以在 GitHub 创建仓库，并按 GitHub 页面提示添加 remote 和 push。

## 面试表达

可以这样说：

```text
我把学习过程中的 RAG 代码整理成了一个独立作品集项目，保留核心应用代码、示例知识库、评估用例和项目文档，同时通过 .gitignore 排除了密钥、虚拟环境、缓存、聊天历史和运行时报告。
```
