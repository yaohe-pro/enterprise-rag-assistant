import os
import json
import importlib
from datetime import datetime
import streamlit as st
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI


import rag_utils

rag_utils = importlib.reload(rag_utils)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
RUNTIME_DIR = os.path.join(BASE_DIR, "runtime")

load_dotenv(os.path.join(BASE_DIR, ".env"))

api_key = os.getenv("DEEPSEEK_API_KEY")
KNOWLEDGE_FOLDER_PATH = os.path.join(DATA_DIR, "docs")
CHAT_HISTORY_PATH = os.path.join(RUNTIME_DIR, "chat_history.json")
EVAL_CASES_PATH = os.path.join(BASE_DIR, "eval_cases.json")
EVAL_REPORTS_FOLDER = os.path.join(RUNTIME_DIR, "eval_reports")
RETRIEVER_VERSION = "2026-06-11-multi-docs"

os.makedirs(RUNTIME_DIR, exist_ok=True)
os.makedirs(EVAL_REPORTS_FOLDER, exist_ok=True)

def format_docs(docs):
    context_parts = []

    for doc in docs:
        source = doc.metadata["source"]
        chunk_id = doc.metadata["chunk_id"]
        text = doc.page_content

        context_part = f"来源文件：{source}\n分块编号：{chunk_id}\n内容：{text}"
        context_parts.append(context_part)

    return "\n\n".join(context_parts)


def build_sources(docs):
    sources = []

    for doc in docs:
        source = doc.metadata["source"]
        chunk_id = doc.metadata["chunk_id"]
        sources.append(f"{source} 第 {chunk_id} 块")

    return sources


def filter_citation_docs(question, docs):
    product_question_words = ["产品", "有哪些产品"]
    user_question_words = ["用户", "人群", "面向", "目标用户"]
    company_question_words = ["什么公司", "哪类公司", "做什么"]

    citation_docs = []

    for doc in docs:
        text = doc.page_content

        if any(word in question for word in product_question_words):
            if (
                "主要产品" in text
                or "产品包括" in text
                or "AI 学习助手" in text
                or "智能题库" in text
            ):
                citation_docs.append(doc)

        elif any(word in question for word in user_question_words):
            if "目标用户" in text or "大学生" in text or "培训机构" in text:
                citation_docs.append(doc)

        elif any(word in question for word in company_question_words):
            if "专注于人工智能教育产品" in text:
                citation_docs.append(doc)

    if citation_docs:
        return citation_docs

    return docs


def show_sources(sources):
    if not sources:
        st.caption("引用来源：无")
        return

    st.caption("引用来源：")
    for source in sources:
        st.caption(f"- {source}")


def show_citation_chunks(chunks):
    if not chunks:
        return

    with st.expander("查看引用原文片段"):
        for chunk in chunks:
            st.markdown(f"**来源：** {chunk['source']} 第 {chunk['chunk_id']} 块")
            st.write(chunk["text"])
            st.divider()


def build_retrieved_chunks(docs):
    chunks = []

    for doc in docs:
        chunks.append(
            {
                "source": doc.metadata["source"],
                "chunk_id": doc.metadata["chunk_id"],
                "text": doc.page_content,
            }
        )

    return chunks


def get_chunk_ids(docs):
    chunk_ids = []

    for doc in docs:
        chunk_ids.append(doc.metadata["chunk_id"])

    return chunk_ids


def rerank_docs(question, docs):
    product_question_words = ["产品", "有哪些产品"]
    user_question_words = ["用户", "人群", "面向", "目标用户"]

    def score_doc(doc):
        text = doc.page_content
        score = 0

        if any(word in question for word in product_question_words):
            if "主要产品" in text:
                score = score + 10
            if "产品包括" in text:
                score = score + 8
            if "AI 学习助手" in text or "智能题库" in text:
                score = score + 6

        if any(word in question for word in user_question_words):
            if "目标用户" in text:
                score = score + 10
            if "大学生" in text or "培训机构" in text:
                score = score + 6

        return score

    return sorted(docs, key=score_doc, reverse=True)


def build_retrieval_debug_notes(question, raw_chunk_ids, reranked_chunk_ids, chunks):
    notes = []

    notes.append(f"用户问题：{question}")
    notes.append(f"检索器原始召回顺序：{raw_chunk_ids}")

    if raw_chunk_ids != reranked_chunk_ids:
        notes.append(f"经过重排序后，分块顺序变为：{reranked_chunk_ids}")
    else:
        notes.append("重排序前后顺序一致，说明当前问题下候选资料排序没有被调整。")

    if "产品" in question:
        notes.append("问题包含“产品”，因此优先把包含“主要产品、产品包括、AI 学习助手、智能题库”的分块排到前面。")
    elif any(word in question for word in ["用户", "人群", "面向", "目标用户"]):
        notes.append("问题和用户/人群有关，因此优先把包含“目标用户、大学生、培训机构”的分块排到前面。")
    else:
        notes.append("当前问题没有命中特定业务规则，主要依赖混合检索器本身的排序。")

    final_chunk_ids = []
    for chunk in chunks:
        final_chunk_ids.append(chunk["chunk_id"])

    notes.append(f"最终送给大模型的分块：{final_chunk_ids}")

    return notes


def show_retrieval_debug_notes(notes):
    if not notes:
        return

    with st.expander("查看本轮检索过程解释"):
        for note in notes:
            st.write(f"- {note}")


def show_retrieved_chunks(chunks, label="查看本次检索到的资料"):
    if not chunks:
        return

    chunk_ids = []

    for chunk in chunks:
        chunk_ids.append(chunk["chunk_id"])

    st.caption(f"本次召回分块：{chunk_ids}")

    with st.expander(label):
        for chunk in chunks:
            st.markdown(f"**来源：** {chunk['source']} 第 {chunk['chunk_id']} 块")
            st.write(chunk["text"])
            st.divider()


def load_eval_cases():
    if not os.path.exists(EVAL_CASES_PATH):
        return []

    with open(EVAL_CASES_PATH, "r", encoding="utf-8") as file:
        eval_cases = json.load(file)

    valid_eval_cases = []

    for eval_case in eval_cases:
        expected_type = eval_case.get("expected_type", "keyword")

        if "question" not in eval_case:
            continue

        if expected_type == "no_answer":
            valid_eval_cases.append(
                {
                    "question": eval_case["question"],
                    "expected_type": "no_answer",
                    "expected_file": "",
                    "expected_keyword": "",
                }
            )
        elif "expected_file" in eval_case and "expected_keyword" in eval_case:
            eval_case["expected_type"] = "keyword"
            valid_eval_cases.append(eval_case)

    return valid_eval_cases


def save_eval_cases(eval_cases):
    with open(EVAL_CASES_PATH, "w", encoding="utf-8") as file:
        json.dump(eval_cases, file, ensure_ascii=False, indent=2)


def add_eval_case(question, expected_type, expected_file, expected_keyword):
    eval_cases = load_eval_cases()
    eval_cases.append(
        {
            "question": question,
            "expected_type": expected_type,
            "expected_file": expected_file,
            "expected_keyword": expected_keyword,
        }
    )
    save_eval_cases(eval_cases)


def delete_eval_case(case_index):
    eval_cases = load_eval_cases()

    if 0 <= case_index < len(eval_cases):
        eval_cases.pop(case_index)
        save_eval_cases(eval_cases)


def run_retrieval_eval(retriever, eval_cases):
    records = []
    correct_count = 0

    for eval_case in eval_cases:
        question = eval_case["question"]
        expected_type = eval_case.get("expected_type", "keyword")
        expected_file = eval_case.get("expected_file", "")
        expected_keyword = eval_case.get("expected_keyword", "")

        raw_docs = retriever.invoke(question)
        docs = rerank_docs(question, raw_docs)
        retrieved_chunks = build_retrieved_chunks(docs)
        is_correct = False

        if expected_type == "no_answer":
            is_correct = True

            for doc in docs:
                text = doc.page_content

                if expected_keyword and expected_keyword in text:
                    is_correct = False

        else:
            for doc in docs:
                source_file = os.path.basename(doc.metadata["source"])
                text = doc.page_content

                if source_file == expected_file and expected_keyword in text:
                    is_correct = True

        if is_correct:
            correct_count = correct_count + 1

        records.append(
            {
                "question": question,
                "expected_type": expected_type,
                "expected_file": expected_file,
                "expected_keyword": expected_keyword,
                "retrieved_chunks": retrieved_chunks,
                "is_correct": is_correct,
            }
        )

    accuracy = 0
    if eval_cases:
        accuracy = correct_count / len(eval_cases)

    return {
        "test_count": len(eval_cases),
        "correct_count": correct_count,
        "accuracy": accuracy,
        "records": records,
    }


def run_answer_eval(retriever, chain, eval_cases):
    records = []
    correct_count = 0

    for eval_case in eval_cases:
        question = eval_case["question"]
        expected_type = eval_case.get("expected_type", "keyword")
        expected_keyword = eval_case.get("expected_keyword", "")

        raw_docs = retriever.invoke(question)
        docs = rerank_docs(question, raw_docs)
        retrieved_chunks = build_retrieved_chunks(docs)
        context = format_docs(docs)

        answer = chain.invoke(
            {
                "context": context,
                "question": question,
            }
        )

        if expected_type == "no_answer":
            is_correct = "根据已有资料无法回答" in answer
        else:
            is_correct = expected_keyword in answer

        if is_correct:
            correct_count = correct_count + 1

        records.append(
            {
                "question": question,
                "expected_type": expected_type,
                "expected_keyword": expected_keyword,
                "answer": answer,
                "retrieved_chunks": retrieved_chunks,
                "is_correct": is_correct,
            }
        )

    accuracy = 0
    if eval_cases:
        accuracy = correct_count / len(eval_cases)

    return {
        "test_count": len(eval_cases),
        "correct_count": correct_count,
        "accuracy": accuracy,
        "records": records,
    }


def build_eval_export_report(eval_report):
    return {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "project": "企业知识库 RAG 助手",
        "retriever_version": RETRIEVER_VERSION,
        "knowledge_folder": KNOWLEDGE_FOLDER_PATH,
        "knowledge_files": knowledge_files,
        "total_chunk_count": total_chunk_count,
        "parameters": {
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "vector_k": vector_k,
            "bm25_k": bm25_k,
            "vector_weight": vector_weight,
            "bm25_weight": bm25_weight,
        },
        "eval_result": eval_report,
    }


def save_eval_report_to_file(eval_report):
    os.makedirs(EVAL_REPORTS_FOLDER, exist_ok=True)

    created_at = eval_report["created_at"]
    safe_created_at = created_at.replace(":", "-")
    file_name = f"retrieval_eval_{safe_created_at}.json"
    file_path = os.path.join(EVAL_REPORTS_FOLDER, file_name)

    with open(file_path, "w", encoding="utf-8") as file:
        json.dump(eval_report, file, ensure_ascii=False, indent=2)

    return file_path


def load_eval_report_summaries():
    if not os.path.exists(EVAL_REPORTS_FOLDER):
        return []

    summaries = []

    for file_name in sorted(os.listdir(EVAL_REPORTS_FOLDER), reverse=True):
        if not file_name.endswith(".json"):
            continue

        file_path = os.path.join(EVAL_REPORTS_FOLDER, file_name)

        try:
            with open(file_path, "r", encoding="utf-8") as file:
                report = json.load(file)
        except json.JSONDecodeError:
            continue

        eval_result = report.get("eval_result", {})
        parameters = report.get("parameters", {})

        summaries.append(
            {
                "file_name": file_name,
                "created_at": report.get("created_at", "-"),
                "accuracy": eval_result.get("accuracy", "-"),
                "correct_count": eval_result.get("correct_count", "-"),
                "test_count": eval_result.get("test_count", "-"),
                "chunk_size": parameters.get("chunk_size", "-"),
                "chunk_overlap": parameters.get("chunk_overlap", "-"),
                "vector_k": parameters.get("vector_k", "-"),
                "bm25_k": parameters.get("bm25_k", "-"),
                "vector_weight": parameters.get("vector_weight", "-"),
                "bm25_weight": parameters.get("bm25_weight", "-"),
            }
        )

    return summaries


def build_eval_comparison_rows(summaries):
    rows = []

    for summary in summaries:
        rows.append(
            {
                "时间": summary["created_at"],
                "命中率": summary["accuracy"],
                "命中数": f"{summary['correct_count']}/{summary['test_count']}",
                "chunk_size": summary["chunk_size"],
                "chunk_overlap": summary["chunk_overlap"],
                "向量 k": summary["vector_k"],
                "BM25 k": summary["bm25_k"],
                "向量权重": summary["vector_weight"],
                "BM25 权重": summary["bm25_weight"],
                "报告文件": summary["file_name"],
            }
        )

    return rows


def find_best_eval_summary(summaries):
    valid_summaries = []

    for summary in summaries:
        if isinstance(summary["accuracy"], (int, float)):
            valid_summaries.append(summary)

    if not valid_summaries:
        return None

    return max(valid_summaries, key=lambda summary: summary["accuracy"])


def build_retrieval_settings(
    raw_chunk_ids=None,
    reranked_chunk_ids=None,
    citation_chunk_ids=None,
):
    return {
        "vector_k": vector_k,
        "bm25_k": bm25_k,
        "vector_weight": vector_weight,
        "bm25_weight": bm25_weight,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "raw_chunk_ids": raw_chunk_ids or [],
        "reranked_chunk_ids": reranked_chunk_ids or [],
        "citation_chunk_ids": citation_chunk_ids or [],
    }


def show_retrieval_settings(settings):
    if not settings:
        return

    vector_k_value = settings.get("vector_k", "-")
    bm25_k_value = settings.get("bm25_k", "-")
    vector_weight_value = settings.get("vector_weight", "-")
    bm25_weight_value = settings.get("bm25_weight", "-")
    chunk_size_value = settings.get("chunk_size", "-")
    chunk_overlap_value = settings.get("chunk_overlap", "-")
    raw_chunk_ids = settings.get("raw_chunk_ids", [])
    reranked_chunk_ids = settings.get("reranked_chunk_ids", [])
    citation_chunk_ids = settings.get("citation_chunk_ids", [])

    st.caption(
        "当时检索参数："
        f"向量 k={vector_k_value}，"
        f"BM25 k={bm25_k_value}，"
        f"向量权重={vector_weight_value}，"
        f"BM25 权重={bm25_weight_value}，"
        f"chunk_size={chunk_size_value}，"
        f"chunk_overlap={chunk_overlap_value}"
    )

    if raw_chunk_ids:
        st.caption(f"原始召回分块：{raw_chunk_ids}")

    if reranked_chunk_ids:
        st.caption(f"重排序后分块：{reranked_chunk_ids}")

    if citation_chunk_ids:
        st.caption(f"最终引用分块：{citation_chunk_ids}")


def load_chat_history():
    if not os.path.exists(CHAT_HISTORY_PATH):
        return []

    try:
        with open(CHAT_HISTORY_PATH, "r", encoding="utf-8") as file:
            return json.load(file)
    except json.JSONDecodeError:
        return []


def save_chat_history(messages):
    with open(CHAT_HISTORY_PATH, "w", encoding="utf-8") as file:
        json.dump(messages, file, ensure_ascii=False, indent=2)


def safe_file_name(file_name):
    allowed_chars = []

    for char in file_name:
        if char.isalnum() or char in [".", "_", "-"]:
            allowed_chars.append(char)
        else:
            allowed_chars.append("_")

    safe_name = "".join(allowed_chars)

    if not safe_name.endswith(".txt"):
        safe_name = safe_name + ".txt"

    return safe_name


def save_uploaded_text_file(uploaded_file, folder_path):
    file_name = safe_file_name(uploaded_file.name)
    file_path = os.path.join(folder_path, file_name)
    content = uploaded_file.getvalue().decode("utf-8")

    with open(file_path, "w", encoding="utf-8") as file:
        file.write(content)

    return file_name


def delete_knowledge_file(folder_path, file_name):
    safe_name = safe_file_name(file_name)
    file_path = os.path.join(folder_path, safe_name)

    if os.path.exists(file_path):
        os.remove(file_path)


def build_folder_signature(folder_path):
    signatures = []

    for file_name in sorted(os.listdir(folder_path)):
        if not file_name.endswith(".txt"):
            continue

        file_path = os.path.join(folder_path, file_name)
        signatures.append(f"{file_name}:{os.path.getmtime(file_path)}")

    return "|".join(signatures)


@st.cache_data
def load_chunk_overview(folder_path, folder_signature, chunk_size, chunk_overlap):
    documents = rag_utils.create_documents_from_folder(
        folder_path,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    overview = {}

    for document in documents:
        source = document.metadata["source"]
        file_name = os.path.basename(source)

        if file_name not in overview:
            overview[file_name] = []

        overview[file_name].append(
            {
                "chunk_id": document.metadata["chunk_id"],
                "text": document.page_content,
            }
        )

    return overview


@st.cache_resource
def load_retriever(
    folder_path,
    folder_signature,
    retriever_version,
    vector_k,
    bm25_k,
    vector_weight,
    bm25_weight,
    chunk_size,
    chunk_overlap,
):
    retriever = rag_utils.create_ensemble_retriever_from_folder(
        folder_path,
        vector_k=vector_k,
        bm25_k=bm25_k,
        vector_weight=vector_weight,
        bm25_weight=bm25_weight,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return retriever


@st.cache_resource
def load_chain():
    template = """你是一个严谨的知识库问答助手。
请只根据下面提供的资料回答用户问题。
如果资料中没有答案，请回答：根据已有资料无法回答。

【资料】
{context}

【用户问题】
{question}

【回答】
"""

    prompt_template = PromptTemplate.from_template(template)

    llm = ChatOpenAI(
        model="deepseek-chat",
        api_key=api_key,
        base_url="https://api.deepseek.com",
    )

    chain = prompt_template | llm | StrOutputParser()

    return chain


st.set_page_config(
    page_title="企业知识库 RAG 助手",
    page_icon="📚",
    layout="wide",
)

st.title("企业知识库 RAG 助手")

st.sidebar.header("知识库设置")
knowledge_folder_signature = build_folder_signature(KNOWLEDGE_FOLDER_PATH)
knowledge_files = []
for file_name in sorted(os.listdir(KNOWLEDGE_FOLDER_PATH)):
    if file_name.endswith(".txt"):
        knowledge_files.append(file_name)

st.sidebar.subheader("切块参数")
chunk_size = st.sidebar.slider(
    "chunk_size",
    min_value=30,
    max_value=200,
    value=40,
    step=10,
)
chunk_overlap = st.sidebar.slider(
    "chunk_overlap",
    min_value=0,
    max_value=80,
    value=10,
    step=5,
)

if chunk_overlap >= chunk_size:
    chunk_overlap = max(0, chunk_size - 5)
    st.sidebar.warning("chunk_overlap 必须小于 chunk_size，系统已自动调小。")

chunk_overview = load_chunk_overview(
    KNOWLEDGE_FOLDER_PATH,
    knowledge_folder_signature,
    chunk_size,
    chunk_overlap,
)
total_chunk_count = 0
for chunks in chunk_overview.values():
    total_chunk_count = total_chunk_count + len(chunks)

st.sidebar.write("当前知识库文件夹：data/docs")
st.sidebar.write(f"文档数量：{len(knowledge_files)}")
st.sidebar.write(f"分块数量：{total_chunk_count}")
st.sidebar.write(f"当前切块：size={chunk_size} / overlap={chunk_overlap}")
st.sidebar.write("检索方式：向量检索 + BM25 混合检索")

uploaded_file = st.sidebar.file_uploader(
    "上传新的 txt 文档",
    type=["txt"],
)

if uploaded_file is not None and st.session_state.get("last_uploaded_file_name") != uploaded_file.name:
    try:
        saved_file_name = save_uploaded_text_file(uploaded_file, KNOWLEDGE_FOLDER_PATH)
        st.session_state["last_uploaded_file_name"] = uploaded_file.name
        load_retriever.clear()
        st.session_state["messages"] = []
        save_chat_history(st.session_state["messages"])
        st.sidebar.success(f"已上传：{saved_file_name}")
        st.rerun()
    except UnicodeDecodeError:
        st.sidebar.error("上传失败：请确认文件是 UTF-8 编码的 txt 文档。")

with st.sidebar.expander("管理知识库文档"):
    if not knowledge_files:
        st.write("当前没有知识库文档。")

    for file_name in knowledge_files:
        col_file, col_delete = st.columns([3, 1])
        col_file.write(file_name)

        if len(knowledge_files) == 1:
            col_delete.button(
                "删除",
                key=f"delete_{file_name}",
                disabled=True,
            )
        elif col_delete.button("删除", key=f"delete_{file_name}"):
            delete_knowledge_file(KNOWLEDGE_FOLDER_PATH, file_name)
            load_retriever.clear()
            st.session_state["messages"] = []
            save_chat_history(st.session_state["messages"])
            st.rerun()

st.sidebar.subheader("检索参数")
vector_k = st.sidebar.slider("向量检索 k", min_value=1, max_value=4, value=2)
bm25_k = st.sidebar.slider("BM25 k", min_value=1, max_value=4, value=2)
vector_weight = st.sidebar.slider(
    "向量权重",
    min_value=0.0,
    max_value=1.0,
    value=0.5,
    step=0.1,
)
bm25_weight = round(1.0 - vector_weight, 1)
st.sidebar.write(f"混合权重：向量 {vector_weight} / BM25 {bm25_weight}")
st.sidebar.write(f"检索器版本：{RETRIEVER_VERSION}")

if vector_k == 1 and bm25_k == 1:
    st.sidebar.warning("当前 k 较小，可能漏掉答案分块。建议调到 2 或更高。")

if vector_weight == 0.0:
    st.sidebar.info("当前只使用 BM25 权重，结果会更偏关键词匹配。")
elif vector_weight == 1.0:
    st.sidebar.info("当前只使用向量权重，结果会更偏语义匹配。")

with st.sidebar.expander("查看分块统计"):
    if not chunk_overview:
        st.write("当前没有分块。")

    for file_name, chunks in chunk_overview.items():
        st.markdown(f"**{file_name}：{len(chunks)} 个分块**")

        for chunk in chunks:
            st.caption(f"第 {chunk['chunk_id']} 块")
            st.write(chunk["text"])

        st.divider()

with st.sidebar.expander("查看知识库内容"):
    for file_name in knowledge_files:
        file_path = os.path.join(KNOWLEDGE_FOLDER_PATH, file_name)
        st.markdown(f"**{file_name}**")

        with open(file_path, "r", encoding="utf-8") as file:
            content = file.read()

        st.text(content)
        st.divider()

if st.sidebar.button("清空聊天记录"):
    st.session_state["messages"] = []
    save_chat_history(st.session_state["messages"])
    st.rerun()

if st.sidebar.button("重建检索器"):
    load_retriever.clear()
    st.session_state["messages"] = []
    save_chat_history(st.session_state["messages"])
    st.rerun()

if api_key is None:
    st.error("没有读取到 DEEPSEEK_API_KEY，请检查 .env 文件。")
    st.stop()

retriever = load_retriever(
    KNOWLEDGE_FOLDER_PATH,
    knowledge_folder_signature,
    RETRIEVER_VERSION,
    vector_k,
    bm25_k,
    vector_weight,
    bm25_weight,
    chunk_size,
    chunk_overlap,
)
chain = load_chain()
eval_cases = load_eval_cases()

with st.sidebar.expander("检索评估"):
    st.write("用固定测试问题检查当前检索参数。")
    st.write(f"测试问题数量：{len(eval_cases)}")

    with st.expander("查看评估用例"):
        if not eval_cases:
            st.write("当前没有评估用例。")

        for index, eval_case in enumerate(eval_cases):
            col_case, col_delete = st.columns([4, 1])
            col_case.write(f"问题：{eval_case['question']}")

            if eval_case["expected_type"] == "no_answer":
                col_case.caption(
                    f"期望：资料中不要命中 “{eval_case['expected_keyword']}”"
                )
            else:
                col_case.caption(
                    f"期望：{eval_case['expected_file']} 包含 “{eval_case['expected_keyword']}”"
                )

            if col_delete.button("删除", key=f"delete_eval_case_{index}"):
                delete_eval_case(index)
                st.rerun()

    with st.form("add_eval_case_form"):
        st.write("新增评估用例")
        new_eval_question = st.text_input("测试问题")
        new_expected_type = st.selectbox(
            "评估类型",
            ["keyword", "no_answer"],
            format_func=lambda value: "命中关键词" if value == "keyword" else "不可回答",
        )
        new_expected_file = st.selectbox("期望命中文件", knowledge_files)
        new_expected_keyword = st.text_input("期望关键词 / 不应命中关键词")
        submitted_eval_case = st.form_submit_button("保存评估用例")

        if submitted_eval_case:
            if not new_eval_question or not new_expected_keyword:
                st.warning("请填写测试问题和期望关键词。")
            else:
                add_eval_case(
                    new_eval_question,
                    new_expected_type,
                    new_expected_file,
                    new_expected_keyword,
                )
                st.success("评估用例已保存。")
                st.rerun()

    if st.button("运行检索评估"):
        eval_report = run_retrieval_eval(retriever, eval_cases)
        st.session_state["last_eval_report"] = build_eval_export_report(eval_report)
        st.write(f"命中数量：{eval_report['correct_count']} / {eval_report['test_count']}")
        st.write(f"命中率：{eval_report['accuracy']:.2f}")

        for record in eval_report["records"]:
            if record["is_correct"]:
                st.success(record["question"])
            else:
                st.error(record["question"])

            if record["expected_type"] == "no_answer":
                st.caption(
                    "期望："
                    f"资料中不要命中 “{record['expected_keyword']}”"
                )
            else:
                st.caption(
                    "期望："
                    f"{record['expected_file']} 包含 “{record['expected_keyword']}”"
                )

            chunk_labels = []
            for chunk in record["retrieved_chunks"]:
                source_file = os.path.basename(chunk["source"])
                chunk_labels.append(f"{source_file} 第 {chunk['chunk_id']} 块")

            st.caption(f"实际召回：{chunk_labels}")

    if st.button("运行端到端问答评估"):
        with st.spinner("正在调用模型进行端到端评估..."):
            answer_eval_report = run_answer_eval(retriever, chain, eval_cases)

        st.write(
            f"回答命中数量：{answer_eval_report['correct_count']} / {answer_eval_report['test_count']}"
        )
        st.write(f"回答命中率：{answer_eval_report['accuracy']:.2f}")

        for record in answer_eval_report["records"]:
            if record["is_correct"]:
                st.success(record["question"])
            else:
                st.error(record["question"])

            if record["expected_type"] == "no_answer":
                st.caption("期望：回答“根据已有资料无法回答”")
            else:
                st.caption(f"期望答案包含：“{record['expected_keyword']}”")

            with st.expander("查看模型回答"):
                st.write(record["answer"])

    if "last_eval_report" in st.session_state:
        eval_report_json = json.dumps(
            st.session_state["last_eval_report"],
            ensure_ascii=False,
            indent=2,
        )

        st.download_button(
            label="导出评估 JSON",
            data=eval_report_json,
            file_name="retrieval_eval_report.json",
            mime="application/json",
        )

        if st.button("保存评估到项目"):
            saved_report_path = save_eval_report_to_file(
                st.session_state["last_eval_report"]
            )
            st.success(f"已保存：{saved_report_path}")

    eval_report_summaries = load_eval_report_summaries()

    if eval_report_summaries:
        st.write("历史评估记录：")

        best_summary = find_best_eval_summary(eval_report_summaries)

        if best_summary is not None:
            st.success(
                "当前最佳："
                f"命中率 {best_summary['accuracy']}，"
                f"chunk={best_summary['chunk_size']}/{best_summary['chunk_overlap']}，"
                f"k={best_summary['vector_k']}/{best_summary['bm25_k']}，"
                f"权重={best_summary['vector_weight']}/{best_summary['bm25_weight']}"
            )

        comparison_rows = build_eval_comparison_rows(eval_report_summaries[:10])
        st.dataframe(
            comparison_rows,
            hide_index=True,
            use_container_width=True,
        )


if "messages" not in st.session_state:
    st.session_state["messages"] = load_chat_history()

st.sidebar.subheader("聊天记录")
st.sidebar.write(f"历史消息数量：{len(st.session_state.get('messages', []))}")
st.sidebar.write("保存位置：chat_history.json")

chat_history_json = json.dumps(
    st.session_state.get("messages", []),
    ensure_ascii=False,
    indent=2,
)

st.sidebar.download_button(
    label="导出聊天记录",
    data=chat_history_json,
    file_name="chat_history_export.json",
    mime="application/json",
)

answer_count = 0

for message in st.session_state["messages"]:
    if "role" not in message or "content" not in message:
        continue

    with st.chat_message(message["role"]):
        st.write(message["content"])
        if message["role"] == "assistant":
            answer_count = answer_count + 1
            show_retrieval_settings(message.get("retrieval_settings", {}))
            show_retrieval_debug_notes(message.get("retrieval_debug_notes", []))
            show_retrieved_chunks(
                message.get("retrieved_chunks", []),
                label=f"查看第 {answer_count} 轮回答检索到的资料",
            )
            show_sources(message.get("sources", []))
            show_citation_chunks(message.get("citation_chunks", []))

question = st.chat_input("请输入你的问题")

if question:
    with st.chat_message("user"):
        st.write(question)

    st.session_state["messages"].append(
        {
            "role": "user",
            "content": question,
        }
    )
    save_chat_history(st.session_state["messages"])

    with st.chat_message("assistant"):
        with st.spinner("正在检索知识库并生成回答..."):
            retrieved_docs = retriever.invoke(question)
            raw_chunk_ids = get_chunk_ids(retrieved_docs)
            retrieved_docs = rerank_docs(question, retrieved_docs)
            reranked_chunk_ids = get_chunk_ids(retrieved_docs)
            retrieved_chunks = build_retrieved_chunks(retrieved_docs)
            retrieval_debug_notes = build_retrieval_debug_notes(
                question,
                raw_chunk_ids,
                reranked_chunk_ids,
                retrieved_chunks,
            )
            context = format_docs(retrieved_docs)

            answer = chain.invoke(
                {
                    "context": context,
                    "question": question,
                }
            )

        st.write(answer)
        if "根据已有资料无法回答" in answer:
            sources = []
            citation_docs = []
            citation_chunks = []
        else:
            citation_docs = filter_citation_docs(question, retrieved_docs)
            sources = build_sources(citation_docs)
            citation_chunks = build_retrieved_chunks(citation_docs)

        citation_chunk_ids = get_chunk_ids(citation_docs)
        retrieval_settings = build_retrieval_settings(
            raw_chunk_ids,
            reranked_chunk_ids,
            citation_chunk_ids,
        )

        show_retrieval_settings(retrieval_settings)
        show_retrieval_debug_notes(retrieval_debug_notes)
        show_retrieved_chunks(retrieved_chunks)

        st.session_state["messages"].append(
            {
                "role": "assistant",
                "content": answer,
                "sources": sources,
                "citation_chunks": citation_chunks,
                "retrieved_chunks": retrieved_chunks,
                "retrieval_settings": retrieval_settings,
                "retrieval_debug_notes": retrieval_debug_notes,
            }
        )
        save_chat_history(st.session_state["messages"])

        show_sources(sources)
        show_citation_chunks(citation_chunks)
