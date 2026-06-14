import os


os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

EMBEDDING_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_LOCAL_EMBEDDING_MODEL_PATH = os.path.expanduser(
    "~/.cache/huggingface/hub/models--sentence-transformers--paraphrase-multilingual-MiniLM-L12-v2/snapshots/e8f8c211226b894fcb81acc59f3b34ba3efd5f42"
)
LOCAL_EMBEDDING_MODEL_PATH = os.getenv(
    "LOCAL_EMBEDDING_MODEL_PATH",
    DEFAULT_LOCAL_EMBEDDING_MODEL_PATH,
)


import jieba
from langchain.retrievers import EnsembleRetriever
from langchain_core.documents import Document
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.document_loaders import TextLoader
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter


def create_demo_documents():
    documents = [
        Document(
            page_content="蓝海科技是一家专注于人工智能教育产品的公司。",
            metadata={"source": "company_intro.txt", "chunk_id": 1},
        ),
        Document(
            page_content="蓝海科技的主要产品包括 AI 学习助手、智能题库系统和企业知识库问答系统。",
            metadata={"source": "company_intro.txt", "chunk_id": 2},
        ),
        Document(
            page_content="蓝海科技的目标用户包括大学生、培训机构、企业员工和知识管理团队。",
            metadata={"source": "company_intro.txt", "chunk_id": 3},
        ),
    ]

    return documents


def create_embeddings():
    model_name = EMBEDDING_MODEL_NAME
    model_kwargs = {}

    if LOCAL_EMBEDDING_MODEL_PATH and os.path.exists(LOCAL_EMBEDDING_MODEL_PATH):
        model_name = LOCAL_EMBEDDING_MODEL_PATH
        model_kwargs["local_files_only"] = True

    embeddings = HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs=model_kwargs,
    )

    return embeddings


def create_vector_store():
    documents = create_demo_documents()
    embeddings = create_embeddings()

    vector_store = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
    )

    return vector_store


def create_documents_from_file(file_path, chunk_size=40, chunk_overlap=10):
    loader = TextLoader(file_path, encoding="utf-8")
    raw_documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    documents = splitter.split_documents(raw_documents)

    for index, document in enumerate(documents):
        document.metadata["chunk_id"] = index + 1

    return documents


def create_documents_from_folder(folder_path, chunk_size=40, chunk_overlap=10):
    all_documents = []

    for file_name in sorted(os.listdir(folder_path)):
        if not file_name.endswith(".txt"):
            continue

        file_path = os.path.join(folder_path, file_name)
        documents = create_documents_from_file(
            file_path,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        for document in documents:
            document.metadata["source"] = file_path

        all_documents.extend(documents)

    return all_documents


def create_vector_store_from_file(file_path, chunk_size=40, chunk_overlap=10):
    documents = create_documents_from_file(
        file_path,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    embeddings = create_embeddings()

    vector_store = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
    )

    return vector_store


def create_vector_store_from_folder(folder_path, chunk_size=40, chunk_overlap=10):
    documents = create_documents_from_folder(
        folder_path,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    embeddings = create_embeddings()

    vector_store = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
    )

    return vector_store


def chinese_tokenizer(text):
    words = jieba.lcut(text)
    return words


def create_ensemble_retriever_from_file(
    file_path,
    vector_k=2,
    bm25_k=2,
    vector_weight=0.5,
    bm25_weight=0.5,
    chunk_size=40,
    chunk_overlap=10,
):
    documents = create_documents_from_file(
        file_path,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    embeddings = create_embeddings()

    vector_store = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
    )

    vector_retriever = vector_store.as_retriever(
        search_kwargs={"k": vector_k}
    )

    bm25_retriever = BM25Retriever.from_documents(
        documents,
        preprocess_func=chinese_tokenizer,
    )

    bm25_retriever.k = bm25_k

    ensemble_retriever = EnsembleRetriever(
        retrievers=[vector_retriever, bm25_retriever],
        weights=[vector_weight, bm25_weight],
    )

    return ensemble_retriever


def create_ensemble_retriever_from_folder(
    folder_path,
    vector_k=2,
    bm25_k=2,
    vector_weight=0.5,
    bm25_weight=0.5,
    chunk_size=40,
    chunk_overlap=10,
):
    documents = create_documents_from_folder(
        folder_path,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    embeddings = create_embeddings()

    vector_store = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
    )

    vector_retriever = vector_store.as_retriever(
        search_kwargs={"k": vector_k}
    )

    bm25_retriever = BM25Retriever.from_documents(
        documents,
        preprocess_func=chinese_tokenizer,
    )

    bm25_retriever.k = bm25_k

    ensemble_retriever = EnsembleRetriever(
        retrievers=[vector_retriever, bm25_retriever],
        weights=[vector_weight, bm25_weight],
    )

    return ensemble_retriever
