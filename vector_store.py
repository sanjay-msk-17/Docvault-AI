import shutil
from typing import List
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_core.documents import Document
from config import CHROMA_DIR, EMBED_MODEL, OLLAMA_BASE_URL, RETRIEVER_TOP_K


def get_embedding_function():
    """Initializes local Nomic embeddings via Ollama."""
    return OllamaEmbeddings(
        model=EMBED_MODEL,
        base_url=OLLAMA_BASE_URL
    )


def get_vector_store() -> Chroma:
    """Returns or creates the persistent ChromaDB vector store on D: drive."""
    return Chroma(
        collection_name="enterprise_knowledge",
        embedding_function=get_embedding_function(),
        persist_directory=str(CHROMA_DIR)
    )


def add_documents_to_store(chunks: List[Document]) -> int:
    """Adds document chunks into ChromaDB and returns total indexed chunks."""
    if not chunks:
        return 0
    store = get_vector_store()
    store.add_documents(documents=chunks)
    return len(chunks)


def get_retriever(top_k: int = RETRIEVER_TOP_K, filter_doc: str = None):
    """
    Returns a vector store retriever configured with similarity search.
    Supports metadata filtering to query a single document or all documents.
    """
    store = get_vector_store()
    search_kwargs = {"k": top_k}
    if filter_doc and filter_doc != "All Documents":
        search_kwargs["filter"] = {"source_name": filter_doc}

    return store.as_retriever(
        search_type="similarity",
        search_kwargs=search_kwargs
    )


def clear_vector_store():
    """
    Clears the ChromaDB collection using its native API.
    Avoids Windows OS file-locking (PermissionError WinError 32).
    """
    try:
        store = get_vector_store()
        store.delete_collection()
    except Exception as e:
        # Collection might already be empty or not yet initialized
        pass
