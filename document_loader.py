from pathlib import Path
from typing import List
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from config import CHUNK_SIZE, CHUNK_OVERLAP


def load_and_split_pdf(file_path: str | Path) -> List[Document]:
    """
    Loads a PDF file, parses each page with metadata,
    and splits into semantic chunks with overlap.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    # Load PDF using PyPDFLoader
    loader = PyPDFLoader(str(path))
    raw_pages = loader.load()

    # Normalize page numbers to 1-indexed and ensure clean filename
    for doc in raw_pages:
        page_num = doc.metadata.get("page", 0)
        doc.metadata["page"] = page_num + 1
        doc.metadata["source_name"] = path.name

    # Recursive text splitter ensures sentences and paragraphs are kept together
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", " ", ""]
    )

    chunks = text_splitter.split_documents(raw_pages)

    # Attach unique chunk index for citation tracking
    for idx, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = f"{path.stem}_chunk_{idx + 1}"

    return chunks
