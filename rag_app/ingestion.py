"""Load files, split them into chunks, and attach useful source metadata."""

from pathlib import Path
from typing import List

from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag_app.config import DOCUMENTS_DIR, CHUNK_SIZE, CHUNK_OVERLAP


SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}


def load_one_file(file_path: Path) -> List[Document]:
    """Use the appropriate loader based on the file extension."""
    suffix = file_path.suffix.lower()

    if suffix == ".pdf":
        # PyPDFLoader stores page information in each document's metadata.
        loaded_docs = PyPDFLoader(str(file_path)).load()
    elif suffix == ".docx":
        loaded_docs = Docx2txtLoader(str(file_path)).load()
    elif suffix == ".txt":
        loaded_docs = TextLoader(str(file_path), encoding="utf-8").load()
    else:
        return []

    # Keep a consistent source field for citations and traceability.
    for doc in loaded_docs:
        doc.metadata["source"] = file_path.name

    return loaded_docs


def load_all_documents(folder: Path = DOCUMENTS_DIR) -> List[Document]:
    """Read every supported document in the configured documents folder."""
    all_docs: List[Document] = []

    for file_path in sorted(folder.rglob("*")):
        if file_path.is_file() and file_path.suffix.lower() in SUPPORTED_EXTENSIONS:
            try:
                docs = load_one_file(file_path)
                all_docs.extend(docs)
                print(f"Loaded {file_path.name}: {len(docs)} page/document unit(s)")
            except Exception as exc:
                print(f"WARNING: Could not load {file_path.name}: {exc}")

    return all_docs


def split_documents(documents: List[Document]) -> List[Document]:
    """Split long documents into smaller, overlapping chunks.

    Overlap helps preserve meaning when an important sentence sits near a
    chunk boundary. Metadata such as source and PDF page is carried forward.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
        add_start_index=True,
    )
    return splitter.split_documents(documents)
