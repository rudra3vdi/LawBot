import os
from functools import lru_cache
from pathlib import Path

from langchain_community.document_loaders import PDFPlumberLoader
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Resolve paths relative to this file so the app works from any working directory.
BASE_DIR = Path(__file__).resolve().parent
PDFS_DIRECTORY = BASE_DIR / "pdfs"
FAISS_DB_PATH = BASE_DIR / "vectorstore" / "db_faiss"

EMBEDDING_MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)


def upload_pdf(file):
    """Save a Streamlit UploadedFile into the pdfs/ folder and return its path."""
    PDFS_DIRECTORY.mkdir(parents=True, exist_ok=True)

    # Keep only the base name so a crafted file name cannot escape pdfs/.
    file_path = PDFS_DIRECTORY / Path(file.name).name

    with open(file_path, "wb") as f:
        f.write(file.getbuffer())

    return str(file_path)


def load_pdf(file_path):
    loader = PDFPlumberLoader(str(file_path))
    return loader.load()


def create_chunks(documents):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )
    chunks = text_splitter.split_documents(documents)
    # Drop chunks that contain only whitespace (e.g. blank pages).
    return [c for c in chunks if c.page_content.strip()]


@lru_cache(maxsize=1)
def get_embedding_model():
    # Loading the model is slow, so it is created once per process.
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)


def create_vector_store(text_chunks):
    if not text_chunks:
        raise ValueError(
            "No text could be extracted from this PDF. "
            "It may be a scanned image; try a PDF with selectable text."
        )

    FAISS_DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    vector_store = FAISS.from_documents(text_chunks, get_embedding_model())
    vector_store.save_local(str(FAISS_DB_PATH))

    return vector_store


def load_vector_store():
    if not FAISS_DB_PATH.exists():
        raise ValueError("No vector database found. Upload a PDF first.")

    # The index is written by this app itself (create_vector_store), so loading
    # its pickle file is safe. Never point FAISS_DB_PATH at files you didn't create.
    return FAISS.load_local(
        str(FAISS_DB_PATH),
        get_embedding_model(),
        allow_dangerous_deserialization=True,
    )
