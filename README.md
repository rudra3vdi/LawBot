# LegalLens – RAG + LLM + AI Legal Aid

LegalLens is a Retrieval-Augmented Generation (RAG) based AI Legal Assistant designed to provide context-grounded answers from uploaded legal PDF documents. The system ensures responses are strictly derived from document content, minimizing hallucinations and improving reliability for legal research and analysis.

The architecture supports both local and cloud-based large language models, making it flexible for development, experimentation, and deployment.

---

## Overview

LegalLens enables the users to:

- Upload legal documents (acts, case files, contracts, policies, etc.)
- Perform semantic search over document content
- Generate context-aware answers using a configurable LLM backend
- Operate fully offline using local models or leverage a cloud LLM via API

The system follows a modular RAG pipeline separating document processing, retrieval, and generation layers.

---

## System Architecture

<img width="1726" height="2543" alt="Flowchart" src="https://github.com/user-attachments/assets/557569e6-3006-40f5-b33b-e6f7789c85f1" />


---

## Core Features

- PDF ingestion and text extraction
- Recursive chunking with overlap for better semantic retrieval
- Embedding generation using Sentence Transformers (`all-MiniLM-L6-v2`)
- FAISS-based vector similarity search
- Configurable LLM backend: Groq API (cloud), Ollama (local) or Hugging Face Transformers (local)
- Strict prompt design to prevent hallucinated responses
- Persistent local vector storage

---

## System Workflow

### Document Processing Phase
1. Upload PDF document.
2. Extract text using PDFPlumber.
3. Split text into overlapping chunks.
4. Generate embeddings using `all-MiniLM-L6-v2`.
5. Store embeddings in a FAISS vector index.

### Query Processing Phase
1. User submits a question.
2. FAISS performs Top-K similarity retrieval.
3. Retrieved chunks are aggregated as context.
4. Context is injected into a structured prompt.
5. Selected LLM generates a grounded response.

---

## Technology Stack

| Layer | Technology |
|--------|------------|
| Frontend | Streamlit |
| Orchestration | LangChain |
| Vector Store | FAISS |
| Embeddings | Sentence Transformers (`all-MiniLM-L6-v2`) |
| Cloud LLM | Groq API (`llama-3.3-70b-versatile`) |
| Local LLM | Ollama (`deepseek-r1:1.5b`) or Hugging Face (`Qwen/Qwen2.5-0.5B-Instruct`) |
| PDF Loader | PDFPlumber |

---

## Project Structure

```
LegalLens/
│
├── frontend.py           # Streamlit application
├── rag_pipeline.py       # Retrieval and LLM integration
├── vector_database.py    # PDF processing and FAISS management
├── requirements.txt
├── .env.example          # Configuration template (copy to .env)
├── pdfs/                 # Uploaded documents
└── vectorstore/          # Persisted FAISS index
```

---

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/rudra3vdi/LegalLens.git
cd LegalLens
```

### 2. Create Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

Windows:
```bash
venv\Scripts\activate
```

Mac/Linux:
```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Choose an LLM Backend

Copy the configuration template:

```bash
cp .env.example .env        # Windows: copy .env.example .env
```

Then pick one backend with `LLM_PROVIDER` in `.env`:

| `LLM_PROVIDER` | What you need |
|----------------|---------------|
| `groq` (cloud, best answers) | A free API key from https://console.groq.com/keys in `GROQ_API_KEY` |
| `ollama` (local) | Ollama from https://ollama.com/download, then `ollama pull deepseek-r1:1.5b` |
| `huggingface` (local) | Nothing extra; the model is downloaded on first run |

If `LLM_PROVIDER` is left empty, LegalLens uses Groq when `GROQ_API_KEY` is set and the local Hugging Face model otherwise. Model names can be changed with `GROQ_MODEL`, `OLLAMA_MODEL` and `HF_MODEL`.

The embedding model is downloaded automatically the first time a PDF is processed.

> **Note:** the default local Hugging Face model is small (0.5B parameters) so it runs on any laptop CPU. It answers questions about the document well but may answer off-topic questions from its own knowledge instead of saying "I don't know". For the most reliable, document-grounded answers use Groq, or a larger local model via `HF_MODEL` / `OLLAMA_MODEL`.

---

## Running the Application

```bash
streamlit run frontend.py
```

Access the application at:

```
http://localhost:8501
```

---

## Reliability and Hallucination Control

The prompt design enforces:

- Strict use of provided context
- No fabricated legal information
- A fallback response:

```
"I don't know based on the provided document."
```

This ensures document-grounded, reliable outputs suitable for legal assistance workflows.


---

## Author

**Rudra Trivedi** – [@rudra3vdi](https://github.com/rudra3vdi)
