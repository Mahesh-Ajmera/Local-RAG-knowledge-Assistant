# Local RAG Pipeline Orchestration

A locally runnable, API-key-free RAG learning project using Python, LangChain,
LangGraph, ChromaDB, Hugging Face embeddings, Ollama and Streamlit.

## 1. Requirements

- Python 3.11 recommended
- 8 GB RAM minimum; 16 GB recommended for a more comfortable experience
- Free disk space for Python packages and model weights
- Internet access for the initial installation and model downloads
- Ollama installed locally: https://ollama.com/

The Llama 3.2 3B model needs several GB of disk space and sufficient RAM.
Performance depends on your CPU, RAM and GPU.

## 2. Install Ollama and download the local LLM

Install Ollama from https://ollama.com/ and open a terminal:

```bash
ollama pull llama3.2:3b
ollama run llama3.2:3b
```

The second command starts a local model session. Type `/bye` to leave it.
Keep the Ollama service running when using this RAG application.

Check the local model list:

```bash
ollama list
```

No OpenAI, Gemini or other API key is needed.

## 3. Create a Python environment

Open a terminal in this project folder.

Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

macOS / Linux:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks environment activation, use:
`Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`

## 4. Configure the project

Copy `.env.example` to `.env` if you want to change model names or settings.
The defaults work with the Ollama model above.

The first embedding-model use downloads:
`sentence-transformers/all-MiniLM-L6-v2`

This is a local model download, not a paid API call.

## 5. Add documents

Put PDF, DOCX or TXT files into:

```text
data/documents/
```

Use documents you have permission to process. Scanned PDFs may need OCR;
this starter project extracts selectable PDF text and does not perform OCR.

## 6. Ingest documents

```bash
python ingest.py
```

This performs:
1. Document loading
2. Text extraction
3. Chunking with overlap
4. Embedding generation
5. ChromaDB indexing and local persistence

## 7. Ask questions in the terminal

```bash
python ask.py
```

## 8. Run the web application

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit, normally http://localhost:8501.
Upload documents, save them, ingest them, and ask questions.

## 9. Important code map

| File | Responsibility |
|---|---|
| `rag_app/config.py` | Model names, paths and settings |
| `rag_app/ingestion.py` | Load documents and create chunks |
| `rag_app/vector_store.py` | Local embeddings and ChromaDB |
| `rag_app/graph.py` | LangGraph retrieval and generation nodes |
| `ingest.py` | Batch ingestion command |
| `ask.py` | Terminal question-answering client |
| `app.py` | Streamlit user interface |

## 10. How to explain the flow in an interview

**Offline ingestion path**

Document -> Loader -> Text splitter -> Embedding model -> ChromaDB

**Online question-answering path (all local in this project)**

Question -> LangGraph retrieve node -> Chroma similarity search ->
Retrieved chunks -> LangGraph generate node -> Prompt + local Ollama LLM ->
Grounded answer + source references

In this project, "online path" means the query-time path, not a public internet
service. The model and vector database run on the local computer.

## 11. Key concepts

- Chunk size: maximum target size of each text chunk.
- Chunk overlap: repeated text between neighboring chunks to reduce boundary loss.
- Embedding: numerical representation of text used for semantic comparison.
- Vector database: stores embeddings and metadata for similarity retrieval.
- Top-k: number of nearest chunks retrieved for a question.
- Distance score: Chroma's distance value; lower is generally closer for the
  default embedding-space distance metric. It is not a probability.
- Grounding: instructing the LLM to answer from retrieved evidence.
- Orchestration: coordinating retrieval and generation as graph nodes.

## 12. Limitations and production hardening

This is a complete end-to-end local reference implementation, but not a
certified enterprise deployment. Before production use, add:

- Authentication, authorization and tenant-level data isolation
- File validation, malware scanning, upload limits and secrets management
- OCR for scanned PDFs and robust table extraction
- Document versioning, deletion and reliable re-index/update workflows
- Hybrid retrieval, metadata filters and a cross-encoder reranker
- Automated retrieval and answer evaluation (Recall@k, MRR, faithfulness,
  answer relevance and citation correctness)
- Tracing, structured logs, latency and resource monitoring
- Tests, CI/CD, backups and deployment hardening
- A relevance threshold and a tested no-answer policy

The current example uses a local CPU embedding configuration for compatibility.
For better throughput, configure an appropriate device after confirming that
your PyTorch installation supports it.
