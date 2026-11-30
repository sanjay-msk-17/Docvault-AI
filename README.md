# 🔐 DocVault AI
**Private, Grounded Multi-Document Intelligence & Verification Vault**

DocVault AI is an offline, privacy-preserving Retrieval-Augmented Generation (RAG) system built with **LangChain**, **Ollama**, **ChromaDB**, and **Streamlit**. It enables users to upload multiple PDF documents, search across them with metadata filtering, and receive synthesized answers backed by exact page-level citations—running 100% locally with zero cloud API costs.

---

## ✨ Key Features

- **100% Local & Privacy-First:** Powered by local LLMs (`qwen2.5:3b`) and embeddings (`nomic-embed-text`) via **Ollama**. No data ever leaves your machine.
- **Hardware-Optimized:** Tuned specifically to run smoothly on **8 GB RAM** consumer laptops.
- **Multi-Document Search & Metadata Filtering:** Index multiple PDFs into a persistent ChromaDB store and filter queries to search across *all documents* or focus on a *single target document*.
- **Anti-Hallucination Guardrails:** Strict prompt grounding ensures answers are derived exclusively from the indexed context, with graceful fallbacks when information is missing.
- **High-Contrast Source Citations:** Expandable citation cards displaying the exact source file, page number, and text snippet.
- **Persistent Chat & Export:** Automatically saves conversation history locally and allows exporting individual answers (`.txt`) or full transcripts (`.md`).

---

## 🛠️ Tech Stack

| Component | Technology |
| :--- | :--- |
| **LLM Engine** | Ollama (`qwen2.5:3b`) |
| **Embeddings** | Ollama (`nomic-embed-text`, 8192 context window) |
| **Orchestration** | LangChain (LCEL) |
| **Vector Database** | ChromaDB (Persistent local HNSW + SQLite) |
| **Document Parser** | PyPDF (`PyPDFLoader` + `RecursiveCharacterTextSplitter`) |
| **Frontend UI** | Streamlit |
| **Language** | Python 3.13 |

---

## 🚀 Quick Start

### 1. Prerequisites
- Python 3.10+ (tested on Python 3.13)
- [Ollama](https://ollama.com/) installed and running

### 2. Pull Required Models
```bash
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
```

### 3. Clone & Setup Environment
```powershell
git clone https://github.com/<your-username>/docvault-ai.git
cd docvault-ai
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 4. Verify & Run
```powershell
# Optional: Generate a sample policy PDF for testing
python create_sample_pdf.py

# Verify Ollama & ChromaDB connection
python test_setup.py

# Launch the web application
streamlit run app.py
```

---

## 📁 Project Structure

```text
├── app.py                  # Streamlit UI, chat persistence, & citation rendering
├── rag_pipeline.py         # LangChain LCEL retrieval & synthesis pipeline
├── vector_store.py         # ChromaDB initialization & metadata filtering
├── document_loader.py      # PDF parsing & semantic text chunking
├── config.py               # Model names, chunk hyperparameters, & paths
├── test_setup.py           # System diagnostic script
├── create_sample_pdf.py    # Sample PDF generator for quick testing
└── requirements.txt        # Python dependencies
```
