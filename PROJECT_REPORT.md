# DocVault AI: Private Multi-Document RAG System
**Internship Project Report & Technical Specification Document**

---

## 1. Project Overview & Executive Summary

### 1.1 Project Title
**DocVault AI: Offline, Privacy-Preserving Multi-Document Retrieval-Augmented Generation (RAG) System**

### 1.2 Objective
To build an end-to-end, enterprise-grade Generative AI assistant capable of ingesting complex corporate documents (PDFs, policies, manuals, research papers), indexing them into a persistent vector database, and providing grounded, accurate answers with exact page-level source citations. 

### 1.3 Key Value Proposition
- **100% Data Privacy & Zero Cloud Costs:** Entire pipeline runs locally via **Ollama**; sensitive enterprise files never leave the machine.
- **Hardware-Optimized:** Tuned specifically for **8 GB RAM** systems using compact high-reasoning models (**Qwen 2.5 3B** / **Llama 3.2 3B**) and **Nomic Embeddings**.
- **Anti-Hallucination Guardrails:** Employs strict prompt-grounding and citation tracking so users can verify every claim against the original source document.
- **Enterprise Storage Layout:** Model weights and vector embeddings reside on large storage partitions (`D:\` drive with 700+ GB free) to avoid filling the primary Windows OS drive (`C:\`).

---

## 2. System Architecture & Workflow

### 2.1 High-Level Architecture Diagram

```mermaid
flowchart TD
    subgraph DataIngestion["1. Document Ingestion Pipeline"]
        A["User Uploads PDFs via Streamlit"] --> B["PyPDF Document Loader"]
        B --> C["RecursiveCharacterTextSplitter\n(Chunk Size: 800, Overlap: 120)"]
        C --> D["Nomic Embeddings Engine\n(nomic-embed-text via Ollama)"]
        D --> E[("ChromaDB Vector Store\n(Persistent on D: Drive)")]
    end

    subgraph QueryRetriever["2. Retrieval & Context Assembly"]
        F["User Query"] --> G["Similarity Search / MMR Retriever (k=4)"]
        E -.-> G
        G --> H["Relevant Chunks with Metadata\n(Source File, Page Number, Chunk ID)"]
    end

    subgraph GenerationPipeline["3. Generation & Guardrails"]
        H --> I["LangChain Prompt Template\n(Strict Grounding Instructions)"]
        F --> I
        I --> J["Ollama LLM Engine\n(qwen2.5:3b on D: Drive)"]
        J --> K["Structured Answer Generation"]
    end

    subgraph UIOutput["4. User Presentation"]
        K --> L["Streamlit Chat Interface"]
        H -.-> M["Expandable Source Inspection & Citations"]
        L --- M
    end
```

### 2.2 End-to-End Execution Flow (Step-by-Step)

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant UI as Streamlit UI
    participant Loader as Document Loader
    participant VDB as ChromaDB (D:\ Drive)
    participant LC as LangChain LCEL
    participant LLM as Ollama (qwen2.5:3b)

    User->>UI: Uploads PDF documents
    UI->>Loader: Parse PDF text & page metadata
    Loader->>Loader: Split text into overlapping chunks
    Loader->>VDB: Generate embeddings (nomic-embed-text) & persist
    VDB-->>UI: Indexing complete confirmation

    User->>UI: Submits question: "What is the policy on X?"
    UI->>LC: Pass query to retrieval chain
    LC->>VDB: Top-k vector similarity search
    VDB-->>LC: Return top 4 chunks + page metadata
    LC->>LLM: Formulate prompt: [Context + Rules + Query]
    LLM-->>LC: Stream answer tokens
    LC-->>UI: Render answer with clickable page citations
    UI-->>User: Display final response
```

---

## 3. Technology Stack & Specifications

| Component | Selected Technology | Specifications & Rationale |
| :--- | :--- | :--- |
| **Operating System** | Windows 10/11 (x64) | Tested on target platform with PowerShell execution. |
| **Runtime** | Python 3.13.11 | Modern Python environment with async support. |
| **LLM Engine** | **Ollama** | Local LLM server hosting quantized GGUF models. |
| **Primary LLM** | **`qwen2.5:3b`** | 3.09B parameters, ~1.9 GB download size, uses ~2.4 GB RAM. Ideal for 8 GB RAM machines. High reasoning and structured output score. |
| **Alternative LLM** | **`llama3.2:3b`** | Meta's latest compact architecture (~2.0 GB size, ~2.5 GB RAM). |
| **Embedding Model** | **`nomic-embed-text`** | 8192 context window, 768 dimensions, ~274 MB size, high MTEB retrieval score. |
| **Orchestration** | **LangChain (v0.3+)** | LangChain Expression Language (LCEL) for declarative chain construction. |
| **Vector Database** | **ChromaDB (Local)** | Embedded vector store saved directly to `D:\GEN AI 2\chroma_db`. |
| **Document Parser** | **PyPDF / pdfplumber** | Extracts clean text and attaches metadata (source path, page indices). |
| **Frontend UI** | **Streamlit (v1.40+)** | Python-native web application with streaming chat UI and file upload components. |

---

## 4. Project Directory Structure

```text
D:\GEN AI 2\
├── .env                       # Environment variables (OLLAMA_HOST, PERSIST_DIR)
├── requirements.txt           # Python dependencies
├── config.py                  # Global configurations (model names, chunk sizes)
├── document_loader.py         # PDF parsing, metadata enrichment, and chunking
├── vector_store.py            # ChromaDB initialization, embedding, and retriever
├── rag_pipeline.py            # LangChain LCEL prompt templates and retrieval chain
├── app.py                     # Streamlit frontend user interface
├── data/                      # Folder for uploaded user PDFs
│   └── sample_policy.pdf
├── chroma_db/                 # Persistent ChromaDB vector storage (on D: drive)
└── PROJECT_REPORT.md          # Technical report and documentation
```

---

## 5. Technical Blueprint & Module Logic

### 5.1 `config.py` (Configuration Hub)
- Sets Ollama model parameters: `LLM_MODEL = "qwen2.5:3b"`, `EMBED_MODEL = "nomic-embed-text"`.
- Configures chunking hyperparameters: `CHUNK_SIZE = 800`, `CHUNK_OVERLAP = 120`.
- Configures storage directories: `DATA_DIR = "D:/GEN AI 2/data"`, `CHROMA_DIR = "D:/GEN AI 2/chroma_db"`.
- Configures retriever: `TOP_K = 4`.

### 5.2 `document_loader.py` (Ingestion Engine)
- Uses `PyPDFLoader` to parse documents page by page.
- Attaches standardized metadata to every document:
  - `source`: File name (e.g., `Employee_Handbook.pdf`).
  - `page`: Exact page index (e.g., `Page 14`).
- Splits documents using `RecursiveCharacterTextSplitter`:
  - Separators: `["\n\n", "\n", " ", ""]`.
  - Ensures semantic coherence without cutting words or sentences in half.

### 5.3 `vector_store.py` (Vector Database & Embeddings)
- Instantiates `OllamaEmbeddings(model="nomic-embed-text")`.
- Connects to persistent `Chroma(persist_directory=CHROMA_DIR, embedding_function=...)`.
- Implements two key functions:
  1. `add_documents(chunks)`: Ingests new text chunks into ChromaDB.
  2. `get_retriever()`: Exposes a retriever with similarity search or Maximal Marginal Relevance (MMR) for diversity.

### 5.4 `rag_pipeline.py` (LangChain Orchestration)
- Defines a strict anti-hallucination prompt:
  ```text
  You are an expert enterprise research assistant. Use ONLY the provided context to answer the question.
  If the answer is not contained within the context, state clearly:
  "I cannot find the answer in the provided documents."
  Do not invent or extrapolate information.

  Context:
  {context}

  Question:
  {question}

  Answer (structured, professional, with bullet points if applicable):
  ```
- Implements an LCEL chain:
  ```python
  rag_chain = (
      {"context": retriever | format_docs, "question": RunnablePassthrough()}
      | prompt
      | llm
      | StrOutputParser()
  )
  ```
- Includes a citation extractor that pairs the final answer with the exact source documents and page numbers retrieved.

### 5.5 `app.py` (Interactive Streamlit Interface)
- **Sidebar:**
  - File uploader supporting multiple PDFs.
  - "Process & Index" button with real-time progress indicators.
  - "Clear Vector Database" button to reset context.
  - System status widget showing active Ollama model and storage statistics.
- **Main View:**
  - Chat interface (`st.chat_message`) with chat history persistence.
  - Token-by-token streaming output.
  - Expandable citation accordion (`st.expander("📚 View Cited Sources")`) showing exact text excerpts and page numbers.

---

## 6. Implementation Roadmap & Timeline

```mermaid
flowchart LR
    M1["Milestone 1\nEnvironment & Models\n(Day 1)"] --> M2["Milestone 2\nIngestion & Vector DB\n(Day 2)"]
    M2 --> M3["Milestone 3\nLangChain LCEL Chain\n(Day 3)"]
    M3 --> M4["Milestone 4\nStreamlit Frontend\n(Day 4)"]
    M4 --> M5["Milestone 5\nTesting & Viva Prep\n(Day 5)"]
```

1. **Milestone 1: Environment Setup**
   - Confirm Ollama models (`qwen2.5:3b`, `nomic-embed-text`) are active.
   - Install `requirements.txt` with compatible versions for Python 3.13 on Windows.
2. **Milestone 2: Data Pipeline & Storage**
   - Write and verify `config.py`, `document_loader.py`, and `vector_store.py`.
   - Test PDF ingestion and verify embeddings are written to `D:\GEN AI 2\chroma_db`.
3. **Milestone 3: Retrieval-Augmented Generation Chain**
   - Build `rag_pipeline.py` using LangChain LCEL.
   - Test retrieval accuracy and strict prompt grounding via CLI test script.
4. **Milestone 4: User Interface Development**
   - Implement `app.py` using Streamlit.
   - Connect file uploader, chat history, and expandable citation badges.
5. **Milestone 5: Testing, Evaluation & Presentation Prep**
   - Run test queries on sample enterprise documents.
   - Measure retrieval latency (~1.5s) and token generation speed (~15-25 tokens/s).
   - Prepare viva defense Q&A.

---

## 7. Internship Evaluation & Viva Defense Preparation

### Common Questions & Ideal Answers

**Q1: Why did you choose a 3B parameter model over a 7B or 14B model?**
> *"Our target deployment environment has 8 GB of system RAM. A 7B parameter model in 4-bit quantization consumes approximately 4.8 to 5.5 GB of RAM alone, which causes significant operating system paging, swap overhead, and latency spikes on an 8 GB machine. Qwen 2.5 3B consumes only ~2.4 GB of RAM, providing near-instant responses (20+ tokens/sec) while retaining high reasoning scores for document QA."*

**Q2: What is the role of chunk size and chunk overlap?**
> *"Chunk size determines the semantic granularity stored in the vector database. A chunk size of 800 characters captures complete thoughts or paragraphs without diluting semantic meaning. The overlap of 120 characters prevents critical contextual information from being severed when a sentence spans across a chunk boundary."*

**Q3: How does your system prevent LLM hallucinations?**
> *"First, by restricting the LLM's context window exclusively to the top-k chunks retrieved from ChromaDB. Second, by applying system-level prompt constraints that explicitly instruct the model to return a fallback message if the retrieved context lacks sufficient evidence. Third, by passing metadata through to the UI so users can verify the citation."*

**Q4: Why use Nomic Embeddings (`nomic-embed-text`) instead of standard MiniLM or OpenAI embeddings?**
> *"Nomic Embeddings provides an 8192 token context window, significantly outperforming legacy 512-token models. It is fully open-weights, runs locally via Ollama with zero API cost, and ranks at the top of the MTEB (Massive Text Embedding Benchmark) for retrieval tasks."*

---

## 8. Requirements File (`requirements.txt`)

```text
langchain>=0.3.0
langchain-community>=0.3.0
langchain-ollama>=0.2.0
langchain-chroma>=0.1.4
chromadb>=0.5.0
pypdf>=5.0.0
streamlit>=1.40.0
python-dotenv>=1.0.1
```
