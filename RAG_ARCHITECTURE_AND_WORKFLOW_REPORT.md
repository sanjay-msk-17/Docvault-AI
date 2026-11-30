# DocVault AI: Architecture & Deep-Dive Technical Report
**End-to-End Workflow, Component Integration, and RAG Process Engineering**

---

## 1. System Architecture Overview

The **DocVault AI** is an offline, privacy-first Retrieval-Augmented Generation (RAG) platform. It allows users to query heterogeneous corporate documents (PDFs, resumes, policy handbooks) with exact source attribution and zero cloud API dependency.

### 1.1 Complete System Architecture Diagram

```mermaid
flowchart TD
    subgraph ClientLayer["1. Client & Presentation Layer (Streamlit)"]
        UI_Upload["Multi-PDF File Uploader"]
        UI_Filter["Search Scope Filter (Metadata Target)"]
        UI_Chat["Streaming Chat & Citation Accordion"]
        UI_Export["Conversation & Answer Exporters (.md / .txt)"]
        Disk_Hist[("Local JSON Disk Storage\n(chat_history.json & indexed_files.json)")]
        UI_Chat <--> Disk_Hist
    end

    subgraph IngestionLayer["2. Document Ingestion & Chunking Engine (document_loader.py)"]
        PDF_Load["PyPDF Parser (Page & Source Extraction)"]
        Splitter["RecursiveCharacterTextSplitter\n(Chunk Size: 800, Overlap: 120)"]
        Meta_Enrich["Metadata Enrichment\n(source_name, page, chunk_id)"]
        UI_Upload --> PDF_Load --> Splitter --> Meta_Enrich
    end

    subgraph VectorLayer["3. Vector Embedding & Storage Engine (vector_store.py)"]
        Ollama_Embed["Ollama Embedding API (nomic-embed-text)"]
        Chroma_HNSW["ChromaDB Vector Store (Persistent on D: Drive)"]
        Chroma_Index[("HNSW Vector Index & SQLite Metadata")]
        Meta_Enrich --> Ollama_Embed --> Chroma_HNSW
        Chroma_HNSW --- Chroma_Index
    end

    subgraph RetrievalLayer["4. Filtered Retrieval & Context Formatter (vector_store.py & rag_pipeline.py)"]
        Query_Input["User Natural Language Query"]
        Filter_Apply["Metadata Filter\n{'source_name': selected_doc}"]
        Retriever["Cosine Similarity Search (Top-k = 4)"]
        Context_Format["Context Serializer & Source Aggregator"]
        
        UI_Chat --> Query_Input
        UI_Filter --> Filter_Apply
        Query_Input --> Retriever
        Filter_Apply --> Retriever
        Chroma_Index -.-> Retriever --> Context_Format
    end

    subgraph GenerationLayer["5. LLM Synthesis & Guardrails Engine (rag_pipeline.py)"]
        Prompt_Template["LangChain LCEL Prompt Template\n(Strict Grounding & Rephrasing Rules)"]
        Ollama_LLM["Ollama Local LLM (qwen2.5:3b)\n(Temperature: 0.35, Context: 32k)"]
        Stream_Parser["StrOutputParser & Token Stream Generator"]
        
        Context_Format --> Prompt_Template
        Query_Input --> Prompt_Template
        Prompt_Template --> Ollama_LLM --> Stream_Parser
        Stream_Parser --> UI_Chat
    end
```

---

## 2. Component Integration Matrix

Each component in this architecture was specifically selected and calibrated for performance, factual grounding, and consumer-grade hardware compatibility (8 GB RAM):

| Component | Technology | Role in Architecture | Key Technical Configuration |
| :--- | :--- | :--- | :--- |
| **Language Model** | **Qwen 2.5 3B** (`qwen2.5:3b`) via Ollama | Synthesizes retrieved evidence, rephrases concepts naturally, and formats structured answers. | • Quantization: 4-bit (GGUF)<br>• RAM Footprint: ~2.4 GB<br>• Temperature: `0.35`<br>• Native Context: 32,768 tokens |
| **Embedding Model** | **Nomic Embed Text** (`nomic-embed-text`) via Ollama | Converts text chunks and search queries into dense vector coordinates. | • Dimensions: 768<br>• Context Window: 8,192 tokens<br>• Download Size: ~274 MB<br>• Metric: Cosine Similarity |
| **Vector Database** | **ChromaDB** | Manages persistent vector indexes and metadata filtering on disk. | • Persistent Directory: `D:\GEN AI 2\chroma_db`<br>• Algorithm: Hierarchical Navigable Small World (HNSW)<br>• Storage Engine: Embedded SQLite |
| **Orchestration** | **LangChain (LCEL)** | Manages pipeline chains, prompt templates, and streaming token output. | • Pipeline: `PROMPT \| LLM \| StrOutputParser`<br>• Modularity: Dynamic retriever binding with runnables |
| **User Interface** | **Streamlit** | Delivers web UI, reactive streaming, metadata filtering, and file persistence. | • State Engine: `st.session_state`<br>• Dark-Mode Glassmorphism styling<br>• Dual JSON persistence |

---

## 3. Step-by-Step RAG Process Flowcharts

### Process 1: Document Ingestion, Chunking & Metadata Enrichment

Standard PDF loaders often strip away page references or create arbitrary text breaks that sever sentences. The ingestion pipeline solves this using structured splitting and metadata preservation:

```mermaid
flowchart TD
    A["Raw PDF Upload (e.g., Resume_01.pdf)"] --> B["PyPDFLoader reads page-by-page"]
    B --> C["Normalize Page Index (1-based index)"]
    C --> D["RecursiveCharacterTextSplitter"]
    
    subgraph ChunkLogic["Splitting Strategy"]
        D --> E["Separators: ['\n\n', '\n', ' ', '']"]
        E --> F["Chunk Size: 800 Characters\n(Optimal paragraph-level unit)"]
        F --> G["Chunk Overlap: 120 Characters\n(Prevents loss of cross-boundary context)"]
    end
    
    G --> H["Metadata Attachment"]
    subgraph MetadataTagging["Metadata Bundle per Chunk"]
        H --> I["'source_name': File basename"]
        H --> J["'page': Page integer"]
        H --> K["'chunk_id': file_chunk_N"]
    end
    
    K --> L["Ready for Embedding"]
```

#### Why These Parameters Were Chosen:
1. **Chunk Size (800 characters):** Approximately 120–150 words. This captures 1 to 2 complete thoughts or paragraphs without diluting vector specificity.
2. **Chunk Overlap (120 characters):** Ensures that when a sentence spans a boundary, it appears in both chunks, preventing broken context.
3. **Metadata Enrichment:** Attaches the document filename (`source_name`) and page number (`page`) to every chunk, making source citations and metadata filtering possible.

---

### Process 2: Vector Embedding & Storage Pipeline

```mermaid
flowchart LR
    A["Text Chunks (with metadata)"] --> B["Ollama API: /api/embeddings"]
    B --> C["Model: nomic-embed-text"]
    C --> D["768-Dimensional Dense Float Vector\n[-0.042, 0.118, ..., 0.089]"]
    D --> E["ChromaDB Collection: 'enterprise_knowledge'"]
    E --> F[("Persistent Storage on D: Drive\n- data_level0.bin (HNSW Graph)\n- chroma.sqlite3 (Metadata)")]
```

#### Technical Mechanics:
- **Embedding Space:** `nomic-embed-text` maps semantic meaning into a 768-dimensional vector space. Chunks with similar semantic concepts (e.g., "PTO", "vacation days", "leave allowance") are positioned mathematically close to each other.
- **HNSW (Hierarchical Navigable Small World):** Instead of comparing a query against every single vector (brute-force $O(N)$ scan), ChromaDB constructs an approximate multi-layer graph index for sub-millisecond similarity lookups ($O(\log N)$).
- **Physical Isolation:** All vector binary files are written to `D:\GEN AI 2\chroma_db`, ensuring the primary `C:` drive is never filled.

---

### Process 3: Semantic Retrieval & Metadata Filtering

When a user asks a question, this stage retrieves the most relevant chunks while applying user-selected document filters:

```mermaid
flowchart TD
    UserQuery["User asks: 'What is the PTO policy?'"] --> ScopeCheck{"Target Scope Filter"}
    
    ScopeCheck -- "Specific Document\n(e.g., sample_policy.pdf)" --> FilteredRetriever["ChromaDB Filtered Query\nfilter={'source_name': 'sample_policy.pdf'}\nLimit: k=4"]
    ScopeCheck -- "All Documents" --> GlobalRetriever["ChromaDB Global Query\nNo metadata filter\nLimit: k=4"]
    
    FilteredRetriever --> EmbedQuery["Embed query using nomic-embed-text"]
    GlobalRetriever --> EmbedQuery
    
    EmbedQuery --> DistanceCalc["Compute Cosine Distance in Vector Space"]
    DistanceCalc --> TopK["Select Top-4 Chunks with Lowest Distance"]
    TopK --> Formatter["Context Formatter:\n[Source: sample_policy.pdf | Page: 3]\nEmployees accrue 22 days of PTO..."]
```

#### How Metadata Filtering Eliminates Cross-Talk:
- When set to **`All Documents`**, ChromaDB computes similarities across the entire database.
- When set to a **Specific Document** (e.g., `Resume_01.pdf`), ChromaDB executes a pre-filtering pass on SQLite metadata before performing vector nearest-neighbor search. Chunks belonging to other documents are discarded prior to distance calculation.

---

### Process 4: Grounded Synthesis with Qwen 2.5 3B

```mermaid
flowchart TD
    Context["Formatted Context Chunks\n(with Page & Source Tags)"] --> PromptEngine["LangChain Prompt Engine"]
    UserQuestion["User Question"] --> PromptEngine
    
    subgraph PromptRules["Prompt Constraints & Guardrails"]
        PromptEngine --> R1["Rule 1: Synthesize & explain in your own natural words"]
        PromptEngine --> R2["Rule 2: Do NOT copy-paste raw text verbatim"]
        PromptEngine --> R3["Rule 3: Ground 100% of facts strictly on context"]
        PromptEngine --> R4["Rule 4: Fallback if missing: 'I cannot find the answer...'"]
    end
    
    R4 --> LLMInput["Combined Prompt Payload"]
    LLMInput --> QwenEngine["Ollama: qwen2.5:3b Engine (Temperature: 0.35)"]
    QwenEngine --> TokenStream["Token-by-Token Streaming"]
    TokenStream --> UIStream["Streamlit write_stream UI"]
```

#### Why Qwen 2.5 3B Excels Here:
1. **Instruction Adherence:** Qwen 2.5 is trained with state-of-the-art instruction-following capabilities. It reliably respects negative constraints ("do not invent facts") better than legacy models.
2. **Temperature Calibration (`0.35`):** 
   - A temperature of `0.0` causes deterministic copying of raw sentences.
   - A temperature of `0.7+` introduces creative hallucination.
   - `0.35` provides the exact balance: the model rephrases and formats information into organized bullet points without fabricating details.
3. **Low Memory Footprint:** Consumes only ~2.4 GB of RAM, leaving over 5 GB of free RAM for Windows and system tasks on an 8 GB laptop.

---

## 4. End-to-End Sequence Diagram

This diagram traces the full lifecycle of a user interaction from browser click to generated answer:

```mermaid
sequenceDiagram
    autonumber
    actor User as User (Browser)
    participant UI as Streamlit (app.py)
    participant Disk as Local JSON Storage
    participant VDB as ChromaDB (vector_store.py)
    participant Embed as Ollama (nomic-embed-text)
    participant LC as LangChain (rag_pipeline.py)
    participant LLM as Ollama (qwen2.5:3b)

    Note over User,UI: Ingestion Phase
    User->>UI: Uploads "sample_policy.pdf" & clicks "Process"
    UI->>VDB: load_and_split_pdf()
    VDB->>Embed: Embed 12 chunks (nomic-embed-text)
    Embed-->>VDB: Returns 12x 768-dim float vectors
    VDB->>VDB: Store vectors & metadata in D:\GEN AI 2\chroma_db
    UI->>Disk: Save filename to indexed_files.json
    UI-->>User: Displays "Indexed 12 chunks successfully!"

    Note over User,UI: Query Phase
    User->>UI: Selects Filter = "sample_policy.pdf" & types "What is the PTO rule?"
    UI->>Disk: Persist user prompt to chat_history.json
    UI->>VDB: get_retriever(filter_doc='sample_policy.pdf').invoke(prompt)
    VDB->>Embed: Embed query string
    Embed-->>VDB: Query vector
    VDB->>VDB: HNSW Cosine Search (filtered by sample_policy.pdf)
    VDB-->>UI: Top 4 chunks [Source: sample_policy.pdf, Page: 3]
    UI->>LC: stream_rag_tokens(prompt, retrieved_docs)
    LC->>LLM: Formatted Prompt [Context + Instructions + Query]
    loop Token Streaming
        LLM-->>LC: Yield next word token
        LC-->>UI: Stream token directly to browser chat window
    end
    UI->>UI: Render Expandable Citation Accordion (High-Contrast Card)
    UI->>Disk: Persist assistant response & citations to chat_history.json
    UI-->>User: Complete answer + clickable citations displayed
```

---

## 5. Architectural Defense Guide (For Internship Viva & Evaluation)

### Question 1: How does this project differ from a standard ChatGPT interface?
> **Answer:** 
> 1. **Complete Privacy:** Enterprise documents are never transmitted over the internet or used to train third-party models. Everything runs offline on local hardware.
> 2. **Fact Auditing (Source Citations):** Unlike generic chatbots that state facts without attribution, every assertion in this system is linked to an exact source document and page number.
> 3. **Deterministic Grounding:** Standard models hallucinate when asked about proprietary data; this system uses strict retrieval boundaries and fallback guardrails.

### Question 2: Why not just paste the entire PDF into the prompt context directly?
> **Answer:**
> While modern models have large context windows, pasting raw documents causes three problems:
> 1. **"Lost in the Middle" Phenomenon:** LLMs tend to recall facts at the beginning and end of long prompts, frequently overlooking details buried in the middle.
> 2. **Latency & Memory Spikes:** Processing a 50-page PDF on an 8 GB machine requires massive memory and takes 60+ seconds per query.
> 3. **Scalability:** RAG scales to thousands of documents. A vector database only retrieves the top-4 relevant chunks (~800 tokens), allowing near-instant response times (~2 seconds) on consumer hardware.

### Question 3: How does Metadata Filtering work inside ChromaDB?
> **Answer:**
> ChromaDB maintains two structures: an HNSW vector index and a relational SQLite database holding metadata key-value pairs. When a filter like `{"source_name": "Resume_01.pdf"}` is applied, ChromaDB filters the document candidate IDs using SQLite before calculating vector cosine similarities. This guarantees that only chunks from the selected document compete for the top-k results.

### Question 4: What prevents the system from copying verbatim sentences?
> **Answer:**
> We calibrated two mechanisms:
> 1. **Prompt Engineering:** The system prompt explicitly commands the model to synthesize, explain, and structure the content using natural phrasing rather than verbatim quoting.
> 2. **Temperature Calibration:** The generation temperature is set to `0.35` (instead of `0.0` or `0.1`), providing linguistic flexibility to rephrase concepts while strictly preserving factual precision.
