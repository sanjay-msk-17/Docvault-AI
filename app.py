import os
import json
import streamlit as st
from pathlib import Path
from config import DATA_DIR, LLM_MODEL, EMBED_MODEL, CHROMA_DIR
from document_loader import load_and_split_pdf
from vector_store import add_documents_to_store, clear_vector_store, get_retriever
from rag_pipeline import stream_rag_tokens
from voice_utils import (
    DEFAULT_SPEECH_RATE,
    compute_audio_cache_key,
    format_voice_label,
    get_available_voices,
    synthesize_speech_wav,
)

# File paths for persistent storage
CHAT_HISTORY_FILE = DATA_DIR / "chat_history.json"
INDEXED_FILES_FILE = DATA_DIR / "indexed_files.json"

# Helper functions for persistence
def load_persisted_data():
    messages = []
    indexed_files = []
    if CHAT_HISTORY_FILE.exists():
        try:
            with open(CHAT_HISTORY_FILE, "r", encoding="utf-8") as f:
                messages = json.load(f)
        except Exception:
            messages = []
    if INDEXED_FILES_FILE.exists():
        try:
            with open(INDEXED_FILES_FILE, "r", encoding="utf-8") as f:
                indexed_files = json.load(f)
        except Exception:
            indexed_files = []
    return messages, indexed_files

def save_persisted_data(messages, indexed_files):
    try:
        with open(CHAT_HISTORY_FILE, "w", encoding="utf-8") as f:
            json.dump(messages, f, indent=2, ensure_ascii=False)
        with open(INDEXED_FILES_FILE, "w", encoding="utf-8") as f:
            json.dump(list(set(indexed_files)), f, indent=2, ensure_ascii=False)
    except Exception as e:
        pass


@st.cache_data(show_spinner=False)
def load_system_voices():
    """Cache available offline OS voices for the sidebar selector."""
    return get_available_voices()


def get_message_audio(msg_idx: int, content: str, voice_id: str | None, rate: int):
    """Return cached WAV bytes for a message or synthesize them offline."""
    cache_key = compute_audio_cache_key(msg_idx, content, voice_id, rate)
    cached = st.session_state.audio_cache.get(cache_key)
    if cached is not None:
        return cached, None
    wav_bytes, err = synthesize_speech_wav(content, voice_id=voice_id, rate=rate)
    if wav_bytes is not None:
        st.session_state.audio_cache[cache_key] = wav_bytes
    return wav_bytes, err

def generate_chat_export(messages):
    """Generates a clean Markdown export of the entire conversation."""
    md_text = "# 🔐 DocVault AI: Chat Transcript\n\n"
    md_text += f"**Model:** `{LLM_MODEL}` | **Embeddings:** `{EMBED_MODEL}`\n\n---\n\n"
    for i, msg in enumerate(messages):
        role_label = "👤 User Query" if msg["role"] == "user" else "🤖 Assistant Response"
        md_text += f"## {role_label} #{ (i // 2) + 1}\n\n"
        md_text += f"{msg['content']}\n\n"
        if "citations" in msg and msg["citations"]:
            md_text += "### 📚 Document Citations:\n"
            for c in msg["citations"]:
                md_text += f"- **Source:** `{c['source']}` (Page {c['page']})\n"
                md_text += f"  > *\"{c['snippet']}\"*\n"
            md_text += "\n"
        md_text += "---\n\n"
    return md_text


# 1. Page Configuration
st.set_page_config(
    page_title="DocVault AI",
    page_icon="🔐",
    layout="wide"
)

# 2. Modern, Colorful CSS Theme
st.markdown("""
<style>
    /* Gradient Main Header */
    .main-title {
        font-size: 2.6rem;
        font-weight: 800;
        background: linear-gradient(120deg, #6366F1 0%, #A855F7 50%, #EC4899 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        color: #94a3b8;
        font-size: 1.05rem;
        margin-bottom: 1.2rem;
    }
    
    /* Feature Pills */
    .badge-container {
        display: flex;
        gap: 8px;
        flex-wrap: wrap;
        margin-bottom: 1.5rem;
    }
    .badge {
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 600;
        display: inline-flex;
        align-items: center;
        gap: 4px;
    }
    .badge-indigo { background: rgba(99, 102, 241, 0.2); color: #818cf8; border: 1px solid #6366f1; }
    .badge-pink   { background: rgba(236, 72, 153, 0.2); color: #f472b6; border: 1px solid #ec4899; }
    .badge-emerald{ background: rgba(16, 185, 129, 0.2); color: #34d399; border: 1px solid #10b981; }
    .badge-amber  { background: rgba(245, 158, 11, 0.2); color: #fbbf24; border: 1px solid #f59e0b; }

    /* High-Contrast Citation Card (Visible in Dark & Light Modes) */
    .citation-card {
        background: linear-gradient(135deg, #1e1e2f 0%, #151522 100%) !important;
        border: 1px solid #4f46e5 !important;
        border-left: 6px solid #818cf8 !important;
        border-radius: 10px !important;
        padding: 14px 18px !important;
        margin-bottom: 12px !important;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.35) !important;
    }
    .citation-header {
        color: #a5b4fc !important;
        font-size: 0.95rem !important;
        font-weight: 700 !important;
        display: flex;
        justify-content: space-between;
        margin-bottom: 8px !important;
    }
    .citation-snippet {
        color: #f1f5f9 !important;
        font-size: 0.88rem !important;
        line-height: 1.55 !important;
        background: rgba(0, 0, 0, 0.45) !important;
        padding: 8px 12px !important;
        border-radius: 6px !important;
        font-family: Consolas, monospace !important;
        border: 1px solid rgba(255, 255, 255, 0.08) !important;
    }

    /* Metric cards in sidebar */
    .spec-card {
        background: rgba(30, 41, 59, 0.5);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 8px;
        padding: 10px 14px;
        margin-bottom: 8px;
    }
    .spec-label { color: #94a3b8; font-size: 0.8rem; font-weight: 500; }
    .spec-value { color: #f8fafc; font-size: 0.95rem; font-weight: 700; }
</style>
""", unsafe_allow_html=True)

# 3. Session State & Persistence Initialization
persisted_messages, persisted_files = load_persisted_data()

if "messages" not in st.session_state:
    st.session_state.messages = persisted_messages

if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = persisted_files

if "audio_cache" not in st.session_state:
    st.session_state.audio_cache = {}

if "active_audio_idx" not in st.session_state:
    st.session_state.active_audio_idx = None

if "autoplay_audio" not in st.session_state:
    st.session_state.autoplay_audio = False

# 4. Sidebar: Control Panel
with st.sidebar:
    st.markdown("### ⚙️ System Control")
    
    # Specs Cards
    st.markdown(f"""
    <div class="spec-card">
        <div class="spec-label">ACTIVE LLM</div>
        <div class="spec-value">⚡ {LLM_MODEL}</div>
    </div>
    <div class="spec-card">
        <div class="spec-label">EMBEDDINGS ENGINE</div>
        <div class="spec-value">📐 {EMBED_MODEL}</div>
    </div>
    <div class="spec-card">
        <div class="spec-label">STORAGE PARTITION</div>
        <div class="spec-value">💾 D:\\GEN AI 2\\chroma_db</div>
    </div>
    """, unsafe_allow_html=True)
    st.caption("🔒 100% Offline • Zero Cloud Token Cost")
    st.markdown("---")

    # Document Uploader
    st.subheader("📄 Upload Documents")
    uploaded_files = st.file_uploader(
        "Add one or more PDFs to knowledge base",
        type=["pdf"],
        accept_multiple_files=True
    )

    if uploaded_files:
        if st.button("🚀 Process & Index Documents", use_container_width=True):
            total_chunks = 0
            new_files = []
            
            with st.spinner("Chunking text and creating vector embeddings..."):
                for uploaded_file in uploaded_files:
                    file_path = DATA_DIR / uploaded_file.name
                    with open(file_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())
                    
                    chunks = load_and_split_pdf(file_path)
                    indexed_count = add_documents_to_store(chunks)
                    total_chunks += indexed_count
                    new_files.append(uploaded_file.name)
            
            st.session_state.indexed_files.extend(new_files)
            save_persisted_data(st.session_state.messages, st.session_state.indexed_files)
            st.success(f"Indexed {total_chunks} chunks from {len(new_files)} document(s)!")
            st.rerun()

    # Active Documents List & Search Scope Filter
    selected_scope = "All Documents"
    if st.session_state.indexed_files:
        st.markdown("#### 📚 Active Knowledge Base")
        unique_docs = sorted(list(set(st.session_state.indexed_files)))
        for doc_name in unique_docs:
            st.markdown(f"🟢 **`{doc_name}`**")
        st.caption(f"Total Documents: {len(unique_docs)}")

        st.markdown("---")
        st.markdown("#### 🎯 Search Scope Filter")
        options = ["All Documents"] + unique_docs
        selected_scope = st.selectbox(
            "Target Document for Questions:",
            options=options,
            index=0,
            help="Choose 'All Documents' to search across everything, or select a specific document to query only that file."
        )

    st.markdown("---")
    st.markdown("#### 🎙️ Voice Assistant")
    auto_speak = st.toggle(
        "🔊 Auto-Speak New Answers",
        value=True,
        help="Automatically read each new AI answer aloud once it finishes generating."
    )

    voices = load_system_voices()
    selected_voice_id = None
    if voices:
        voice_options = {format_voice_label(v["name"]): v["id"] for v in voices}
        selected_voice_label = st.selectbox(
            "🗣️ Voice",
            options=list(voice_options.keys()),
            index=0,
        )
        selected_voice_id = voice_options[selected_voice_label]
    else:
        st.caption("No offline system voices detected.")

    speech_rate = st.slider(
        "⚡ Speech Speed (WPM)",
        min_value=120,
        max_value=260,
        value=DEFAULT_SPEECH_RATE,
        step=15,
    )

    st.markdown("---")

    # Conversation Export Button
    if st.session_state.messages:
        chat_markdown = generate_chat_export(st.session_state.messages)
        st.download_button(
            label="📥 Export Full Chat (.md)",
            data=chat_markdown,
            file_name="docvault_chat_transcript.md",
            mime="text/markdown",
            use_container_width=True
        )

    # Clear Database Button
    if st.button("🗑️ Clear Vector Database", use_container_width=True):
        clear_vector_store()
        st.session_state.messages = []
        st.session_state.indexed_files = []
        st.session_state.audio_cache = {}
        st.session_state.active_audio_idx = None
        st.session_state.autoplay_audio = False
        save_persisted_data([], [])
        st.success("Vector database, chat history, and index wiped clean.")
        st.rerun()


# 5. Main Chat Interface Header
st.markdown('<div class="main-title">🔐 DocVault AI</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Private, Grounded Multi-Document Intelligence & Verification Vault</div>', unsafe_allow_html=True)

# Feature Badges
st.markdown("""
<div class="badge-container">
    <span class="badge badge-indigo">⚡ Ollama Qwen 2.5 3B</span>
    <span class="badge badge-pink">📐 Nomic Embeddings (8k context)</span>
    <span class="badge badge-emerald">🔒 100% Local & Offline</span>
    <span class="badge badge-amber">🛡️ Grounded Citations</span>
    <span class="badge badge-indigo">🎙️ Offline Voice Readout</span>
</div>
""", unsafe_allow_html=True)

# 6. Display Historical Messages
for i, message in enumerate(st.session_state.messages):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        
        # Display Citations with New High-Contrast Dark Card
        if "citations" in message and message["citations"]:
            with st.expander("📚 View Document Citations", expanded=False):
                for c in message["citations"]:
                    st.markdown(f"""
                    <div class="citation-card">
                        <div class="citation-header">
                            <span>📄 {c['source']}</span>
                            <span>📍 Page {c['page']}</span>
                        </div>
                        <div class="citation-snippet">"{c['snippet']}"</div>
                    </div>
                    """, unsafe_allow_html=True)
        
        # Speak & Download buttons for individual assistant answers
        if message["role"] == "assistant":
            col1, col2, col3 = st.columns([0.64, 0.18, 0.18])
            with col2:
                if st.button(
                    "🔊 Speak",
                    key=f"speak_msg_{i}",
                    use_container_width=True,
                    help="Read this answer aloud"
                ):
                    st.session_state.active_audio_idx = i
                    st.session_state.autoplay_audio = True
            with col3:
                st.download_button(
                    label="💾 Download",
                    data=message["content"],
                    file_name=f"docvault_answer_{i+1}.txt",
                    mime="text/plain",
                    key=f"dl_msg_{i}",
                    use_container_width=True
                )

            if st.session_state.active_audio_idx == i:
                should_autoplay = st.session_state.autoplay_audio
                st.session_state.autoplay_audio = False
                with st.spinner("Generating voice audio..."):
                    wav_bytes, tts_err = get_message_audio(
                        i, message["content"], selected_voice_id, speech_rate
                    )
                if wav_bytes:
                    audio_col, stop_col = st.columns([0.9, 0.1])
                    with audio_col:
                        st.audio(wav_bytes, format="audio/wav", autoplay=should_autoplay)
                    with stop_col:
                        if st.button("✖", key=f"close_audio_{i}", help="Hide voice player", use_container_width=True):
                            st.session_state.active_audio_idx = None
                            st.rerun()
                elif tts_err:
                    st.warning(f"Voice playback unavailable: {tts_err}")

# 7. Active Scope Indicator & User Input
if selected_scope != "All Documents":
    st.info(f"🎯 **Target Filter Active:** Searching exclusively inside `{selected_scope}`")

if prompt := st.chat_input(f"Ask a question ({'all documents' if selected_scope == 'All Documents' else selected_scope})..."):
    # Append user question
    st.session_state.messages.append({"role": "user", "content": prompt})
    save_persisted_data(st.session_state.messages, st.session_state.indexed_files)
    
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate Assistant Response
    with st.chat_message("assistant"):
        try:
            retriever = get_retriever(filter_doc=selected_scope)
            retrieved_docs = retriever.invoke(prompt)
        except Exception:
            retrieved_docs = []

        if not retrieved_docs:
            response_text = "No relevant context found. Please make sure your documents are uploaded and indexed."
            st.warning(response_text)
            citations = []
        else:
            # Stream tokens to UI
            response_text = st.write_stream(stream_rag_tokens(prompt, retrieved_docs))

            # Extract structured citations
            citations = []
            for doc in retrieved_docs:
                citations.append({
                    "source": doc.metadata.get("source_name", "Unknown File"),
                    "page": doc.metadata.get("page", "?"),
                    "snippet": doc.page_content.strip()[:240] + ("..." if len(doc.page_content) > 240 else "")
                })

            # Display citations in new high-contrast cards
            with st.expander("📚 View Document Citations", expanded=True):
                for c in citations:
                    st.markdown(f"""
                    <div class="citation-card">
                        <div class="citation-header">
                            <span>📄 {c['source']}</span>
                            <span>📍 Page {c['page']}</span>
                        </div>
                        <div class="citation-snippet">"{c['snippet']}"</div>
                    </div>
                    """, unsafe_allow_html=True)

        # Save assistant message to state and persistent storage
        st.session_state.messages.append({
            "role": "assistant",
            "content": response_text,
            "citations": citations
        })
        new_msg_idx = len(st.session_state.messages) - 1
        if auto_speak and response_text.strip():
            with st.spinner("Preparing voice playback..."):
                get_message_audio(new_msg_idx, response_text, selected_voice_id, speech_rate)
            st.session_state.active_audio_idx = new_msg_idx
            st.session_state.autoplay_audio = True
        save_persisted_data(st.session_state.messages, st.session_state.indexed_files)
        st.rerun()
