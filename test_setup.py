"""
Self-Test Verification Script
Checks connection to Ollama, embedding generation, LLM generation, and ChromaDB vector storage.
"""
import sys
from config import LLM_MODEL, EMBED_MODEL, OLLAMA_BASE_URL
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

def run_diagnostics():
    print("=" * 60)
    print("                DOCVAULT AI: SYSTEM CHECK")
    print("=" * 60)
    print(f"Ollama URL:       {OLLAMA_BASE_URL}")
    print(f"LLM Model:        {LLM_MODEL}")
    print(f"Embedding Model:  {EMBED_MODEL}")
    print("-" * 60)

    # 1. Test Ollama Embedding Model
    print("1/3 Testing Nomic Embeddings via Ollama...", end=" ")
    try:
        embeddings = OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_BASE_URL)
        sample_vec = embeddings.embed_query("Hello world")
        print(f"SUCCESS (Vector dimension: {len(sample_vec)})")
    except Exception as e:
        print("FAILED")
        print(f"Error: {e}")
        print("\nFix: Make sure Ollama is running and you pulled nomic-embed-text:")
        print("     ollama pull nomic-embed-text")
        return False

    # 2. Test Ollama LLM
    print(f"2/3 Testing LLM ({LLM_MODEL})...", end=" ")
    try:
        llm = ChatOllama(model=LLM_MODEL, base_url=OLLAMA_BASE_URL, temperature=0.1)
        response = llm.invoke("Reply with exactly the word 'READY'.")
        print(f"SUCCESS (Response: {response.content.strip()})")
    except Exception as e:
        print("FAILED")
        print(f"Error: {e}")
        print(f"\nFix: Make sure you pulled {LLM_MODEL}:")
        print(f"     ollama pull {LLM_MODEL}")
        return False

    # 3. Test ChromaDB
    print("3/3 Testing ChromaDB Vector Store...", end=" ")
    try:
        test_store = Chroma(
            collection_name="test_collection",
            embedding_function=embeddings,
        )
        test_store.add_documents([Document(page_content="Artificial Intelligence is fascinating.", metadata={"source": "test.txt"})])
        results = test_store.similarity_search("AI", k=1)
        assert len(results) > 0
        print("SUCCESS")
    except Exception as e:
        print("FAILED")
        print(f"Error: {e}")
        return False

    print("=" * 60)
    print("  ALL SYSTEMS OPERATIONAL! Ready for RAG & UI construction.")
    print("=" * 60)
    return True

if __name__ == "__main__":
    success = run_diagnostics()
    sys.exit(0 if success else 1)
