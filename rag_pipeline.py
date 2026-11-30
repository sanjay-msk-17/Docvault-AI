from typing import Dict, Any, List
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_ollama import ChatOllama
from config import LLM_MODEL, OLLAMA_BASE_URL
from vector_store import get_retriever

# Conversational, synthesizing prompt template with strict grounding
SYSTEM_TEMPLATE = """You are an expert Enterprise Knowledge Assistant.
Your task is to thoroughly analyze the provided document context and explain the answer to the user in your own clear, professional, and natural language.

Guidelines:
1. Synthesize and explain: Do NOT simply copy-paste raw text verbatim from the context. Rephrase, explain, and synthesize the information in your own words while preserving 100% of the factual accuracy.
2. Structured presentation: Organize your answer with clear headings, bullet points, or step-by-step breakdowns where helpful.
3. Grounding: Every fact, number, or rule you mention must come directly from the context. Do NOT speculate, extrapolate, or invent details.
4. Fallback: If the answer is not present or cannot be inferred from the context, explicitly state:
   "I cannot find the answer to this question in the provided documents."

Document Context:
----------------
{context}
----------------
"""

PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_TEMPLATE),
    ("human", "{question}")
])


def get_llm(streaming: bool = False):
    """Initializes the local Ollama LLM."""
    return ChatOllama(
        model=LLM_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0.35,  # Balanced for natural phrasing without hallucinating
        streaming=streaming
    )


def format_context_documents(docs: List) -> str:
    """Formats retrieved chunks with clear source attribution for the LLM."""
    formatted_chunks = []
    for doc in docs:
        source = doc.metadata.get("source_name", "Unknown File")
        page = doc.metadata.get("page", "?")
        content = doc.page_content.strip()
        formatted_chunks.append(f"[Source: {source} | Page: {page}]\n{content}")
    return "\n\n".join(formatted_chunks)


def query_rag_system(question: str) -> Dict[str, Any]:
    """
    Executes the full RAG pipeline:
    1. Retrieves top-k relevant document chunks.
    2. Constructs grounded prompt with context.
    3. Invokes Ollama LLM.
    4. Returns answer and structured citations.
    """
    retriever = get_retriever()
    retrieved_docs = retriever.invoke(question)

    if not retrieved_docs:
        return {
            "answer": "No documents have been indexed yet. Please upload a PDF first.",
            "sources": []
        }

    formatted_context = format_context_documents(retrieved_docs)
    llm = get_llm(streaming=False)

    chain = PROMPT | llm | StrOutputParser()
    answer = chain.invoke({
        "context": formatted_context,
        "question": question
    })

    # Deduplicate and extract unique citations
    citations = []
    for doc in retrieved_docs:
        citations.append({
            "source": doc.metadata.get("source_name", "Unknown"),
            "page": doc.metadata.get("page", "?"),
            "snippet": doc.page_content[:250] + ("..." if len(doc.page_content) > 250 else "")
        })

    return {
        "answer": answer,
        "sources": citations,
        "raw_docs": retrieved_docs
    }


def stream_rag_tokens(question: str, retrieved_docs: List):
    """Generator that yields tokens one by one for Streamlit streaming."""
    formatted_context = format_context_documents(retrieved_docs)
    llm = get_llm(streaming=True)
    chain = PROMPT | llm | StrOutputParser()

    for token in chain.stream({
        "context": formatted_context,
        "question": question
    }):
        yield token
