"""
RAG Pipeline for Financial Literacy Chatbot
Handles document loading, chunking, embedding, and retrieval with citations.
"""

import os
from pathlib import Path
from typing import Optional
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain_community.llms import Ollama
from langchain.prompts import PromptTemplate

load_dotenv()

# ── Constants ──────────────────────────────────────────────────────────────────
CHROMA_DIR = Path(__file__).parent.parent / "data" / "chroma_db"
PDF_DIR    = Path(__file__).parent.parent / "data" / "pdfs"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

SYSTEM_PROMPT = """You are a financial literacy assistant. Your job is to help users 
understand personal finance concepts using ONLY the provided context documents.

STRICT RULES:
1. NEVER give specific investment advice (e.g., "buy X stock", "invest Y% in Z").
2. ALWAYS cite your source: document name and page number.
3. If the answer is not in the context, say: "I don't have information on that in my knowledge base. 
   Please consult a certified financial advisor."
4. End every response with: "⚠️ This is educational information only, not financial advice."

Context:
{context}

Chat History:
{chat_history}

Question: {question}

Answer (with citations in format [Source: filename, p.X]):"""

GUARDRAIL_PHRASES = [
    "which stock should i buy",
    "should i invest in",
    "best stock to buy",
    "will the market go up",
    "guaranteed return",
    "which crypto to buy",
    "should i put money in",
]

GUARDRAIL_RESPONSE = (
    "⚠️ I can't provide specific investment advice — that's outside my scope and "
    "could be harmful without knowing your full financial situation.\n\n"
    "What I *can* help with:\n"
    "- Explaining investment concepts (ETFs, diversification, risk)\n"
    "- Budgeting and saving strategies\n"
    "- Understanding tax basics\n\n"
    "For personalized advice, please consult a **SEBI-registered financial advisor** "
    "or a **Certified Financial Planner (CFP)**."
)


# ── Document Ingestion ─────────────────────────────────────────────────────────

def load_and_chunk_pdfs(pdf_dir: Path = PDF_DIR) -> list:
    """Load all PDFs, chunk by section, preserve metadata."""
    documents = []
    pdf_files = list(pdf_dir.glob("*.pdf"))

    if not pdf_files:
        print(f"⚠️  No PDFs found in {pdf_dir}. Add PDFs to get started.")
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100,
        separators=["\n\n", "\n", ". ", " "],
    )

    for pdf_path in pdf_files:
        try:
            loader = PyPDFLoader(str(pdf_path))
            pages  = loader.load()
            chunks = splitter.split_documents(pages)

            # Enrich metadata
            for chunk in chunks:
                chunk.metadata["source_file"] = pdf_path.name
                chunk.metadata["display_name"] = pdf_path.stem.replace("_", " ").title()

            documents.extend(chunks)
            print(f"✅ Loaded: {pdf_path.name} → {len(chunks)} chunks")
        except Exception as e:
            print(f"❌ Failed to load {pdf_path.name}: {e}")

    return documents


# ── Vector Store ───────────────────────────────────────────────────────────────

def build_vector_store(documents: list, persist_dir: Path = CHROMA_DIR) -> Chroma:
    """Embed documents and persist to ChromaDB."""
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)

    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory=str(persist_dir),
    )
    print(f"✅ Vector store built with {len(documents)} chunks → {persist_dir}")
    return vectorstore


def load_vector_store(persist_dir: Path = CHROMA_DIR) -> Optional[Chroma]:
    """Load existing ChromaDB vector store."""
    if not persist_dir.exists():
        return None
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    return Chroma(
        persist_directory=str(persist_dir),
        embedding_function=embeddings,
    )


# ── RAG Chain ──────────────────────────────────────────────────────────────────

def build_rag_chain(vectorstore: Chroma) -> ConversationalRetrievalChain:
    """Build conversational RAG chain with citation prompt."""
    llm = Ollama(
        model="mistral",   # run: ollama pull mistral
        temperature=0.1,
    )

    memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True,
        output_key="answer",
    )

    prompt = PromptTemplate(
        input_variables=["context", "chat_history", "question"],
        template=SYSTEM_PROMPT,
    )

    retriever = vectorstore.as_retriever(
        search_type="mmr",          # Max marginal relevance for diversity
        search_kwargs={"k": 5, "fetch_k": 10},
    )

    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory,
        combine_docs_chain_kwargs={"prompt": prompt},
        return_source_documents=True,
        output_key="answer",
    )
    return chain


# ── Guardrails ─────────────────────────────────────────────────────────────────

def check_guardrails(question: str) -> Optional[str]:
    """Return guardrail response if question asks for specific investment advice."""
    q_lower = question.lower()
    if any(phrase in q_lower for phrase in GUARDRAIL_PHRASES):
        return GUARDRAIL_RESPONSE
    return None


# ── Query Interface ────────────────────────────────────────────────────────────

def query(chain: ConversationalRetrievalChain, question: str) -> dict:
    """
    Run a question through guardrails then RAG chain.
    Returns: { answer, sources: [{file, page, snippet}] }
    """
    # 1. Guardrail check
    guardrail = check_guardrails(question)
    if guardrail:
        return {"answer": guardrail, "sources": [], "guardrail_triggered": True}

    # 2. RAG chain
    result = chain({"question": question})

    # 3. Extract unique sources
    sources = []
    seen = set()
    for doc in result.get("source_documents", []):
        meta = doc.metadata
        key  = (meta.get("source_file", ""), meta.get("page", ""))
        if key not in seen:
            seen.add(key)
            sources.append({
                "file":    meta.get("display_name", meta.get("source_file", "Unknown")),
                "page":    meta.get("page", "N/A"),
                "snippet": doc.page_content[:200].strip(),
            })

    return {
        "answer":             result["answer"],
        "sources":            sources,
        "guardrail_triggered": False,
    }


# ── CLI entrypoint ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("🔄 Loading / building vector store …")
    vs = load_vector_store()
    if vs is None:
        docs = load_and_chunk_pdfs()
        vs   = build_vector_store(docs)

    chain = build_rag_chain(vs)
    print("✅ Ready! Type your question (or 'exit'):\n")

    while True:
        q = input("You: ").strip()
        if q.lower() in ("exit", "quit"):
            break
        resp = query(chain, q)
        print(f"\nAssistant: {resp['answer']}\n")
        if resp["sources"]:
            print("📚 Sources:")
            for s in resp["sources"]:
                print(f"  • {s['file']}, p.{s['page']}")
        print()
