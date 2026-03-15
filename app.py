"""
Finance Literacy RAG Chatbot — Streamlit UI
"""

import streamlit as st
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))
from src.rag_pipeline import (
    load_and_chunk_pdfs,
    build_vector_store,
    load_vector_store,
    build_rag_chain,
    query,
    PDF_DIR,
    CHROMA_DIR,
)

# ── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Finance Literacy Assistant",
    page_icon="💰",
    layout="wide",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
.source-card {
    background: #f0f4ff;
    border-left: 4px solid #4f6ef7;
    border-radius: 6px;
    padding: 10px 14px;
    margin: 6px 0;
    font-size: 0.85rem;
}
.guardrail-badge {
    background: #fff3cd;
    border: 1px solid #ffc107;
    border-radius: 6px;
    padding: 8px 12px;
    font-size: 0.82rem;
    color: #856404;
}
.disclaimer {
    font-size: 0.75rem;
    color: #888;
    border-top: 1px solid #eee;
    padding-top: 6px;
    margin-top: 10px;
}
</style>
""", unsafe_allow_html=True)


# ── Session State ──────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "chain" not in st.session_state:
    st.session_state.chain = None
if "indexed" not in st.session_state:
    st.session_state.indexed = False


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("💰 Finance RAG")
    st.caption("Personal finance Q&A with source citations")

    st.divider()
    st.subheader("🗂️ Knowledge Base")

    pdf_count = len(list(PDF_DIR.glob("*.pdf"))) if PDF_DIR.exists() else 0
    st.metric("PDFs indexed", pdf_count)

    if st.button("🔄 (Re)Index PDFs", use_container_width=True):
        with st.spinner("Chunking & embedding PDFs …"):
            docs = load_and_chunk_pdfs()
            if docs:
                build_vector_store(docs)
                st.session_state.indexed = True
                st.success(f"Indexed {len(docs)} chunks!")
            else:
                st.warning(f"No PDFs found in `data/pdfs/`. Add PDFs and retry.")

    st.divider()
    st.subheader("⚙️ Settings")
    top_k = st.slider("Sources to retrieve", 3, 8, 5)

    st.divider()
    st.subheader("📋 Sample Questions")
    samples = [
        "What is the 50/30/20 budgeting rule?",
        "How does compound interest work?",
        "What are the tax brackets in the US?",
        "What is an emergency fund and how much should I save?",
        "What's the difference between a Roth IRA and Traditional IRA?",
        "How do index funds work?",
    ]
    for s in samples:
        if st.button(s, use_container_width=True, key=s):
            st.session_state.prefill = s

    st.divider()
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.chain    = None
        st.rerun()

    st.caption("⚠️ Educational use only. Not financial advice.")


# ── Load Chain ─────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading knowledge base …")
def get_chain():
    vs = load_vector_store()
    if vs is None:
        docs = load_and_chunk_pdfs()
        if docs:
            vs = build_vector_store(docs)
        else:
            return None
    return build_rag_chain(vs)

if st.session_state.chain is None:
    st.session_state.chain = get_chain()


# ── Main UI ────────────────────────────────────────────────────────────────────
st.title("💰 Financial Literacy Assistant")
st.caption("Ask me anything about budgeting, taxes, investing basics, or saving — with cited sources.")

# Two-column layout: chat | sources
col_chat, col_sources = st.columns([2, 1])

with col_chat:
    # Render chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("guardrail"):
                st.markdown('<div class="guardrail-badge">🛡️ Guardrail triggered — specific investment advice withheld.</div>', unsafe_allow_html=True)

    # Input
    prefill = st.session_state.pop("prefill", "")
    user_input = st.chat_input("Ask a personal finance question …") or prefill

    if user_input:
        # Show user message
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        # Check chain is ready
        if st.session_state.chain is None:
            with st.chat_message("assistant"):
                st.warning("No knowledge base loaded yet. Add PDFs to `data/pdfs/` and click **Re-Index PDFs** in the sidebar.")
        else:
            with st.chat_message("assistant"):
                with st.spinner("Searching knowledge base …"):
                    result = query(st.session_state.chain, user_input)

                st.markdown(result["answer"])
                if result["guardrail_triggered"]:
                    st.markdown('<div class="guardrail-badge">🛡️ Guardrail triggered — specific investment advice withheld.</div>', unsafe_allow_html=True)

                st.markdown('<div class="disclaimer">⚠️ Educational information only — not financial advice.</div>', unsafe_allow_html=True)

                # Save to history
                st.session_state.messages.append({
                    "role":      "assistant",
                    "content":   result["answer"],
                    "sources":   result["sources"],
                    "guardrail": result["guardrail_triggered"],
                })

                # Store latest sources for sidebar panel
                st.session_state.last_sources = result["sources"]


# ── Sources Panel ──────────────────────────────────────────────────────────────
with col_sources:
    st.subheader("📚 Sources")
    sources = st.session_state.get("last_sources", [])

    if not sources:
        st.caption("Sources for the latest answer will appear here.")
    else:
        for i, src in enumerate(sources, 1):
            st.markdown(f"""
<div class="source-card">
  <strong>#{i} {src['file']}</strong><br/>
  📄 Page {src['page']}<br/>
  <em>"{src['snippet']}…"</em>
</div>
""", unsafe_allow_html=True)
