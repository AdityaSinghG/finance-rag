# 💰 Finance Literacy RAG Chatbot

A RAG (Retrieval-Augmented Generation) chatbot over financial literacy PDFs that gives **cited answers** to personal finance questions — with guardrails that refuse specific investment advice.

> **CV Talking Point:** Fintech companies are building exactly this for customer support and advisory automation. This project demonstrates RAG pipelines, citation systems, and compliance guardrails.

---

## 🏗️ Architecture

```
PDFs → PyPDF Loader → RecursiveTextSplitter → all-MiniLM-L6-v2 embeddings
     → ChromaDB (vector store) → MMR Retriever → GPT-3.5 RAG Chain
     → Guardrail check → Streamlit UI with source panel
```

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Set up API key
```bash
cp .env.example .env
# Edit .env and add your OpenAI API key
```

### 3. Add financial literacy PDFs
```bash
# Option A: Download sample public-domain PDFs
python scripts/download_sample_pdfs.py

# Option B: Manually place PDFs in data/pdfs/
# Good sources: Investopedia, SEC.gov, IRS.gov, CFPB, NerdWallet guides
```

### 4. Run the app
```bash
streamlit run app.py
```

Then click **"(Re)Index PDFs"** in the sidebar to embed your documents.

---

## 📁 Project Structure

```
finance-rag/
├── app.py                          # Streamlit chat UI
├── requirements.txt
├── .env.example
├── src/
│   └── rag_pipeline.py             # Core RAG logic + guardrails
├── data/
│   ├── pdfs/                       # Drop your PDFs here
│   └── chroma_db/                  # Auto-created vector store
├── scripts/
│   └── download_sample_pdfs.py     # Downloads public-domain PDFs
└── tests/
    └── test_questions.py           # 30-question test suite
```

---

## 🛡️ Guardrails

Questions triggering guardrails (specific investment advice) get a safe refusal:
- "Which stock should I buy?"
- "Should I invest in X?"
- "Will the market go up?"
- "Which crypto for guaranteed returns?"

---

## 🎯 Key Features

| Feature | Implementation |
|--------|----------------|
| Source citation | Document name + page number on every answer |
| Guardrails | Keyword-based + LLM refusal for investment advice |
| Conversation memory | `ConversationBufferMemory` via LangChain |
| Diverse retrieval | MMR (Max Marginal Relevance) to avoid redundant chunks |
| Source panel | Sidebar shows snippets + page refs for last answer |

---

## 🌐 Deploy to Streamlit Cloud

1. Push to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Add `OPENAI_API_KEY` in Secrets
4. Deploy — done!

---

## 📚 Recommended PDFs to Add

- **SEC Investor Publications** — sec.gov/investor/pubs
- **CFPB Money Guides** — consumerfinance.gov
- **IRS Tax Guides** — irs.gov/publications
- **Investopedia Academy PDFs** (free guides)
- **FINRA Investor Education** — finra.org/investors

---

*Educational use only. Not financial advice.*
