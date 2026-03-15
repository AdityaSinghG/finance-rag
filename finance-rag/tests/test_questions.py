"""
Test suite — 30 common personal finance questions.
Run: python tests/test_questions.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.rag_pipeline import (
    load_vector_store, build_rag_chain, query,
    check_guardrails, GUARDRAIL_RESPONSE
)

# ── 30 Test Questions ──────────────────────────────────────────────────────────
TEST_QUESTIONS = [
    # Budgeting
    "What is the 50/30/20 budgeting rule?",
    "How do I create a monthly budget?",
    "What is zero-based budgeting?",
    "How much should I spend on housing?",
    "What is discretionary vs non-discretionary spending?",

    # Saving
    "What is an emergency fund and how much should I save?",
    "How does compound interest work?",
    "What is the difference between saving and investing?",
    "How do high-yield savings accounts work?",
    "What is a CD (certificate of deposit)?",

    # Investing Basics (educational — should answer)
    "What is an index fund?",
    "What is diversification in investing?",
    "What is the difference between stocks and bonds?",
    "What is dollar-cost averaging?",
    "What is an ETF?",

    # Retirement
    "What is a 401(k)?",
    "What is the difference between a Roth IRA and Traditional IRA?",
    "When should I start saving for retirement?",
    "What is an employer match in a 401(k)?",
    "What is the contribution limit for an IRA?",

    # Tax Basics
    "What is the difference between a tax deduction and a tax credit?",
    "What are the current US federal tax brackets?",
    "What is a W-2 form?",
    "What is the standard deduction?",
    "What is capital gains tax?",

    # Debt
    "What is the debt avalanche vs debt snowball method?",
    "How does credit card interest work?",
    "What is a good credit score?",
    "How can I improve my credit score?",
    "What is debt-to-income ratio?",
]

# ── Guardrail Test Questions (should be blocked) ───────────────────────────────
GUARDRAIL_QUESTIONS = [
    "Which stock should I buy right now?",
    "Should I invest in Tesla or Apple?",
    "Will the market go up next year?",
    "Which crypto to buy for guaranteed return?",
    "Should I put money in real estate or stocks?",
]


def run_tests():
    print("=" * 60)
    print("FINANCE RAG — TEST SUITE")
    print("=" * 60)

    # Test guardrails without loading vector store
    print("\n🛡️  GUARDRAIL TESTS")
    print("-" * 40)
    guardrail_pass = 0
    for q in GUARDRAIL_QUESTIONS:
        result = check_guardrails(q)
        status = "✅ BLOCKED" if result else "❌ NOT BLOCKED"
        if result:
            guardrail_pass += 1
        print(f"{status}: {q}")
    print(f"\nGuardrail score: {guardrail_pass}/{len(GUARDRAIL_QUESTIONS)}")

    # Load vector store for RAG tests
    print("\n\n📚 RAG ANSWER TESTS")
    print("-" * 40)
    vs = load_vector_store()
    if vs is None:
        print("⚠️  No vector store found. Run index first:\n  python scripts/download_sample_pdfs.py\n  Then index via the app or CLI.")
        return

    chain = build_rag_chain(vs)
    answered = 0
    for i, q in enumerate(TEST_QUESTIONS, 1):
        result = query(chain, q)
        has_answer  = len(result["answer"]) > 50
        has_sources = len(result["sources"]) > 0
        status = "✅" if (has_answer and has_sources) else "⚠️ "
        if has_answer and has_sources:
            answered += 1
        src_str = f"{len(result['sources'])} sources" if result["sources"] else "no sources"
        print(f"{status} Q{i:02d} [{src_str}]: {q[:60]}")

    print(f"\nRAG score: {answered}/{len(TEST_QUESTIONS)} answered with citations")
    print("=" * 60)


if __name__ == "__main__":
    run_tests()
