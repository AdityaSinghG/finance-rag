"""
Download free financial literacy PDFs for testing.
Run: python scripts/download_sample_pdfs.py
"""

import urllib.request
import os
from pathlib import Path

PDF_DIR = Path(__file__).parent.parent / "data" / "pdfs"
PDF_DIR.mkdir(parents=True, exist_ok=True)

SOURCES = [
    # US SEC investor publications (public domain)
    (
        "https://www.sec.gov/investor/pubs/begininvest.pdf",
        "SEC_Beginner_Investment_Guide.pdf",
    ),
    (
        "https://www.investor.gov/sites/default/files/2022-09/BuildingWealthToolkit.pdf",
        "Investor_gov_Building_Wealth.pdf",
    ),
    # CFPB money guides (public domain)
    (
        "https://files.consumerfinance.gov/f/documents/cfpb_building_block_activities_making-most-your-money-overview_guide.pdf",
        "CFPB_Making_Most_of_Your_Money.pdf",
    ),
]


def download_pdfs():
    headers = {"User-Agent": "Mozilla/5.0 (finance-rag-project/1.0)"}
    for url, filename in SOURCES:
        dest = PDF_DIR / filename
        if dest.exists():
            print(f"✅ Already exists: {filename}")
            continue
        print(f"⬇️  Downloading: {filename} …")
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=30) as r, open(dest, "wb") as f:
                f.write(r.read())
            print(f"   Saved → {dest}")
        except Exception as e:
            print(f"   ❌ Failed: {e}")
            print(f"   Manually download from: {url}")

    print(f"\nDone. PDFs in: {PDF_DIR}")


if __name__ == "__main__":
    download_pdfs()
