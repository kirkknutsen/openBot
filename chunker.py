"""
chunker.py
----------
Reads raw scraped JSON from data/raw/ and produces feature-level chunks
saved to data/chunks.json.

Each chunk = one section from one country page, with metadata.
This inverts the guide's country-first structure into feature-first retrieval.
"""

import json
import re
from pathlib import Path

RAW_DIR = Path("data/raw")
OUTPUT_PATH = Path("data/chunks.json")

# Map common heading keywords → normalized feature category
FEATURE_KEYWORDS = {
    "bollard": "bollards",
    "pole": "utility poles",
    "utility": "utility poles",
    "sign": "road signs",
    "road mark": "road markings",
    "lane": "road markings",
    "marking": "road markings",
    "license": "license plates",
    "licence": "license plates",
    "number plate": "license plates",
    "vehicle": "vehicles",
    "car": "vehicles",
    "architecture": "architecture",
    "building": "architecture",
    "house": "architecture",
    "vegetation": "vegetation",
    "tree": "vegetation",
    "flora": "vegetation",
    "landscape": "landscape",
    "terrain": "landscape",
    "geography": "landscape",
    "language": "language & text",
    "text": "language & text",
    "alphabet": "language & text",
    "script": "language & text",
    "driving": "driving side",
    "traffic": "road signs",
    "guardrail": "guardrails",
    "barrier": "guardrails",
    "camera": "google camera",
    "google": "google camera",
    "blurring": "google camera",
    "antenna": "utility poles",
    "soil": "landscape",
    "sky": "landscape",
    "sun": "landscape",
    "climate": "landscape",
}


def normalize_feature(heading: str) -> str:
    """Best-effort map a section heading to a feature category."""
    h = heading.lower()
    for keyword, category in FEATURE_KEYWORDS.items():
        if keyword in h:
            return category
    return "general"


def chunk_country(data: dict) -> list[dict]:
    """Convert a country's scraped data into a list of chunks."""
    chunks = []
    country_name = data.get("name", "Unknown")
    slug = data.get("slug", "unknown")
    url = data.get("url", "")

    for i, section in enumerate(data.get("sections", [])):
        heading = section.get("heading", "General")
        content_lines = section.get("content", [])

        # Skip sections with no meaningful content
        if not content_lines:
            continue

        text = f"{heading}\n" + "\n".join(content_lines)
        text = re.sub(r"\s+", " ", text).strip()

        if len(text) < 30:  # skip trivially short sections
            continue

        feature_category = normalize_feature(heading)

        chunk = {
            "id": f"{slug}::{i}::{heading.lower().replace(' ', '-')[:40]}",
            "country": country_name,
            "slug": slug,
            "url": url,
            "section_heading": heading,
            "feature_category": feature_category,
            "text": text,
            # Combined field for embedding — leads with country + feature for better retrieval
            "embed_text": f"Country: {country_name} | Feature: {feature_category}\n{text}",
        }
        chunks.append(chunk)

    return chunks


def main():
    all_chunks = []
    raw_files = sorted(RAW_DIR.glob("*.json"))

    if not raw_files:
        print(f"No files found in {RAW_DIR}. Run scraper.py first.")
        return

    print(f"Chunking {len(raw_files)} country files...")
    for path in raw_files:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            chunks = chunk_country(data)
            all_chunks.extend(chunks)
            print(f"  {data.get('name', path.stem)}: {len(chunks)} chunks")
        except Exception as e:
            print(f"  ERROR processing {path.name}: {e}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(all_chunks, indent=2, ensure_ascii=False))

    print(f"\nTotal chunks: {len(all_chunks)}")
    print(f"Saved to {OUTPUT_PATH}")

    # Print feature category breakdown
    from collections import Counter
    cats = Counter(c["feature_category"] for c in all_chunks)
    print("\nChunks by feature category:")
    for cat, count in cats.most_common():
        print(f"  {cat}: {count}")


if __name__ == "__main__":
    main()
