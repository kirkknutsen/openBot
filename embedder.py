"""
embedder.py
-----------
Reads data/chunks.json, generates embeddings, and loads them into a local
ChromaDB vector store saved at data/chromadb/.

Uses the Anthropic embeddings API (or falls back to sentence-transformers
if you'd prefer a fully local/free option — see comments below).

Requirements:
    pip install anthropic chromadb

    # For the free local embedding alternative:
    pip install sentence-transformers
"""

import json
import time
from pathlib import Path

import chromadb
from chromadb.config import Settings

CHUNKS_PATH = Path("data/chunks.json")
CHROMA_DIR = Path("data/chromadb")
COLLECTION_NAME = "geoguessr_guide"

# --------------------------------------------------------------------------
# Embedding backend — choose one
# --------------------------------------------------------------------------

def get_embeddings_anthropic(texts: list[str], api_key: str) -> list[list[float]]:
    """
    Use Anthropic's voyage-3 embeddings (via the Anthropic API).
    Cost: ~$0.00006 per 1K tokens — very cheap for this use case.
    """
    import anthropic
    client = anthropic.Anthropic(api_key=api_key)

    embeddings = []
    batch_size = 96  # voyage-3 max batch
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        response = client.embeddings.create(
            model="voyage-3",
            input=batch,
        )
        embeddings.extend([r.embedding for r in response.data])
        if i + batch_size < len(texts):
            time.sleep(0.2)
    return embeddings


def get_embeddings_local(texts: list[str]) -> list[list[float]]:
    """
    Free local alternative using sentence-transformers.
    Model: BAAI/bge-small-en-v1.5 — fast, 384-dim, good quality.
    No API key needed; downloads ~130MB on first run.
    """
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("BAAI/bge-small-en-v1.5")
    return model.encode(texts, show_progress_bar=True, batch_size=32).tolist()


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main():
    import os

    chunks = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
    print(f"Loaded {len(chunks)} chunks from {CHUNKS_PATH}")

    # --- Choose your embedding backend ---
    # Option A: Anthropic voyage-3  (requires ANTHROPIC_API_KEY env var)
    # Option B: local sentence-transformers (free, no key needed)

    print("Using local sentence-transformers embeddings (BAAI/bge-small-en-v1.5).")
    embed_texts = [c["embed_text"] for c in chunks]
    embeddings = get_embeddings_local(embed_texts)

    print(f"Generated {len(embeddings)} embeddings (dim={len(embeddings[0])})")

    # --- Load into ChromaDB ---
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    # Drop and recreate collection if it exists (for re-runs)
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    # ChromaDB bulk add (max 5000 at a time)
    batch_size = 500
    for i in range(0, len(chunks), batch_size):
        batch_chunks = chunks[i : i + batch_size]
        batch_embeddings = embeddings[i : i + batch_size]

        collection.add(
            ids=[c["id"] for c in batch_chunks],
            embeddings=batch_embeddings,
            documents=[c["text"] for c in batch_chunks],
            metadatas=[
                {
                    "country": c["country"],
                    "slug": c["slug"],
                    "url": c["url"],
                    "section_heading": c["section_heading"],
                    "feature_category": c["feature_category"],
                }
                for c in batch_chunks
            ],
        )
        print(f"  Loaded batch {i // batch_size + 1} ({len(batch_chunks)} chunks)")

    print(f"\nChromaDB collection '{COLLECTION_NAME}' ready at {CHROMA_DIR}")
    print(f"Total vectors stored: {collection.count()}")


if __name__ == "__main__":
    main()
