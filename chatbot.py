"""
chatbot.py
----------
GeoGuessr RAG chatbot. Queries ChromaDB for relevant country feature chunks,
then passes them to Claude to produce a ranked list of country matches.

Usage:
    python chatbot.py

Requirements:
    pip install anthropic chromadb sentence-transformers
    Set ANTHROPIC_API_KEY environment variable.
"""

import os
import json
from pathlib import Path
from collections import defaultdict

import chromadb
import anthropic

CHROMA_DIR = Path("data/chromadb")
COLLECTION_NAME = "geoguessr_guide"
TOP_K = 15          # chunks to retrieve
TOP_COUNTRIES = 5   # countries to show in answer

SYSTEM_PROMPT = """You are an expert GeoGuessr assistant trained on the Plonkit guide.

A player will describe visual features they see in a GeoGuessr panorama — things like:
road markings, bollards, utility poles, signs, vegetation, architecture, 
license plates, language/script, driving side, landscape, or Google camera artifacts.

You will be given a set of retrieved guide excerpts, each tagged with a country and feature category.

Your job:
1. Analyze which countries appear most in the retrieved context and how well they match.
2. Return a ranked list of the TOP countries (most to least likely).
3. For each country, explain SPECIFICALLY which described features match and why.
4. Note any features that help ELIMINATE other possibilities.
5. If uncertain, say so — don't fabricate details not in the provided context.

Keep answers concise and useful for a player making a quick decision.
Format your response clearly with numbered countries."""


def load_embedder():
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("BAAI/bge-small-en-v1.5")
    def embed(text: str) -> list[float]:
        return model.encode([text])[0].tolist()
    return embed

def retrieve(collection, embed_fn, query: str, top_k: int = TOP_K) -> list[dict]:
    """Embed the query and retrieve top-k chunks from ChromaDB."""
    query_embedding = embed_fn(query)
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    chunks = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        chunks.append({
            "text": doc,
            "country": meta["country"],
            "slug": meta["slug"],
            "url": meta["url"],
            "feature_category": meta["feature_category"],
            "section_heading": meta["section_heading"],
            "similarity": round(1 - dist, 3),  # cosine: 1=identical
        })
    return chunks


def rank_countries(chunks: list[dict]) -> list[tuple[str, float]]:
    """
    Score countries by weighted chunk similarity scores.
    Returns list of (country, score) sorted descending.
    """
    scores = defaultdict(float)
    for chunk in chunks:
        scores[chunk["country"]] += chunk["similarity"]
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


def build_context(chunks: list[dict]) -> str:
    """Format retrieved chunks into a context block for the LLM."""
    lines = []
    for i, chunk in enumerate(chunks, 1):
        lines.append(
            f"[{i}] Country: {chunk['country']} | "
            f"Feature: {chunk['feature_category']} | "
            f"Relevance: {chunk['similarity']}\n"
            f"{chunk['text']}\n"
        )
    return "\n---\n".join(lines)


def ask_claude(client: anthropic.Anthropic, query: str, context: str, ranked: list) -> str:
    """Send query + retrieved context to Claude and return the response."""
    ranked_preview = ", ".join(f"{c} ({s:.2f})" for c, s in ranked[:TOP_COUNTRIES])
    user_message = (
        f"Player description: {query}\n\n"
        f"Retrieved guide excerpts (ranked by relevance):\n{context}\n\n"
        f"Countries with most matching chunks (pre-ranked): {ranked_preview}\n\n"
        "Please identify the most likely countries and explain your reasoning."
    )

    response = client.messages.create(
        model="claude-opus-4-5",
        max_tokens=1024,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_message}],
    )
    return response.content[0].text


def main():
    if not api_key:
        print("Warning: ANTHROPIC_API_KEY not set. Embeddings will use local model.")
        print("The chatbot LLM step requires an Anthropic API key.\n")

    # Load ChromaDB
    if not CHROMA_DIR.exists():
        print(f"ChromaDB not found at {CHROMA_DIR}. Run embedder.py first.")
        return

    chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = chroma_client.get_collection(COLLECTION_NAME)
    print(f"Loaded collection '{COLLECTION_NAME}' ({collection.count()} chunks)\n")

    # Load embedding function
    embed_fn = load_embedder()

    # Anthropic client for Claude
    anthropic_client = anthropic.Anthropic(api_key=api_key)

    print("=" * 60)
    print("GeoGuessr Feature Chatbot (powered by Plonkit + Claude)")
    print("Describe what you see and I'll identify likely countries.")
    print("Type 'quit' to exit.\n")
    print("Example: 'yellow center line, wooden utility poles, orange chevron bollards'")
    print("=" * 60)

    while True:
        query = input("\nDescribe features > ").strip()
        if query.lower() in ("quit", "exit", "q"):
            break
        if not query:
            continue

        print("\nSearching guide...")
        chunks = retrieve(collection, embed_fn, query)
        ranked = rank_countries(chunks)
        context = build_context(chunks)

        print(f"Retrieved {len(chunks)} chunks across {len(ranked)} countries")
        print("Asking Claude...\n")

        answer = ask_claude(anthropic_client, query, context, ranked)
        print("-" * 60)
        print(answer)
        print("-" * 60)

        # Show source URLs for the top countries
        top_slugs = {slug for slug, _ in ranked[:TOP_COUNTRIES]}
        seen = set()
        print("\nSources:")
        for chunk in chunks:
            if chunk["slug"] in top_slugs and chunk["slug"] not in seen:
                print(f"  {chunk['country']}: {chunk['url']}")
                seen.add(chunk["slug"])


if __name__ == "__main__":
    main()
