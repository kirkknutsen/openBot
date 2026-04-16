"""
streamlit_app.py
----------------
GeoGuessr RAG chatbot — Streamlit web interface.
Deploy free at share.streamlit.io

Local run:
    streamlit run streamlit_app.py

Secrets (set in Streamlit Cloud dashboard or .streamlit/secrets.toml):
    ANTHROPIC_API_KEY = "sk-ant-..."
"""

import base64
import io
from collections import defaultdict
from pathlib import Path

import anthropic
import chromadb
import streamlit as st
from sentence_transformers import SentenceTransformer

# ── Config ────────────────────────────────────────────────────────────────────
CHROMA_DIR = Path(__file__).parent.parent / "data" / "chromadb"
COLLECTION_NAME = "geoguessr_guide"
TOP_K = 15
TOP_COUNTRIES = 6

SYSTEM_PROMPT = """You are an expert GeoGuessr assistant trained on the Plonkit guide.

A player will describe visual features they see in a GeoGuessr panorama — things like:
road markings, bollards, utility poles, signs, vegetation, architecture,
license plates, language/script, driving side, landscape, or Google camera artifacts.

You will be given retrieved guide excerpts, each tagged with a country and feature category.

Your job:
1. Analyze which countries appear most in the retrieved context and how well they match.
2. Return a ranked list of the most likely countries (most to least likely).
3. For each country, explain SPECIFICALLY which described features match and why.
4. Note any features that help ELIMINATE other possibilities.
5. If uncertain, say so — don't make up details not in the provided context.

Keep answers concise and useful for a player making a quick decision.
Format your response with numbered countries and clear reasoning."""

# ── Page setup ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="GeoGuessr Clue Bot",
    page_icon="🌍",
    layout="centered",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@700;800&family=DM+Sans:wght@300;400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.title-block {
    text-align: center;
    padding: 2rem 0 1rem 0;
}

.title-block h1 {
    font-family: 'Syne', sans-serif;
    font-size: 3rem;
    font-weight: 800;
    letter-spacing: -1px;
    background: linear-gradient(135deg, #00c896, #0072ff);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.25rem;
}

.title-block p {
    color: #888;
    font-size: 1rem;
    font-weight: 300;
    margin: 0;
}

.country-card {
    background: #f7f9fc;
    border-left: 4px solid #00c896;
    border-radius: 8px;
    padding: 1rem 1.2rem;
    margin-bottom: 0.75rem;
}

.detected-box {
    background: #f0fdf8;
    border: 1px solid #00c89640;
    border-radius: 8px;
    padding: 0.75rem 1rem;
    margin-bottom: 1rem;
    font-size: 0.875rem;
    color: #555;
}

.source-link {
    font-size: 0.8rem;
    color: #aaa;
}

hr {
    border: none;
    border-top: 1px solid #eee;
    margin: 1.5rem 0;
}
</style>

<div class="title-block">
    <h1>🌍 GeoGuessr Clue Bot</h1>
    <p>Describe what you see — or drop a screenshot — and get country matches from the Plonkit guide.</p>
</div>
""", unsafe_allow_html=True)

# ── Load resources (cached) ───────────────────────────────────────────────────
@st.cache_resource
def load_collection():
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return client.get_collection(COLLECTION_NAME)

@st.cache_resource
def load_embedder():
    return SentenceTransformer("BAAI/bge-small-en-v1.5")

def get_api_key():
    # 1. Already stored in session (user entered it this session)
    if st.session_state.get("api_key"):
        return st.session_state.api_key
    # 2. Streamlit secrets (production deploy)
    try:
        return st.secrets["ANTHROPIC_API_KEY"]
    except Exception:
        pass
    # 3. Environment variable (local dev)
    import os
    key = os.getenv("ANTHROPIC_API_KEY", "")
    if key:
        return key
    # 4. Prompt the user
    return None

# ── Core RAG functions ────────────────────────────────────────────────────────
def retrieve(collection, embedder, query: str) -> list[dict]:
    embedding = embedder.encode([query])[0].tolist()
    results = collection.query(
        query_embeddings=[embedding],
        n_results=TOP_K,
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
            "similarity": round(1 - dist, 3),
        })
    return chunks

def rank_countries(chunks: list[dict]) -> list[tuple]:
    scores = defaultdict(float)
    for chunk in chunks:
        scores[chunk["country"]] += chunk["similarity"]
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)

def build_context(chunks: list[dict]) -> str:
    lines = []
    for i, chunk in enumerate(chunks, 1):
        lines.append(
            f"[{i}] Country: {chunk['country']} | Feature: {chunk['feature_category']} | Relevance: {chunk['similarity']}\n{chunk['text']}"
        )
    return "\n---\n".join(lines)

def extract_features_from_image(client, image_bytes: bytes, media_type: str) -> str:
    image_data = base64.standard_b64encode(image_bytes).decode("utf-8")
    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=300,
        messages=[{
            "role": "user",
            "content": [
                {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": image_data}},
                {"type": "text", "text": (
                    "You are analyzing a GeoGuessr screenshot. List every geographic clue visible, "
                    "including: road markings, bollards, utility poles, signs, vegetation, architecture, "
                    "license plates, language/script, driving side, landscape, and Google camera artifacts. "
                    "Be specific about colors, shapes, and materials. Output a comma-separated list of features only, no preamble."
                )}
            ]
        }]
    )
    return response.content[0].text.strip()

def ask_claude(client, query: str, context: str, ranked: list, image_bytes=None, media_type=None) -> str:
    ranked_preview = ", ".join(f"{c} ({s:.2f})" for c, s in ranked[:TOP_COUNTRIES])
    text_content = (
        f"Player description: {query}\n\n"
        f"Retrieved Plonkit guide excerpts:\n{context}\n\n"
        f"Countries with most matching chunks (pre-ranked): {ranked_preview}\n\n"
        "Please identify the most likely countries and explain your reasoning, "
        "cross-referencing the visual features with what the guide says about each country."
    )
    content = []
    if image_bytes:
        image_data = base64.standard_b64encode(image_bytes).decode("utf-8")
        content.append({"type": "image", "source": {"type": "base64", "media_type": media_type, "data": image_data}})
    content.append({"type": "text", "text": text_content})

    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=1024,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": content}],
    )
    return response.content[0].text

# ── UI ────────────────────────────────────────────────────────────────────────
api_key = get_api_key()
if not api_key:
    st.markdown("### 🔑 Enter your Anthropic API Key")
    st.markdown("Get one at [console.anthropic.com](https://console.anthropic.com)")
    key_input = st.text_input("API Key", type="password", placeholder="sk-ant-...")
    if st.button("Continue", type="primary"):
        if key_input.startswith("sk-ant-"):
            st.session_state.api_key = key_input
            st.rerun()
        else:
            st.error("That doesn't look like a valid Anthropic API key.")
    st.stop()

try:
    collection = load_collection()
    embedder = load_embedder()
except Exception as e:
    st.error(f"Failed to load vector database: {e}")
    st.stop()

anthropic_client = anthropic.Anthropic(api_key=api_key)

# Input area
col1, col2 = st.columns([2, 1])
with col1:
    user_description = st.text_area(
        "Describe what you see",
        placeholder="e.g. yellow center dashes, wooden utility poles, orange chevron bollards, birch trees...",
        height=100,
    )
with col2:
    uploaded_file = st.file_uploader(
        "Or upload a screenshot",
        type=["png", "jpg", "jpeg"],
        label_visibility="visible",
    )
    if uploaded_file:
        st.image(uploaded_file, use_container_width=True)

submit = st.button("🔍 Find Countries", type="primary", use_container_width=True)

if submit:
    if not user_description and not uploaded_file:
        st.warning("Please describe some features or upload a screenshot.")
        st.stop()

    image_bytes = None
    media_type = None
    final_query = user_description.strip()

    # Handle image
    if uploaded_file:
        image_bytes = uploaded_file.read()
        media_type = "image/png" if uploaded_file.name.lower().endswith(".png") else "image/jpeg"

        with st.spinner("Extracting features from screenshot..."):
            image_features = extract_features_from_image(anthropic_client, image_bytes, media_type)

        st.markdown(f'<div class="detected-box">📸 <strong>Detected from image:</strong> {image_features}</div>', unsafe_allow_html=True)

        # Merge with manual description if provided
        final_query = f"{final_query}, {image_features}" if final_query else image_features

    if not final_query:
        st.warning("Couldn't extract any features. Try adding a text description.")
        st.stop()

    # Retrieve + rank
    with st.spinner("Searching Plonkit guide..."):
        chunks = retrieve(collection, embedder, final_query)
        ranked = rank_countries(chunks)
        context = build_context(chunks)

    # Ask Claude
    with st.spinner("Asking Claude..."):
        answer = ask_claude(anthropic_client, final_query, context, ranked, image_bytes, media_type)

    st.markdown("---")
    st.markdown("### 🗺️ Country Matches")
    st.markdown(answer)

    # Source links
    st.markdown("---")
    st.markdown("**📖 Plonkit sources:**")
    seen = set()
    top_slugs = {slug for slug, _ in ranked[:TOP_COUNTRIES]}
    cols = st.columns(3)
    i = 0
    for chunk in chunks:
        if chunk["slug"] in top_slugs and chunk["slug"] not in seen:
            with cols[i % 3]:
                st.markdown(f"[{chunk['country']}]({chunk['url']})")
            seen.add(chunk["slug"])
            i += 1
