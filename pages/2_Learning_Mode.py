"""
pages/2_Learning_Mode.py
---------------------------
Interactive guided learning mode for GeoGuessr feature recognition.
Upload a screenshot → Claude identifies clues with bounding regions →
player is quizzed clue-by-clue → progressive reveal toward the answer.
"""

import base64
import json
import re
from collections import defaultdict
from pathlib import Path

import anthropic
import chromadb
import streamlit as st
from PIL import Image, ImageDraw, ImageFont
import io
from sentence_transformers import SentenceTransformer

# ── Config ────────────────────────────────────────────────────────────────────
CHROMA_DIR = Path(__file__).parent.parent / "data" / "chromadb"
COLLECTION_NAME = "geoguessr_guide"
TOP_K = 15
TOP_COUNTRIES = 5

CLUE_COLORS = [
    "#FF6B6B", "#FFD93D", "#6BCB77", "#4D96FF",
    "#FF922B", "#CC5DE8", "#20C997", "#F06595",
]

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="Learning Mode · GeoGuessr Clue Bot", page_icon="🎓", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@700;800&family=DM+Mono:wght@400;500&family=DM+Sans:wght@300;400;500&display=swap');

html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; background: #0e1117; }

.mode-header {
    font-family: 'Syne', sans-serif;
    font-size: 2.2rem;
    font-weight: 800;
    color: #FFD93D;
    letter-spacing: -1px;
    margin-bottom: 0.2rem;
}
.mode-sub { color: #888; font-size: 0.95rem; margin-bottom: 2rem; }

.clue-card {
    border-radius: 12px;
    padding: 1rem 1.2rem;
    margin-bottom: 0.6rem;
    border-left: 4px solid;
    background: #1a1d24;
    transition: all 0.2s;
}
.clue-label {
    font-family: 'DM Mono', monospace;
    font-size: 0.7rem;
    text-transform: uppercase;
    letter-spacing: 2px;
    margin-bottom: 0.3rem;
}
.clue-text { font-size: 0.95rem; color: #ddd; line-height: 1.5; }
.clue-hidden { filter: blur(6px); user-select: none; color: #555; }

.quiz-question {
    background: #1a1d24;
    border: 1px solid #2a2d34;
    border-radius: 12px;
    padding: 1.2rem 1.4rem;
    margin: 1rem 0;
    font-size: 1rem;
    color: #eee;
    line-height: 1.6;
}

.answer-btn {
    background: #1a1d24;
    border: 1px solid #2a2d34;
    border-radius: 8px;
    padding: 0.6rem 1.2rem;
    color: #ddd;
    cursor: pointer;
    margin: 0.3rem;
    font-size: 0.9rem;
}

.reveal-bar {
    background: #1a1d24;
    border-radius: 100px;
    height: 8px;
    margin: 0.5rem 0 1.5rem 0;
    overflow: hidden;
}
.reveal-fill {
    height: 100%;
    border-radius: 100px;
    background: linear-gradient(90deg, #FFD93D, #FF6B6B);
    transition: width 0.5s ease;
}

.country-pill {
    display: inline-block;
    background: #1a1d24;
    border: 1px solid #2a2d34;
    border-radius: 100px;
    padding: 0.3rem 0.9rem;
    margin: 0.3rem;
    font-size: 0.85rem;
    color: #aaa;
}
.country-pill.revealed { border-color: #FFD93D; color: #FFD93D; }
.country-pill.winner { background: #FFD93D20; border-color: #FFD93D; color: #FFD93D; font-weight: 600; }

.score-badge {
    font-family: 'Syne', sans-serif;
    font-size: 3rem;
    font-weight: 800;
    color: #FFD93D;
    text-align: center;
}
.score-label { text-align: center; color: #888; font-size: 0.85rem; margin-top: -0.5rem; }

.final-reveal {
    background: linear-gradient(135deg, #FFD93D15, #FF6B6B15);
    border: 1px solid #FFD93D40;
    border-radius: 16px;
    padding: 1.5rem;
    margin-top: 1rem;
}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="mode-header">🎓 Learning Mode</div>', unsafe_allow_html=True)
st.markdown('<div class="mode-sub">Upload a GeoGuessr screenshot. Clues are revealed one by one — guess the country before the answer is given away.</div>', unsafe_allow_html=True)

# ── Helpers ───────────────────────────────────────────────────────────────────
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

@st.cache_resource
def load_collection():
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return client.get_collection(COLLECTION_NAME)

@st.cache_resource
def load_embedder():
    return SentenceTransformer("BAAI/bge-small-en-v1.5")

def retrieve(collection, embedder, query: str) -> list[dict]:
    embedding = embedder.encode([query])[0].tolist()
    results = collection.query(
        query_embeddings=[embedding],
        n_results=TOP_K,
        include=["documents", "metadatas", "distances"],
    )
    chunks = []
    for doc, meta, dist in zip(
        results["documents"][0], results["metadatas"][0], results["distances"][0]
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

def rank_countries(chunks):
    scores = defaultdict(float)
    for c in chunks:
        scores[c["country"]] += c["similarity"]
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)

def encode_image(image_bytes, media_type):
    return base64.standard_b64encode(image_bytes).decode("utf-8")

def analyze_screenshot(client, image_bytes, media_type):
    """
    Ask Claude to identify geographic clues with descriptions and approximate
    screen positions (as fractions 0-1), returned as structured JSON.
    """
    image_data = encode_image(image_bytes, media_type)
    prompt = """Analyze this GeoGuessr screenshot and identify geographic clues for a guided learning exercise.

    Order the clues from LEAST to MOST revealing — start with broad environmental clues 
    (vegetation, landscape, sky, road surface) and end with the most specific identifiers 
    (script/language, unique signs, distinctive bollards or poles).

    This ordering is critical: early clues should narrow the world down to a continent or 
    climate zone, middle clues to a region, and only the final clues should point to a 
    specific country.

    Return ONLY a JSON object:
    {
      "clues": [
        {
          "feature": "short category (e.g. vegetation, road marking, signage)",
          "description": "specific visual description — colors, shapes, materials",
          "significance": "what broad region or climate this suggests (early clues) or specific country (late clues)",
          "hint": "a question directing attention to this feature without naming the answer",
          "x": 0.5,
          "y": 0.5,
          "eliminates": ["region1", "region2"]
        }
      ],
      "all_features_summary": "comma-separated list of all features for retrieval"
    }

    Identify 5-7 clues. Early clues should be broad. Final 1-2 clues should be the 
    strongest country identifiers."""

    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=1500,
        messages=[{
            "role": "user",
            "content": [
                {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": image_data}},
                {"type": "text", "text": prompt}
            ]
        }]
    )

    text = response.content[0].text.strip()
    # Strip markdown fences if present
    text = re.sub(r"^```json\s*|\s*```$", "", text, flags=re.MULTILINE).strip()
    return json.loads(text)

def generate_quiz_question(client, clue, clue_index, total_clues, revealed_clues, image_bytes, media_type):
    """Generate a Socratic quiz question for a specific clue."""
    image_data = encode_image(image_bytes, media_type)
    context = ""
    if revealed_clues:
        context = "Previously revealed clues: " + "; ".join(
            f"{c['feature']}: {c['description']}" for c in revealed_clues
        )

    prompt = f"""You are guiding a GeoGuessr player to identify a location through discovery — like a detective building a case.

    Clue {clue_index + 1} of {total_clues} to introduce:
    - Feature: {clue['feature']}
    - Description: {clue['description']}  
    - What it suggests: {clue['significance']}

    {"Previously revealed clues: " + "; ".join(f"{c['feature']}: {c['description']}" for c in revealed_clues) if revealed_clues else "This is the first clue — keep it very broad."}

    Rules:
    - NEVER name or strongly imply the specific country in the question or options
    - Early clues (this is #{clue_index + 1} of {total_clues}): ask about continent or climate zone only
    - Middle clues: ask about region or language family
    - Late clues: ask about narrower regions, still not the exact country
    - If there are previous clues, reference them — build a cumulative picture
    - Options should be plausible regions/continents, not specific countries (except for the final 1-2 clues)
    - Keep the question to 1-2 sentences maximum

    Return ONLY JSON:
    {{
      "question": "string",
      "options": ["option1", "option2", "option3", "option4"],
      "correct_index": 0,
      "explanation": "1 sentence explaining what this clue adds to what we already know"
    }}"""

    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=400,
        messages=[{
            "role": "user",
            "content": [
                {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": image_data}},
                {"type": "text", "text": prompt}
            ]
        }]
    )
    text = response.content[0].text.strip()
    text = re.sub(r"^```json\s*|\s*```$", "", text, flags=re.MULTILINE).strip()
    return json.loads(text)

def draw_clue_markers(image_bytes, clues, revealed_count):
    """Draw numbered clue markers on the image for revealed clues."""
    img = Image.open(io.BytesIO(image_bytes)).convert("RGBA")
    w, h = img.size

    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    for i, clue in enumerate(clues[:revealed_count]):
        cx = int(clue["x"] * w)
        cy = int(clue["y"] * h)
        color_hex = CLUE_COLORS[i % len(CLUE_COLORS)]

        # Parse hex color
        r = int(color_hex[1:3], 16)
        g = int(color_hex[3:5], 16)
        b = int(color_hex[5:7], 16)

        # Pulsing circle
        draw.ellipse([cx-22, cy-22, cx+22, cy+22], fill=(r, g, b, 60), outline=(r, g, b, 200), width=2)
        draw.ellipse([cx-14, cy-14, cx+14, cy+14], fill=(r, g, b, 180))

        # Number label
        try:
            font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 14)
        except Exception:
            font = ImageFont.load_default()

        label = str(i + 1)
        bbox = draw.textbbox((0, 0), label, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        draw.text((cx - tw//2, cy - th//2), label, fill=(255, 255, 255, 255), font=font)

    composite = Image.alpha_composite(img, overlay).convert("RGB")
    buf = io.BytesIO()
    composite.save(buf, format="JPEG", quality=92)
    return buf.getvalue()

def final_answer(client, clues, ranked, image_bytes, media_type):
    """Generate the final country reveal with full explanation."""
    image_data = encode_image(image_bytes, media_type)
    clue_summary = "\n".join(f"- {c['feature']}: {c['description']} ({c['significance']})" for c in clues)
    top_countries = ", ".join(f"{c} ({s:.2f})" for c, s in ranked[:TOP_COUNTRIES])

    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=600,
        messages=[{
            "role": "user",
            "content": [
                {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": image_data}},
                {"type": "text", "text": f"""Based on all the clues identified:
{clue_summary}

Top country matches from guide: {top_countries}

Give a confident final answer: which country/region is this most likely from?
Explain in 3-4 sentences why, referencing the specific clues. 
Start with "This is most likely [COUNTRY]" then explain."""}
            ]
        }]
    )
    return response.content[0].text

# ── Session state init ────────────────────────────────────────────────────────
defaults = {
    "lm_stage": "upload",       # upload → analyzing → quiz → reveal
    "lm_clues": [],
    "lm_revealed": 0,
    "lm_score": 0,
    "lm_total_questions": 0,
    "lm_image_bytes": None,
    "lm_media_type": None,
    "lm_ranked": [],
    "lm_quiz": None,
    "lm_answered": False,
    "lm_final": None,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ── Load resources ────────────────────────────────────────────────────────────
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

# ── STAGE: Upload ─────────────────────────────────────────────────────────────
if st.session_state.lm_stage == "upload":
    uploaded = st.file_uploader("Upload a GeoGuessr screenshot to begin", type=["png", "jpg", "jpeg"])
    if uploaded:
        image_bytes = uploaded.read()
        media_type = "image/png" if uploaded.name.lower().endswith(".png") else "image/jpeg"
        st.image(image_bytes, use_container_width=True)

        if st.button("🔍 Start Analysis", type="primary", use_container_width=True):
            with st.spinner("Analyzing screenshot for geographic clues..."):
                analysis = analyze_screenshot(anthropic_client, image_bytes, media_type)
                clues = analysis["clues"]
                summary = analysis.get("all_features_summary", " ".join(c["description"] for c in clues))

                # RAG retrieval
                chunks = retrieve(collection, embedder, summary)
                ranked = rank_countries(chunks)

            st.session_state.lm_clues = clues
            st.session_state.lm_image_bytes = image_bytes
            st.session_state.lm_media_type = media_type
            st.session_state.lm_ranked = ranked
            st.session_state.lm_stage = "quiz"
            st.session_state.lm_revealed = 0
            st.session_state.lm_score = 0
            st.session_state.lm_total_questions = 0
            st.session_state.lm_quiz = None
            st.session_state.lm_answered = False
            st.rerun()

# ── STAGE: Quiz ───────────────────────────────────────────────────────────────
elif st.session_state.lm_stage == "quiz":
    clues = st.session_state.lm_clues
    revealed = st.session_state.lm_revealed
    image_bytes = st.session_state.lm_image_bytes
    media_type = st.session_state.lm_media_type
    ranked = st.session_state.lm_ranked
    total = len(clues)

    left_col, right_col = st.columns([1.2, 1])

    with left_col:
        # Annotated image
        annotated = draw_clue_markers(image_bytes, clues, revealed)
        st.image(annotated, use_container_width=True)

        # Progress bar
        pct = int((revealed / total) * 100)
        st.markdown(f"""
        <div style="display:flex; justify-content:space-between; color:#888; font-size:0.8rem; margin-top:0.5rem;">
            <span>Clues revealed: {revealed}/{total}</span>
            <span>Score: {st.session_state.lm_score}/{st.session_state.lm_total_questions}</span>
        </div>
        <div class="reveal-bar"><div class="reveal-fill" style="width:{pct}%"></div></div>
        """, unsafe_allow_html=True)

        # Revealed clue cards
        st.markdown("**Clues so far:**")
        for i, clue in enumerate(clues):
            color = CLUE_COLORS[i % len(CLUE_COLORS)]
            if i < revealed:
                st.markdown(f"""
                <div class="clue-card" style="border-color:{color}">
                    <div class="clue-label" style="color:{color}">#{i+1} · {clue['feature'].upper()}</div>
                    <div class="clue-text">{clue['description']}</div>
                    <div style="font-size:0.8rem; color:#666; margin-top:0.4rem; font-style:italic;">{clue['significance']}</div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="clue-card" style="border-color:#2a2d34; opacity:0.4">
                    <div class="clue-label" style="color:#444">#{i+1} · HIDDEN</div>
                    <div class="clue-text clue-hidden">??????????????????</div>
                </div>
                """, unsafe_allow_html=True)

    with right_col:
        # Country likelihood pills (masked until enough clues revealed)
        st.markdown("**Possible countries:**")
        pills_html = ""
        for j, (country, score) in enumerate(ranked[:TOP_COUNTRIES]):
            if revealed >= (j + 1):
                pills_html += f'<span class="country-pill revealed">🌍 {country}</span>'
            else:
                pills_html += f'<span class="country-pill">???</span>'
        st.markdown(f'<div style="margin-bottom:1.5rem">{pills_html}</div>', unsafe_allow_html=True)

        st.markdown("---")

        # Quiz question for next clue
        if revealed < total:
            next_clue = clues[revealed]

            # Generate quiz if not already done
            if st.session_state.lm_quiz is None:
                with st.spinner("Generating question..."):
                    st.session_state.lm_quiz = generate_quiz_question(
                        anthropic_client,
                        next_clue,
                        revealed,
                        total,
                        clues[:revealed],
                        image_bytes,
                        media_type,
                    )
                    st.session_state.lm_answered = False

            quiz = st.session_state.lm_quiz
            color = CLUE_COLORS[revealed % len(CLUE_COLORS)]

            st.markdown(f'<div style="color:{color}; font-size:0.75rem; font-family: DM Mono, monospace; letter-spacing:2px; text-transform:uppercase; margin-bottom:0.5rem">Clue #{revealed+1} · {next_clue["feature"].upper()}</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="quiz-question">💭 {quiz["question"]}</div>', unsafe_allow_html=True)

            if not st.session_state.lm_answered:
                for idx, option in enumerate(quiz["options"]):
                    if st.button(option, key=f"opt_{revealed}_{idx}", use_container_width=True):
                        st.session_state.lm_total_questions += 1
                        st.session_state.lm_answered = True
                        if idx == quiz["correct_index"]:
                            st.session_state.lm_score += 1
                            st.session_state.lm_last_correct = True
                        else:
                            st.session_state.lm_last_correct = False
                        st.rerun()
            else:
                correct = st.session_state.get("lm_last_correct", False)
                if correct:
                    st.success("✅ Correct!")
                else:
                    st.error(f"❌ Not quite — {quiz['options'][quiz['correct_index']]} was correct")

                st.markdown(f'<div style="color:#888; font-size:0.875rem; margin:0.5rem 0 1rem 0; font-style:italic;">{quiz["explanation"]}</div>', unsafe_allow_html=True)

                if st.button("👁 Reveal this clue", type="primary", use_container_width=True):
                    st.session_state.lm_revealed += 1
                    st.session_state.lm_quiz = None
                    st.session_state.lm_answered = False
                    # Re-rank countries using only revealed clues so far
                    revealed_so_far = clues[:st.session_state.lm_revealed]
                    progressive_query = ", ".join(
                        f"{c['feature']}: {c['description']}" for c in revealed_so_far
                    )
                    updated_chunks = retrieve(collection, embedder, progressive_query)
                    st.session_state.lm_ranked = rank_countries(updated_chunks)
                    st.rerun()

        else:
            # All clues revealed — show final answer button
            st.markdown("**All clues revealed!**")
            score = st.session_state.lm_score
            total_q = st.session_state.lm_total_questions
            st.markdown(f'<div class="score-badge">{score}/{total_q}</div><div class="score-label">questions correct</div>', unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("🌍 Reveal the Answer", type="primary", use_container_width=True):
                with st.spinner("Generating final answer..."):
                    st.session_state.lm_final = final_answer(
                        anthropic_client, clues, ranked, image_bytes, media_type
                    )
                st.session_state.lm_stage = "reveal"
                st.rerun()

        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("🔄 Start over", use_container_width=True):
            for k in list(defaults.keys()):
                st.session_state[k] = defaults[k]
            st.rerun()

# ── STAGE: Final Reveal ───────────────────────────────────────────────────────
elif st.session_state.lm_stage == "reveal":
    clues = st.session_state.lm_clues
    image_bytes = st.session_state.lm_image_bytes
    ranked = st.session_state.lm_ranked
    score = st.session_state.lm_score
    total_q = st.session_state.lm_total_questions

    left_col, right_col = st.columns([1.2, 1])

    with left_col:
        annotated = draw_clue_markers(image_bytes, clues, len(clues))
        st.image(annotated, use_container_width=True)

        # All clue cards revealed
        for i, clue in enumerate(clues):
            color = CLUE_COLORS[i % len(CLUE_COLORS)]
            st.markdown(f"""
            <div class="clue-card" style="border-color:{color}">
                <div class="clue-label" style="color:{color}">#{i+1} · {clue['feature'].upper()}</div>
                <div class="clue-text">{clue['description']}</div>
                <div style="font-size:0.8rem; color:#666; margin-top:0.3rem; font-style:italic;">{clue['significance']}</div>
            </div>
            """, unsafe_allow_html=True)

    with right_col:
        st.markdown(f'<div class="score-badge">{score}/{total_q}</div><div class="score-label">final score</div>', unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)

        # Winner pill
        if ranked:
            top_country = ranked[0][0]
            st.markdown(f'<div style="text-align:center"><span class="country-pill winner">🏆 {top_country}</span></div>', unsafe_allow_html=True)

        st.markdown(f'<div class="final-reveal">{st.session_state.lm_final}</div>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # All countries revealed
        st.markdown("**All matched countries:**")
        pills = "".join(f'<span class="country-pill revealed">🌍 {c}</span>' for c, _ in ranked[:TOP_COUNTRIES])
        st.markdown(f'<div>{pills}</div>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("🔄 Try another screenshot", type="primary", use_container_width=True):
            for k in list(defaults.keys()):
                st.session_state[k] = defaults[k]
            st.rerun()
