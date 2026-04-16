from pathlib import Path

import streamlit as st
CHROMA_DIR = Path(__file__).parent / "data" / "chromadb"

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

st.set_page_config(page_title="GeoGuessr Clue Bot", page_icon="🌍", layout="centered")

st.switch_page("pages/1_Clue_Finder.py")