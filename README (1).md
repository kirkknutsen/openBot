# GeoGuessr RAG Chatbot (Plonkit Guide)

Describe visual features you see in GeoGuessr and get a ranked list of likely countries, grounded in the [Plonkit guide](https://www.plonkit.net/guide).

## How it works

```
scraper.py  →  data/raw/<country>.json     (one file per country)
chunker.py  →  data/chunks.json            (feature-keyed chunks)
embedder.py →  data/chromadb/              (vector store)
chatbot.py  →  interactive CLI             (retrieve + Claude answer)
```

The guide is organized by country — this pipeline inverts it so you can query by **feature** and get **countries** back.

---

## Setup

```bash
# 1. Install dependencies
pip install playwright beautifulsoup4 anthropic chromadb sentence-transformers
playwright install chromium

# 2. Set your Anthropic API key
export ANTHROPIC_API_KEY=sk-ant-...
```

---

## Run the pipeline

### Step 1 — Scrape Plonkit

```bash
python scraper.py
```

- Uses a headless Chromium browser to bypass the 403
- Saves one JSON file per country to `data/raw/`
- Skips already-scraped files (safe to re-run)
- Takes ~5-10 minutes for all countries

### Step 2 — Chunk by feature

```bash
python chunker.py
```

- Reads all `data/raw/*.json`
- Splits each country's page into sections (bollards, road signs, vegetation, etc.)
- Tags each chunk with a normalized `feature_category`
- Saves all chunks to `data/chunks.json`

### Step 3 — Embed and index

```bash
python embedder.py
```

- Generates embeddings for all chunks
- **With `ANTHROPIC_API_KEY`**: uses Voyage-3 embeddings (high quality, ~$0.01 total cost)
- **Without key**: uses free local `BAAI/bge-small-en-v1.5` model (downloads ~130MB)
- Stores vectors in ChromaDB at `data/chromadb/`

### Step 4 — Chat

```bash
python chatbot.py
```

---

## Example session

```
Describe features > yellow center dashes, wooden utility poles, orange chevron bollards, birch trees

Searching guide...
Retrieved 15 chunks across 8 countries
Asking Claude...

------------------------------------------------------------
Based on the retrieved guide excerpts, here are the most likely countries:

1. **Finland** (highest match)
   - Orange and white chevron bollards are a strong Finnish identifier
   - Wooden utility poles are common throughout Finland
   - Birch trees are extremely prevalent in Finnish landscapes
   - Yellow center line dashes match Finnish road markings

2. **Norway**
   - Also uses yellow center lines and wooden poles
   - Chevron bollards appear but are typically black/yellow rather than orange

3. **Sweden**
   - Shares Nordic road conventions; birch forests common
   - Less likely due to bollard color difference

The orange chevron bollard color is the strongest single indicator pointing to Finland over other Nordic countries.
------------------------------------------------------------

Sources:
  Finland: https://www.plonkit.net/guide/finland
  Norway: https://www.plonkit.net/guide/norway
  Sweden: https://www.plonkit.net/guide/sweden
```

---

## Tips

- **Be specific**: mention colors, shapes, materials — e.g. "black bollards with yellow reflectors" beats "bollards"
- **List multiple features**: the more you describe, the better the ranking
- **Feature categories** the guide covers well: bollards, road markings, utility poles, road signs, license plates, architecture, vegetation, landscape, language/script, driving side, Google camera artifacts

---

## Re-scraping

If Plonkit updates the guide, just re-run the pipeline:

```bash
rm -rf data/raw data/chunks.json data/chromadb
python scraper.py && python chunker.py && python embedder.py
```

---

## File structure

```
data/
  countries_index.json     # list of all country URLs
  raw/
    finland.json
    norway.json
    ...
  chunks.json              # all feature chunks
  chromadb/                # vector store

scraper.py
chunker.py
embedder.py
chatbot.py
README.md
```
