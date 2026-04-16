"""
scraper.py
----------
Scrapes all country pages from https://www.plonkit.net/guide using Playwright.
Saves raw content to data/raw/<country-slug>.json

Requirements:
    pip install playwright beautifulsoup4
    playwright install chromium
"""

import json
import time
from pathlib import Path
from playwright.sync_api import sync_playwright
from bs4 import BeautifulSoup

BASE_URL = "https://www.plonkit.net"
OUTPUT_DIR = Path("data/raw")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Full country list from plonkit.net/guide
# URL pattern is simply plonkit.net/<slug>
COUNTRIES = [
    # Africa
    {"name": "Botswana",                      "slug": "botswana"},
    {"name": "Egypt",                         "slug": "egypt"},
    {"name": "Eswatini",                      "slug": "eswatini"},
    {"name": "Ghana",                         "slug": "ghana"},
    {"name": "Kenya",                         "slug": "kenya"},
    {"name": "Lesotho",                       "slug": "lesotho"},
    {"name": "Madagascar",                    "slug": "madagascar"},
    {"name": "Mali",                          "slug": "mali"},
    {"name": "Namibia",                       "slug": "namibia"},
    {"name": "Nigeria",                       "slug": "nigeria"},
    {"name": "Reunion",                       "slug": "reunion"},
    {"name": "Rwanda",                        "slug": "rwanda"},
    {"name": "Senegal",                       "slug": "senegal"},
    {"name": "South Africa",                  "slug": "south-africa"},
    {"name": "São Tomé and Príncipe",         "slug": "sao-tome-and-principe"},
    {"name": "Tanzania",                      "slug": "tanzania"},
    {"name": "Tunisia",                       "slug": "tunisia"},
    {"name": "Uganda",                        "slug": "uganda"},
    # Antarctica
    {"name": "Antarctica",                    "slug": "antarctica"},
    {"name": "South Georgia & Sandwich Islands", "slug": "south-georgia"},
    # Asia
    {"name": "Bangladesh",                    "slug": "bangladesh"},
    {"name": "Bhutan",                        "slug": "bhutan"},
    {"name": "British Indian Ocean Territory","slug": "british-indian-ocean-territory"},
    {"name": "Cambodia",                      "slug": "cambodia"},
    {"name": "China",                         "slug": "china"},
    {"name": "Cyprus",                        "slug": "cyprus"},
    {"name": "Hong Kong",                     "slug": "hong-kong"},
    {"name": "India",                         "slug": "india"},
    {"name": "Indonesia",                     "slug": "indonesia"},
    {"name": "Iraq",                          "slug": "iraq"},
    {"name": "Israel & the West Bank",        "slug": "israel"},
    {"name": "Japan",                         "slug": "japan"},
    {"name": "Jordan",                        "slug": "jordan"},
    {"name": "Kazakhstan",                    "slug": "kazakhstan"},
    {"name": "Kyrgyzstan",                    "slug": "kyrgyzstan"},
    {"name": "Laos",                          "slug": "laos"},
    {"name": "Lebanon",                       "slug": "lebanon"},
    {"name": "Macau",                         "slug": "macau"},
    {"name": "Malaysia",                      "slug": "malaysia"},
    {"name": "Mongolia",                      "slug": "mongolia"},
    {"name": "Nepal",                         "slug": "nepal"},
    {"name": "Oman",                          "slug": "oman"},
    {"name": "Pakistan",                      "slug": "pakistan"},
    {"name": "Philippines",                   "slug": "philippines"},
    {"name": "Qatar",                         "slug": "qatar"},
    {"name": "Singapore",                     "slug": "singapore"},
    {"name": "South Korea",                   "slug": "south-korea"},
    {"name": "Sri Lanka",                     "slug": "sri-lanka"},
    {"name": "Taiwan",                        "slug": "taiwan"},
    {"name": "Thailand",                      "slug": "thailand"},
    {"name": "Turkey",                        "slug": "turkey"},
    {"name": "United Arab Emirates",          "slug": "united-arab-emirates"},
    {"name": "Vietnam",                       "slug": "vietnam"},
    # Europe
    {"name": "Albania",                       "slug": "albania"},
    {"name": "Andorra",                       "slug": "andorra"},
    {"name": "Austria",                       "slug": "austria"},
    {"name": "Azores",                        "slug": "azores"},
    {"name": "Belarus",                       "slug": "belarus"},
    {"name": "Belgium",                       "slug": "belgium"},
    {"name": "Bulgaria",                      "slug": "bulgaria"},
    {"name": "Croatia",                       "slug": "croatia"},
    {"name": "Czechia",                       "slug": "czechia"},
    {"name": "Denmark",                       "slug": "denmark"},
    {"name": "Estonia",                       "slug": "estonia"},
    {"name": "Faroe Islands",                 "slug": "faroe-islands"},
    {"name": "Finland",                       "slug": "finland"},
    {"name": "France",                        "slug": "france"},
    {"name": "Germany",                       "slug": "germany"},
    {"name": "Gibraltar",                     "slug": "gibraltar"},
    {"name": "Greece",                        "slug": "greece"},
    {"name": "Hungary",                       "slug": "hungary"},
    {"name": "Iceland",                       "slug": "iceland"},
    {"name": "Ireland",                       "slug": "ireland"},
    {"name": "Isle of Man",                   "slug": "isle-of-man"},
    {"name": "Italy",                         "slug": "italy"},
    {"name": "Jersey",                        "slug": "jersey"},
    {"name": "Latvia",                        "slug": "latvia"},
    {"name": "Liechtenstein",                 "slug": "liechtenstein"},
    {"name": "Lithuania",                     "slug": "lithuania"},
    {"name": "Luxembourg",                    "slug": "luxembourg"},
    {"name": "Madeira",                       "slug": "madeira"},
    {"name": "Malta",                         "slug": "malta"},
    {"name": "Monaco",                        "slug": "monaco"},
    {"name": "Montenegro",                    "slug": "montenegro"},
    {"name": "Netherlands",                   "slug": "netherlands"},
    {"name": "North Macedonia",               "slug": "north-macedonia"},
    {"name": "Norway",                        "slug": "norway"},
    {"name": "Poland",                        "slug": "poland"},
    {"name": "Portugal",                      "slug": "portugal"},
    {"name": "Romania",                       "slug": "romania"},
    {"name": "Russia",                        "slug": "russia"},
    {"name": "San Marino",                    "slug": "san-marino"},
    {"name": "Serbia",                        "slug": "serbia"},
    {"name": "Slovakia",                      "slug": "slovakia"},
    {"name": "Slovenia",                      "slug": "slovenia"},
    {"name": "Spain",                         "slug": "spain"},
    {"name": "Svalbard",                      "slug": "svalbard"},
    {"name": "Sweden",                        "slug": "sweden"},
    {"name": "Switzerland",                   "slug": "switzerland"},
    {"name": "Ukraine",                       "slug": "ukraine"},
    {"name": "United Kingdom",                "slug": "united-kingdom"},
    # North America
    {"name": "Alaska",                        "slug": "alaska"},
    {"name": "Bermuda",                       "slug": "bermuda"},
    {"name": "Canada",                        "slug": "canada"},
    {"name": "Costa Rica",                    "slug": "costa-rica"},
    {"name": "Dominican Republic",            "slug": "dominican-republic"},
    {"name": "Greenland",                     "slug": "greenland"},
    {"name": "Guatemala",                     "slug": "guatemala"},
    {"name": "Hawaii",                        "slug": "hawaii"},
    {"name": "Martinique",                    "slug": "martinique"},
    {"name": "Mexico",                        "slug": "mexico"},
    {"name": "Panama",                        "slug": "panama"},
    {"name": "Puerto Rico",                   "slug": "puerto-rico"},
    {"name": "Saint Pierre and Miquelon",     "slug": "saint-pierre-and-miquelon"},
    {"name": "US Minor Outlying Islands",     "slug": "us-minor-outlying-islands"},
    {"name": "US Virgin Islands",             "slug": "us-virgin-islands"},
    {"name": "United States of America",      "slug": "united-states-of-america"},
    # Oceania
    {"name": "American Samoa",                "slug": "american-samoa"},
    {"name": "Australia",                     "slug": "australia"},
    {"name": "Christmas Island",              "slug": "christmas-island"},
    {"name": "Cocos Islands",                 "slug": "cocos-islands"},
    {"name": "Guam",                          "slug": "guam"},
    {"name": "New Zealand",                   "slug": "new-zealand"},
    {"name": "Northern Mariana Islands",      "slug": "northern-mariana-islands"},
    {"name": "Pitcairn Islands",              "slug": "pitcairn-islands"},
    {"name": "Vanuatu",                       "slug": "vanuatu"},
    # South America
    {"name": "Argentina",                     "slug": "argentina"},
    {"name": "Bolivia",                       "slug": "bolivia"},
    {"name": "Brazil",                        "slug": "brazil"},
    {"name": "Chile",                         "slug": "chile"},
    {"name": "Colombia",                      "slug": "colombia"},
    {"name": "Curaçao",                       "slug": "curacao"},
    {"name": "Ecuador",                       "slug": "ecuador"},
    {"name": "Falkland Islands",              "slug": "falkland-islands"},
    {"name": "Peru",                          "slug": "peru"},
    {"name": "Uruguay",                       "slug": "uruguay"},
]

# Add URL to each entry
for c in COUNTRIES:
    c["url"] = f"{BASE_URL}/{c['slug']}"


def scrape_country(page, country: dict) -> dict:
    """Scrape a single country page and return structured data."""
    url = country["url"]
    print(f"  Scraping: {country['name']} ({url})")

    try:
        page.goto(url, wait_until="networkidle", timeout=30000)
        time.sleep(1)
        html = page.content()
    except Exception as e:
        print(f"  ERROR loading {url}: {e}")
        return {**country, "error": str(e), "sections": []}

    soup = BeautifulSoup(html, "html.parser")

    # Remove nav, footer, script, style noise
    for tag in soup(["nav", "footer", "script", "style", "noscript"]):
        tag.decompose()

    sections = []
    current_section = None

    # Walk through headings and paragraphs to build feature sections
    content_area = soup.find("main") or soup.find("article") or soup.body
    if not content_area:
        return {**country, "sections": []}

    for el in content_area.find_all(["h1", "h2", "h3", "h4", "p", "ul", "li"]):
        tag = el.name
        text = el.get_text(separator=" ", strip=True)
        if not text:
            continue

        if tag in ("h1", "h2", "h3", "h4"):
            if current_section:
                sections.append(current_section)
            current_section = {"heading": text, "content": []}
        else:
            if current_section is None:
                current_section = {"heading": "General", "content": []}
            current_section["content"].append(text)

    if current_section:
        sections.append(current_section)

    return {
        "name": country["name"],
        "slug": country["slug"],
        "url": url,
        "sections": sections,
    }


def main():
    # Save the index
    index_path = Path("data/countries_index.json")
    index_path.parent.mkdir(exist_ok=True)
    index_path.write_text(json.dumps(COUNTRIES, indent=2))
    print(f"{len(COUNTRIES)} countries in index. Saved to {index_path}")

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(
            user_agent=(
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/120.0.0.0 Safari/537.36"
            )
        )
        page = context.new_page()

        for i, country in enumerate(COUNTRIES):
            out_path = OUTPUT_DIR / f"{country['slug']}.json"
            if out_path.exists():
                print(f"  Skipping {country['slug']} (already scraped)")
                continue

            data = scrape_country(page, country)
            out_path.write_text(json.dumps(data, indent=2, ensure_ascii=False))
            section_count = len(data.get("sections", []))
            print(f"  [{i+1}/{len(COUNTRIES)}] {country['name']} — {section_count} sections → {out_path}")
            time.sleep(0.75)  # be polite to the server

        browser.close()
    print("\nScraping complete.")


if __name__ == "__main__":
    main()
