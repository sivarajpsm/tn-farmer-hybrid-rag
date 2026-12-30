"""
STEP 2, PART 1: Capture the TNAU scheme page with Playwright.

Implementation steps in this file:
    STEP 1: Read the page addresses from config/urls.json
    STEP 2: Remove "#section" parts and duplicate pages
    STEP 3: Open each page in a real browser (Playwright)
    STEP 4: Save the HTML in data/raw/

Where it fits in the RAG pipeline:
    [CAPTURE] -> clean -> chunk -> index -> retrieve -> answer

Who does what:
    Playwright    = opens the page and gives us its HTML (this file)
    BeautifulSoup = reads that HTML and extracts the text (next file)

Run it from the project folder:
    python scripts/download.py
"""

import json
from pathlib import Path

from playwright.sync_api import sync_playwright

# ---------------------------------------------------------------
# Settings: kept at the top so they are easy to find and change
# ---------------------------------------------------------------
CONFIG_FILE = Path("config/urls.json")
RAW_FOLDER = Path("data/raw")

# Playwright measures time in milliseconds: 60,000 ms = 60 seconds.
TIMEOUT_MS = 60000


# ---------------------------------------------------------------
# STEP 1: Read the page addresses
# ---------------------------------------------------------------
def load_urls():
    """Read urls.json and return a dictionary like {"state": "https://..."}."""
    file_text = CONFIG_FILE.read_text(encoding="utf-8")
    urls = json.loads(file_text)
    return urls


# ---------------------------------------------------------------
# STEP 2: Find the unique pages
# ---------------------------------------------------------------
def find_unique_pages(urls):
    """
    Return the list of different pages we need to capture.

    "Schemes.html#sls" and "Schemes.html#cs" are the same page.
    The part after "#" only tells a browser where to scroll.
    """
    unique_pages = []

    for level, url in urls.items():
        # Step 2a: Split at "#" and keep only the part before it.
        page_url = url.split("#")[0]
        print("  Level:", level, "-> page:", page_url)

        # Step 2b: Add the page only if it is not already in our list.
        if page_url not in unique_pages:
            unique_pages.append(page_url)

    return unique_pages


# ---------------------------------------------------------------
# STEP 3: Open the page in a browser and take its HTML
# ---------------------------------------------------------------
def capture_page(browser, page_url):
    """Open one page in the browser and return its HTML as text."""
    # Step 3a: Open a new, empty browser tab.
    tab = browser.new_page()

    # Step 3b: Go to the address and wait until the HTML is ready.
    response = tab.goto(
        page_url,
        wait_until="domcontentloaded",
        timeout=TIMEOUT_MS,
    )

    # Step 3c: Stop if the website returned an error such as 404 or 500.
    # Playwright does not raise an error for these, so we check ourselves.
    if not response.ok:
        raise RuntimeError(f"Website returned {response.status} for {page_url}")

    # Step 3d: Take the HTML as the browser sees it, after JavaScript.
    html = tab.content()

    # Step 3e: Close the tab to free memory.
    tab.close()
    return html


# ---------------------------------------------------------------
# STEP 4: Save the HTML
# ---------------------------------------------------------------
def save_page(page_url, html):
    """Save the HTML in data/raw/ and return the path of the saved file."""
    RAW_FOLDER.mkdir(parents=True, exist_ok=True)

    # The last part of the address becomes the file name: "Schemes.html".
    file_name = page_url.split("/")[-1]
    file_path = RAW_FOLDER / file_name

    file_path.write_text(html, encoding="utf-8")
    return file_path


# ---------------------------------------------------------------
# Run all the steps in order
# ---------------------------------------------------------------
def main():
    print("STEP 1: Reading the page addresses")
    urls = load_urls()

    print("STEP 2: Finding the unique pages")
    pages = find_unique_pages(urls)
    print("  Pages to capture:", len(pages))

    # "with" closes Playwright for us, even if an error happens.
    with sync_playwright() as playwright:
        # headless=True means the browser runs without a visible window.
        # Change it to False to watch the browser work.
        browser = playwright.chromium.launch(headless=True)

        for page_url in pages:
            print("STEP 3: Opening the page in the browser")
            html = capture_page(browser, page_url)

            print("STEP 4: Saving the HTML")
            file_path = save_page(page_url, html)
            print("  Saved:", file_path, "-", len(html), "characters")

        browser.close()

    print("DONE")


# Run main() only when this file is started directly,
# not when another file imports it.
if __name__ == "__main__":
    main()
