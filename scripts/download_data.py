"""
Downloads a small public-domain text file to use as a training demo.

Default: "The Time Machine" by H.G. Wells (public domain) from Project
Gutenberg, trimmed of the license header/footer. Swap DATA_URL for any
plain-text corpus you like.
"""

import re
import urllib.request

DATA_URL = "https://www.gutenberg.org/files/35/35-0.txt"
OUTPUT_PATH = "data/sample.txt"


def main():
    print(f"Downloading from {DATA_URL} ...")
    with urllib.request.urlopen(DATA_URL) as response:
        raw = response.read().decode("utf-8", errors="ignore")

    # Strip Project Gutenberg's boilerplate header/footer.
    start_match = re.search(r"\*\*\* START OF.*?\*\*\*", raw, re.DOTALL)
    end_match = re.search(r"\*\*\* END OF.*?\*\*\*", raw, re.DOTALL)
    if start_match and end_match:
        raw = raw[start_match.end():end_match.start()]

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        f.write(raw.strip())

    print(f"Saved cleaned text to {OUTPUT_PATH} ({len(raw):,} characters)")


if __name__ == "__main__":
    main()
