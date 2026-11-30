"""Download Inter + JetBrains Mono (latin subset) for offline use."""

from __future__ import annotations

import re
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "deploy" / "app" / "static" / "fonts"
UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
)
CSS_URL = (
    "https://fonts.googleapis.com/css2"
    "?family=Inter:wght@400;600&family=JetBrains+Mono:wght@400;600&display=swap"
)


def get(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    css = get(CSS_URL).decode("utf-8")

    # Split on the latin subset comment; each following block has family/weight/url.
    blocks = re.split(r"/\*\s*([a-z-]+)\s*\*/", css)
    saved = []
    for index in range(1, len(blocks), 2):
        subset = blocks[index]
        if subset != "latin":
            continue
        block = blocks[index + 1]
        family = re.search(r"font-family:\s*'([^']+)'", block).group(1)
        weight = re.search(r"font-weight:\s*(\d+)", block).group(1)
        url = re.search(r"url\((https://[^)]+\.woff2)\)", block).group(1)
        slug = family.lower().replace(" ", "-")
        target = OUT / f"{slug}-{weight}.woff2"
        target.write_bytes(get(url))
        saved.append((family, weight, target.name, round(target.stat().st_size / 1024, 1)))

    for row in saved:
        print(row)


if __name__ == "__main__":
    main()
