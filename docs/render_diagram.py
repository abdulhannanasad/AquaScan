"""Render docs/architecture.svg to PNG (needs Playwright + Chromium)."""
import pathlib, sys
from playwright.sync_api import sync_playwright
svg = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "docs/architecture.svg").resolve()
png = svg.with_suffix(".png")
with sync_playwright() as p:
    b = p.chromium.launch()
    pg = b.new_page(viewport={"width": 1280, "height": 850}, device_scale_factor=2)
    pg.goto(svg.as_uri())
    pg.screenshot(path=str(png))
    b.close()
print(png)
