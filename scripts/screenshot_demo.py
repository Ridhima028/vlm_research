"""Smoke-test the running demo in a real browser: open every tab, click the browsing controls,
collect console/page errors and save screenshots.

  python scripts/screenshot_demo.py http://127.0.0.1:7860 out_dir [--mobile]
Needs `pip install playwright && python -m playwright install chromium`. Exits 1 on any page error.
"""
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

TABS = ["Overview", "Pilot", "C1 Flood-only removal", "C2 River vs. flood", "C3 Prompt experiment",
        "Methods & limitations"]


def main(url, out, mobile=False):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    errors = []
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 390, "height": 844} if mobile else {"width": 1280, "height": 900},
                                device_scale_factor=1)
        page.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
        page.on("console", lambda m: errors.append(f"console.{m.type}: {m.text}") if m.type == "error" else None)
        page.goto(url, wait_until="networkidle", timeout=120_000)
        page.wait_for_timeout(2500)
        suffix = "_mobile" if mobile else ""
        for i, tab in enumerate(TABS):
            target = page.get_by_role("tab", name=tab).locator("visible=true")
            if target.count() == 0:  # narrow screens: Gradio moves extra tabs into a "More tabs" menu
                page.get_by_role("button", name="More tabs").click()
                page.wait_for_timeout(400)
                items = page.get_by_text(tab, exact=True)
                target = next(items.nth(k) for k in range(items.count())
                              if (items.nth(k).bounding_box() or {}).get("height", 0) > 10)
            target.first.click()
            page.wait_for_timeout(1500)
            if tab.startswith("C1") or tab.startswith("C2"):
                page.get_by_role("button", name="Random example").locator("visible=true").first.click()
                page.wait_for_timeout(2000)
            if tab.startswith("C2"):
                page.get_by_text("Mixed: permanent + flood", exact=False).first.click()
                page.wait_for_timeout(1500)
                page.get_by_role("button", name="Random example").locator("visible=true").first.click()
                page.wait_for_timeout(2000)
            page.screenshot(path=str(out / f"{i}_{tab.split()[0].lower()}{suffix}.png"), full_page=True)
            print(f"ok: {tab}")
        browser.close()
    for e in errors:
        print(e)
    return 1 if any(e.startswith("pageerror") for e in errors) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2], "--mobile" in sys.argv))
