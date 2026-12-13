import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(1, str(_Path(__file__).resolve().parents[2] / "lib"))   # src/lib/ (paths.py, repo_features.py)
import paths  # noqa: E402
import json, os, time
from playwright.sync_api import sync_playwright, TimeoutError as PWTimeout

BASE = "https://github.com/marketplace?type=actions&category=security"
OUT = paths.MARKETPLACE_SECURITY
STUCK_PNG = f"{paths.DEBUG_DIR}/stuck.png"
NEXT = 'a:text-is("Next"):visible, button:text-is("Next"):visible'
DELAY_NEW = 4      # seconds between pages with new data
DELAY_SKIP = 1.5   # seconds when fast-forwarding through already-saved pages
BACKOFF = [60, 120, 240, 480]   # waits after a failed load

VISIBLE_LINKS_JS = """() => [...document.querySelectorAll('a[href^="/marketplace/actions/"]')]
  .filter(e => e.offsetParent !== null)
  .map(e => ({href: e.getAttribute('href'),
              title: e.innerText.trim(),
              card: (e.closest('div') || e).innerText}))"""
FIRST_HREF_JS = "() => { const l = (%s)(); return l.length ? l[0].href : null; }" % VISIBLE_LINKS_JS

# ---- resume from previous run ----
rows = json.load(open(OUT)) if os.path.exists(OUT) else []
seen = {"/marketplace/actions/" + r["slug"] for r in rows}
print(f"Resuming with {len(rows)} saved actions")

def looks_blocked(page):
    t = page.content().lower()
    return any(s in t for s in ("whoa there", "secondary rate limit", "too many requests"))

def wait_for_results(page, prev_first=None, timeout=20000):
    page.wait_for_function(
        f"prev => {{ const f = ({FIRST_HREF_JS})(); return f !== null && f !== prev; }}",
        arg=prev_first, timeout=timeout)

def recover(page):
    """Back off, reload, and wait for results to appear again."""
    for wait in BACKOFF:
        page.screenshot(path=STUCK_PNG, full_page=True)
        why = "looks rate-limited" if looks_blocked(page) else "results didn't load"
        print(f"  {why}; waiting {wait}s then reloading (see {STUCK_PNG})")
        time.sleep(wait)
        page.reload()
        try:
            wait_for_results(page)
            return True
        except PWTimeout:
            continue
    return False

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)   # set False to watch
    page = browser.new_page(viewport={"width": 1400, "height": 1000})
    page.goto(BASE)
    try:
        wait_for_results(page)
    except PWTimeout:
        if not recover(page):
            raise SystemExit("Couldn't load the first page.")

    page_no = 1
    for _ in range(500):   # safety cap
        links = page.evaluate(VISIBLE_LINKS_JS)
        new = 0
        for l in links:
            if l["href"] in seen:
                continue
            seen.add(l["href"])
            rows.append({"slug": l["href"].split("/")[-1].split("?")[0],
                         "title": l["title"], "card_text": l["card"],
                         "page": page_no})
            new += 1

        if new:
            json.dump(rows, open(OUT, "w"), indent=2)
            print(f"page {page_no}: +{new} (total {len(rows)})")
        else:
            print(f"page {page_no}: already saved, skipping")

        nxt = page.locator(NEXT).first
        if nxt.count() == 0 or nxt.get_attribute("aria-disabled") == "true":
            print("Reached the last page.")
            break

        prev_first = links[0]["href"] if links else None
        time.sleep(DELAY_NEW if new else DELAY_SKIP)
        nxt.scroll_into_view_if_needed()
        nxt.click()
        page.wait_for_timeout(500)
        if "/marketplace/actions/" in page.url:
            print("  Clicked into an action page by mistake; going back")
            page.go_back()
            continue
        try:
            wait_for_results(page, prev_first)
            page_no += 1
        except PWTimeout:
            if not recover(page):
                print("Still failing after all retries. Stopping; run the script again later to resume.")
                break
            # a reload may have sent us back to page 1; the skip logic handles that
            page_no = 1 if page.evaluate(FIRST_HREF_JS) == rows[0]["slug"] else page_no + 1

    browser.close()

print(f"Done: {len(rows)} actions saved to {OUT}")