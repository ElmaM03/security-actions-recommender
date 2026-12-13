"""
scrape_listing_details.py: visit each Marketplace listing page and grab what only that page has:
  - the source repo
  - Marketplace tags/categories
  - whether the creator is verified
Everything else (description, stars, inputs...) comes from the API in fetch_repo_metadata.py.

The source repo is found in several ways, so one changed link doesn't break it:
  1. a link whose text contains "source code"
  2. links to the repo's issues / pull requests / security pages
  3. a "uses: owner/repo@..." snippet anywhere in the page
If none work, a screenshot + HTML are saved to debug/ so you can see what the page showed.

Input:  marketplace_security.json   (from the listing scraper)
Output: listing_details.jsonl       (one JSON object per line, resumable)

Run:    python scrape_listing_details.py
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(1, str(_Path(__file__).resolve().parents[2] / "lib"))   # src/lib/ (paths.py, repo_features.py)
import paths  # noqa: E402
import json, os, re, time
from playwright.sync_api import sync_playwright, TimeoutError as PWTimeout

IN = paths.MARKETPLACE_SECURITY
OUT = paths.LISTING_DETAILS
DELAY = 2.5          # seconds between pages, be polite
LIMIT = None            # quick test; set to None for the full run
HEADLESS = True      # set False to watch the browser

listings = json.load(open(IN))
done = set()
if os.path.exists(OUT):
    with open(OUT) as f:
        done = {json.loads(line)["slug"] for line in f if line.strip()}
todo = [l for l in listings if l["slug"] not in done][:LIMIT]
print(f"{len(done)} already done, {len(todo)} to go")
os.makedirs(paths.DEBUG_DIR, exist_ok=True)

EXTRACT_JS = r"""() => {
  const links = [...document.querySelectorAll('a[href]')];
  const abs = a => a.href || '';
  // 1. "View source code" style link
  const src = links.find(a => /source code/i.test(a.innerText || a.getAttribute('aria-label') || ''));
  // 2. links to /owner/repo/issues, /pulls, /security
  const RESERVED = ['marketplace','features','settings','orgs','users','sponsors','apps','login','signup','topics','collections','enterprise','pricing','about','site','security'];
  let viaIssues = null;
  for (const a of links) {
    const m = abs(a).match(/^https:\/\/github\.com\/([^\/?#]+)\/([^\/?#]+)\/(issues|pulls|security)(?:[\/?#]|$)/);
    if (m && !RESERVED.includes(m[1].toLowerCase())) { viaIssues = `https://github.com/${m[1]}/${m[2]}`; break; }
  }
  // 3. "uses: owner/repo@" snippet in the HTML (e.g. the "Use latest version" box)
  const um = document.documentElement.innerHTML.match(/uses:\s*([A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+)(?:\/[^@\s]*)?@/);
  const viaUses = um ? `https://github.com/${um[1]}` : null;

  const tags = links
    .filter(a => (a.getAttribute('href') || '').includes('category='))
    .map(a => a.innerText.trim()).filter(t => t && t.length < 40);
  const text = document.body.innerText;
  return {
    source_url: src ? abs(src) : (viaIssues || viaUses),
    source_method: src ? 'source_link' : (viaIssues ? 'issues_link' : (viaUses ? 'uses_snippet' : null)),
    tags: [...new Set(tags)],
    verified_creator: /verified creator|has verified the publisher/i.test(text),
    not_certified_notice: /not certified by GitHub/i.test(text),
  };
}"""

def repo_from_url(url):
    m = re.match(r"https://github\.com/([^/]+)/([^/#?]+)", url or "")
    if not m:
        return None, None
    repo = m.group(2)
    return m.group(1), repo[:-4] if repo.endswith(".git") else repo

with sync_playwright() as p, open(OUT, "a") as out:
    browser = p.chromium.launch(headless=HEADLESS)
    page = browser.new_page(
        viewport={"width": 1400, "height": 1000},
        user_agent=("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/130.0 Safari/537.36"))
    for i, l in enumerate(todo, 1):
        url = f"https://github.com/marketplace/actions/{l['slug']}"
        info = None
        for attempt in range(3):
            try:
                page.goto(url, wait_until="domcontentloaded", timeout=30000)
                try:   # give the sidebar a moment, but don't fail if the text differs
                    page.wait_for_selector("text=/source code|Open an issue/i", timeout=8000)
                except PWTimeout:
                    page.wait_for_timeout(2000)
                info = page.evaluate(EXTRACT_JS)
                if info["source_url"]:
                    break
                print(f"  {l['slug']}: no repo link found (attempt {attempt + 1})")
            except PWTimeout:
                print(f"  {l['slug']}: page load timeout (attempt {attempt + 1})")
            time.sleep(10 * (attempt + 1))
        if not info or not info["source_url"]:
            page.screenshot(path=f"{paths.DEBUG_DIR}/{l['slug']}.png", full_page=True)
            open(f"{paths.DEBUG_DIR}/{l['slug']}.html", "w").write(page.content())
            print(f"  saved {paths.DEBUG_DIR}/{l['slug']}.png and .html")
            info = info or {"source_url": None, "source_method": None, "tags": [],
                            "verified_creator": None, "not_certified_notice": None}
        owner, repo = repo_from_url(info["source_url"])
        row = {"slug": l["slug"], "title": l["title"], "owner": owner, "repo": repo, **info}
        out.write(json.dumps(row) + "\n")
        out.flush()
        print(f"[{i}/{len(todo)}] {l['slug']} -> {owner}/{repo}  ({info['source_method']})")
        time.sleep(DELAY)
    browser.close()