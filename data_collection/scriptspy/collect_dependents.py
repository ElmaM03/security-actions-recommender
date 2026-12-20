#!/usr/bin/env python3
"""
Collect the dependent repositories of every GitHub Marketplace security action.

Pipeline (each stage is resumable, state lives in one SQLite file):

  1. listing    Marketplace ?type=actions&category=security, page by page -> slugs
  2. resolve    each /marketplace/actions/<slug> page -> source repo (owner/repo)
  3. dependents <repo>/network/dependents (Insights > Dependency graph > Dependents)
                -> every dependent repo, with stars/forks as shown on the page
  4. enrich     GitHub GraphQL API (token from env var GITHUB_TOKEN) -> fork,
                archived, stars, created/pushed dates, commit count, language
  5. export     CSV files in the output folder

Setup:
    pip install playwright requests
    playwright install chromium
    export GITHUB_TOKEN=...        # only needed for the enrich stage (never hard-code it)

Usage:
    python collect_dependents.py all                 # stages 1-5
    python collect_dependents.py listing
    python collect_dependents.py resolve
    python collect_dependents.py dependents --max-dependents 3000
    python collect_dependents.py enrich
    python collect_dependents.py export
    python collect_dependents.py status              # progress summary

Stop with Ctrl-C at any time and re-run the same command to continue.
"""
import argparse
import csv
import os
import random
import re
import sqlite3
import sys
import time

import requests
from playwright.sync_api import TimeoutError as PWTimeout
from playwright.sync_api import sync_playwright

BASE = "https://github.com"
LIST_URL = BASE + "/marketplace?type=actions&category=security&page={page}"
SLUG_RE = re.compile(r"^/marketplace/actions/([^/?#]+)/?(?:[?#].*)?$")
REPO_URL_RE = re.compile(r"^https://github\.com/([^/?#]+)/([^/?#]+)/?$")
# two-segment github.com URLs that are site pages, not repositories
RESERVED_OWNERS = {
    "marketplace", "features", "pricing", "about", "sponsors", "topics",
    "settings", "apps", "contact", "solutions", "resources", "enterprise",
    "readme", "customer-stories", "collections", "trending", "login", "join",
    "site", "security", "orgs", "users", "pulls", "issues", "notifications",
}


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


# --------------------------------------------------------------------------- db
def init_db(path):
    db = sqlite3.connect(path)
    db.executescript(
        """
        CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY, v TEXT);
        CREATE TABLE IF NOT EXISTS actions(
            slug TEXT PRIMARY KEY,
            repo TEXT,               -- owner/repo of the action's source code
            repo_via TEXT,           -- how the repo link was identified
            resolve_status TEXT,     -- NULL | ok | no_repo | not_found
            dep_status TEXT,         -- NULL | partial | done | capped | not_found
            dep_total INTEGER,       -- "N Repositories" shown on the dependents page
            dep_collected INTEGER DEFAULT 0,
            next_url TEXT            -- where to resume the dependents crawl
        );
        CREATE TABLE IF NOT EXISTS dependents(
            slug TEXT, dep_repo TEXT, stars INTEGER, forks INTEGER,
            PRIMARY KEY(slug, dep_repo)
        );
        CREATE TABLE IF NOT EXISTS repo_info(
            repo TEXT PRIMARY KEY, found INTEGER, is_fork INTEGER,
            is_archived INTEGER, stars INTEGER, forks INTEGER,
            created_at TEXT, pushed_at TEXT, commits INTEGER, language TEXT
        );
        """
    )
    return db


def get_meta(db, k, default=None):
    r = db.execute("SELECT v FROM meta WHERE k=?", (k,)).fetchone()
    return r[0] if r else default


def set_meta(db, k, v):
    db.execute("INSERT OR REPLACE INTO meta(k,v) VALUES(?,?)", (k, str(v)))
    db.commit()


# ---------------------------------------------------------------------- fetcher
class Fetcher:
    """Polite page loader: random delay, back-off on 429/403/5xx."""

    def __init__(self, page, lo, hi):
        self.page, self.lo, self.hi = page, lo, hi

    def get(self, url):
        """Returns True if loaded, False if 404. Raises after repeated failures."""
        for attempt in range(6):
            time.sleep(random.uniform(self.lo, self.hi))
            try:
                resp = self.page.goto(url, wait_until="domcontentloaded", timeout=45000)
                status = resp.status if resp else 0
            except PWTimeout:
                status = 0
            if status == 404:
                return False
            if status in (0, 403, 429, 500, 502, 503, 504):
                wait = min(30 * 2 ** attempt, 900)
                log(f"HTTP {status} on {url} -> sleeping {wait}s (attempt {attempt + 1}/6)")
                time.sleep(wait)
                continue
            return True
        raise RuntimeError(f"Giving up on {url}")


# ------------------------------------------------------------ stage 1: listing
def stage_listing(db, f, args):
    if get_meta(db, "listing_done") == "1" and not args.refresh_listing:
        log("listing already complete (use --refresh-listing to redo)")
        return
    page_no = int(get_meta(db, "listing_next_page", 1))
    empty_streak = 0
    while True:
        url = LIST_URL.format(page=page_no)
        if not f.get(url):
            break
        hrefs = f.page.eval_on_selector_all(
            'a[href^="/marketplace/actions/"]', "els => els.map(e => e.getAttribute('href'))"
        )
        slugs = {m.group(1) for h in hrefs if (m := SLUG_RE.match(h))}
        before = db.execute("SELECT COUNT(*) FROM actions").fetchone()[0]
        db.executemany("INSERT OR IGNORE INTO actions(slug) VALUES(?)", [(s,) for s in sorted(slugs)])
        db.commit()
        after = db.execute("SELECT COUNT(*) FROM actions").fetchone()[0]
        log(f"listing page {page_no}: {len(slugs)} links, {after - before} new, {after} total")
        empty_streak = empty_streak + 1 if after == before else 0
        if not slugs or empty_streak >= 2:  # ran past the last page
            break
        page_no += 1
        set_meta(db, "listing_next_page", page_no)
    set_meta(db, "listing_done", 1)
    log(f"listing finished: {db.execute('SELECT COUNT(*) FROM actions').fetchone()[0]} actions")


# ------------------------------------------------------------ stage 2: resolve
JS_LINKS = "els => els.map(e => ({href: e.href, text: (e.textContent || '').trim()}))"


def pick_repo(links):
    cands = []
    for l in links:
        m = REPO_URL_RE.match(l["href"])
        if m and m.group(1).lower() not in RESERVED_OWNERS:
            cands.append((l["text"].lower(), f"{m.group(1)}/{m.group(2)}"))
    for text, repo in cands:  # the "source code" link is the one we want
        if "source" in text:
            return repo, "source_link"
    if cands:
        return cands[0][1], "first_repo_link"
    return None, None


def stage_resolve(db, f, args):
    todo = [r[0] for r in db.execute("SELECT slug FROM actions WHERE resolve_status IS NULL")]
    log(f"resolving source repos for {len(todo)} actions")
    for i, slug in enumerate(todo, 1):
        if not f.get(f"{BASE}/marketplace/actions/{slug}"):
            db.execute("UPDATE actions SET resolve_status='not_found' WHERE slug=?", (slug,))
        else:
            links = f.page.eval_on_selector_all("a[href]", JS_LINKS)
            repo, via = pick_repo(links)
            if repo:
                db.execute(
                    "UPDATE actions SET repo=?, repo_via=?, resolve_status='ok' WHERE slug=?",
                    (repo, via, slug),
                )
            else:
                db.execute("UPDATE actions SET resolve_status='no_repo' WHERE slug=?", (slug,))
        db.commit()
        if i % 25 == 0:
            log(f"resolve {i}/{len(todo)}")


# --------------------------------------------------------- stage 3: dependents
JS_ROWS = """
rows => rows.map(r => {
  const a = r.querySelector('a[data-hovercard-type="repository"]');
  const num = sel => {
    const s = r.querySelector(sel);
    return s && s.parentElement ? s.parentElement.textContent.trim() : null;
  };
  return {href: a ? a.getAttribute('href') : null,
          stars: num('svg.octicon-star'), forks: num('svg.octicon-repo-forked')};
})
"""


def parse_count(txt):
    if not txt:
        return None
    t = txt.strip().lower().replace(",", "")
    try:
        return int(float(t[:-1]) * 1000) if t.endswith("k") else int(t)
    except ValueError:
        return None


def stage_dependents(db, f, args):
    todo = db.execute(
        "SELECT slug, repo, next_url, dep_collected FROM actions "
        "WHERE repo IS NOT NULL AND (dep_status IS NULL OR dep_status='partial')"
    ).fetchall()
    log(f"collecting dependents for {len(todo)} actions (cap {args.max_dependents} each)")
    for idx, (slug, repo, next_url, collected) in enumerate(todo, 1):
        url = next_url or f"{BASE}/{repo}/network/dependents?dependent_type=REPOSITORY"
        status = "partial"
        while url:
            if not f.get(url):
                status = "not_found"
                break
            if collected == 0 and "after=" not in url:
                body = f.page.inner_text("body")
                m = re.search(r"([\d,]+)\s+Repositor", body)
                if m:
                    db.execute("UPDATE actions SET dep_total=? WHERE slug=?",
                               (int(m.group(1).replace(",", "")), slug))
            rows = f.page.eval_on_selector_all("#dependents .Box-row", JS_ROWS)
            for r in rows:
                if not r["href"]:
                    continue
                dep = r["href"].strip("/")
                if dep.lower() == repo.lower():
                    continue
                cur = db.execute(
                    "INSERT OR IGNORE INTO dependents VALUES(?,?,?,?)",
                    (slug, dep, parse_count(r["stars"]), parse_count(r["forks"])),
                )
                collected += cur.rowcount
            nxt = f.page.locator('.paginate-container a:has-text("Next")')
            url = nxt.first.get_attribute("href") if nxt.count() else None
            if url and url.startswith("/"):
                url = BASE + url
            db.execute(
                "UPDATE actions SET dep_collected=?, next_url=?, dep_status='partial' WHERE slug=?",
                (collected, url, slug),
            )
            db.commit()
            if collected >= args.max_dependents:
                status = "capped"
                break
        else:
            status = "done"
        db.execute("UPDATE actions SET dep_status=?, next_url=NULL WHERE slug=?", (status, slug))
        db.commit()
        log(f"[{idx}/{len(todo)}] {slug} ({repo}): {collected} dependents, {status}")


# ------------------------------------------------------------- stage 4: enrich
GQL = "https://api.github.com/graphql"
FIELDS = (
    "isFork isArchived stargazerCount forkCount createdAt pushedAt "
    "primaryLanguage{name} defaultBranchRef{target{... on Commit{history{totalCount}}}}"
)


def gql_batch(token, repos):
    parts = []
    for i, r in enumerate(repos):
        owner, name = r.split("/", 1)
        parts.append(f'r{i}: repository(owner:{quote(owner)}, name:{quote(name)}){{{FIELDS}}}')
    q = "query{" + " ".join(parts) + " rateLimit{remaining resetAt}}"
    for attempt in range(5):
        resp = requests.post(GQL, json={"query": q},
                             headers={"Authorization": f"bearer {token}"}, timeout=60)
        if resp.status_code in (502, 503, 504, 403, 429):
            time.sleep(20 * (attempt + 1))
            continue
        resp.raise_for_status()
        return resp.json()
    raise RuntimeError("GraphQL kept failing")


def quote(s):
    import json
    return json.dumps(s)


def stage_enrich(db, f, args):
    token = os.environ.get("GITHUB_TOKEN")
    if not token:
        sys.exit("Set GITHUB_TOKEN in your environment first (do not hard-code it).")
    repos = [r[0] for r in db.execute(
        "SELECT DISTINCT dep_repo FROM dependents WHERE dep_repo NOT IN (SELECT repo FROM repo_info)")]
    log(f"enriching {len(repos)} distinct dependent repos via GraphQL")
    B = args.batch_size
    for i in range(0, len(repos), B):
        chunk = repos[i:i + B]
        out = gql_batch(token, chunk)
        data = out.get("data") or {}
        for j, repo in enumerate(chunk):
            d = data.get(f"r{j}")
            if not d:
                db.execute("INSERT OR REPLACE INTO repo_info(repo, found) VALUES(?,0)", (repo,))
                continue
            hist = ((d.get("defaultBranchRef") or {}).get("target") or {}).get("history") or {}
            db.execute(
                "INSERT OR REPLACE INTO repo_info VALUES(?,?,?,?,?,?,?,?,?,?)",
                (repo, 1, int(d["isFork"]), int(d["isArchived"]), d["stargazerCount"],
                 d["forkCount"], d["createdAt"], d["pushedAt"], hist.get("totalCount"),
                 (d.get("primaryLanguage") or {}).get("name")),
            )
        db.commit()
        rl = (data.get("rateLimit") or {})
        log(f"enrich {min(i + B, len(repos))}/{len(repos)}  rate-limit remaining: {rl.get('remaining')}")
        if rl.get("remaining") is not None and rl["remaining"] < 200:
            log("rate limit nearly exhausted; sleeping 15 min")
            time.sleep(900)


# ------------------------------------------------------------- stage 5: export
def dump(db, path, sql):
    cur = db.execute(sql)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([c[0] for c in cur.description])
        w.writerows(cur)
    log(f"wrote {path}")


def stage_export(db, f, args):
    os.makedirs(args.out, exist_ok=True)
    dump(db, os.path.join(args.out, "actions.csv"),
         "SELECT slug, repo, repo_via, resolve_status, dep_status, dep_total, dep_collected FROM actions")
    dump(db, os.path.join(args.out, "dependents.csv"),
         """SELECT d.slug AS action_slug, a.repo AS action_repo, d.dep_repo,
                   d.stars AS page_stars, d.forks AS page_forks,
                   i.found, i.is_fork, i.is_archived, i.stars, i.forks,
                   i.created_at, i.pushed_at, i.commits, i.language
            FROM dependents d
            JOIN actions a ON a.slug = d.slug
            LEFT JOIN repo_info i ON i.repo = d.dep_repo""")


def stage_status(db, f, args):
    q = lambda s: db.execute(s).fetchone()[0]
    print("actions listed        :", q("SELECT COUNT(*) FROM actions"))
    print("repos resolved        :", q("SELECT COUNT(*) FROM actions WHERE resolve_status='ok'"))
    print("no repo / not found   :", q("SELECT COUNT(*) FROM actions WHERE resolve_status IN ('no_repo','not_found')"))
    print("dependents done/capped:", q("SELECT COUNT(*) FROM actions WHERE dep_status IN ('done','capped')"))
    print("dependent rows        :", q("SELECT COUNT(*) FROM dependents"))
    print("distinct dependents   :", q("SELECT COUNT(DISTINCT dep_repo) FROM dependents"))
    print("enriched repos        :", q("SELECT COUNT(*) FROM repo_info"))


# ------------------------------------------------------------------------ main
STAGES = {"listing": stage_listing, "resolve": stage_resolve, "dependents": stage_dependents,
          "enrich": stage_enrich, "export": stage_export, "status": stage_status}
BROWSER_STAGES = {"listing", "resolve", "dependents"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=list(STAGES) + ["all"])
    ap.add_argument("--db", default="dependents.sqlite")
    ap.add_argument("--out", default="output")
    ap.add_argument("--min-delay", type=float, default=2.0)
    ap.add_argument("--max-delay", type=float, default=4.0)
    ap.add_argument("--max-dependents", type=int, default=3000,
                    help="stop crawling an action after this many dependents")
    ap.add_argument("--batch-size", type=int, default=40, help="repos per GraphQL query")
    ap.add_argument("--refresh-listing", action="store_true")
    ap.add_argument("--headed", action="store_true", help="show the browser window")
    args = ap.parse_args()

    db = init_db(args.db)
    stages = ["listing", "resolve", "dependents", "enrich", "export"] if args.stage == "all" else [args.stage]
    try:
        with sync_playwright() as p:
            browser = ctx = fetcher = None
            if any(s in BROWSER_STAGES for s in stages):
                browser = p.chromium.launch(headless=not args.headed)
                ctx = browser.new_context(viewport={"width": 1280, "height": 900})
                fetcher = Fetcher(ctx.new_page(), args.min_delay, args.max_delay)
            for s in stages:
                log(f"=== stage: {s} ===")
                STAGES[s](db, fetcher, args)
            if browser:
                browser.close()
    except KeyboardInterrupt:
        log("interrupted - progress is saved, re-run to resume")
    finally:
        db.commit()
        db.close()


if __name__ == "__main__":
    main()
