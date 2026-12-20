"""
Fix the verified_creator flag in listing_details.jsonl.

1. Scrape the Marketplace with the "Verified creators" filter into marketplace_verified.json
   (same scraper as before, just a different BASE url and OUT file).
2. Run:  python fix_verified.py
   Every slug in marketplace_verified.json gets verified_creator = true; all others false.
   A backup of the old file is kept as listing_details.backup.jsonl.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(1, str(_Path(__file__).resolve().parents[2] / "lib"))   # src/lib/ (paths.py, repo_features.py)
import paths  # noqa: E402
import json, shutil

verified = {r["slug"] for r in json.load(open(paths.MARKETPLACE_VERIFIED))}
print(f"{len(verified)} verified actions in marketplace_verified.json")

shutil.copy(paths.LISTING_DETAILS, paths.LISTING_DETAILS_BACKUP)
rows = [json.loads(l) for l in open(paths.LISTING_DETAILS) if l.strip()]
missing = verified - {r["slug"] for r in rows}
for r in rows:
    r["verified_creator"] = r["slug"] in verified
with open(paths.LISTING_DETAILS, "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")

print(f"Updated {len(rows)} rows: {sum(r['verified_creator'] for r in rows)} verified, "
      f"{sum(not r['verified_creator'] for r in rows)} not verified")
if missing:
    print(f"Note: {len(missing)} verified slugs weren't in listing_details.jsonl, e.g. {sorted(missing)[:5]}")
