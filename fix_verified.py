"""
Fix the verified_creator flag in listing_details.jsonl.

1. Scrape the Marketplace with the "Verified creators" filter into marketplace_verified.json
   (same scraper as before, just a different BASE url and OUT file).
2. Run:  python fix_verified.py
   Every slug in marketplace_verified.json gets verified_creator = true; all others false.
   A backup of the old file is kept as listing_details.backup.jsonl.
"""
import json, shutil

verified = {r["slug"] for r in json.load(open("marketplace_verified.json"))}
print(f"{len(verified)} verified actions in marketplace_verified.json")

shutil.copy("listing_details.jsonl", "listing_details.backup.jsonl")
rows = [json.loads(l) for l in open("listing_details.jsonl") if l.strip()]
missing = verified - {r["slug"] for r in rows}
for r in rows:
    r["verified_creator"] = r["slug"] in verified
with open("listing_details.jsonl", "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")

print(f"Updated {len(rows)} rows: {sum(r['verified_creator'] for r in rows)} verified, "
      f"{sum(not r['verified_creator'] for r in rows)} not verified")
if missing:
    print(f"Note: {len(missing)} verified slugs weren't in listing_details.jsonl, e.g. {sorted(missing)[:5]}")
