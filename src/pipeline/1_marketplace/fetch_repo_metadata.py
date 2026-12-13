"""
fetch_repo_metadata.py: for each action's source repo, fetch metadata + action.yml + README
through the GitHub GraphQL API (10 repos per request).

Needs a token:  GitHub -> Settings -> Developer settings -> Personal access tokens
                -> Fine-grained -> "Public repositories (read-only)" is enough.
                Then:  export GITHUB_TOKEN=github_pat_xxx

Input:  listing_details.jsonl
Output: repo_metadata.jsonl   (resumable)

Run:    python -m pip install requests
        python fetch_repo_metadata.py
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(1, str(_Path(__file__).resolve().parents[2] / "lib"))   # src/lib/ (paths.py, repo_features.py)
import paths  # noqa: E402
import json, os, time, requests

TOKEN = os.environ.get("GITHUB_TOKEN")
if not TOKEN:
    raise SystemExit("Set GITHUB_TOKEN first (see the comment at the top of this file).")

IN, OUT = paths.LISTING_DETAILS, paths.REPO_METADATA
BATCH = 10
README_MAX = 20000   # characters kept per README

FIELDS = """
  nameWithOwner description url homepageUrl
  stargazerCount forkCount isArchived isFork
  createdAt pushedAt
  owner { login __typename }
  licenseInfo { spdxId }
  repositoryTopics(first: 20) { nodes { topic { name } } }
  latestRelease { tagName publishedAt }
  releases { totalCount }
  openIssues: issues(states: OPEN) { totalCount }
  closedIssues: issues(states: CLOSED) { totalCount }
  mentionableUsers { totalCount }
  actionYml:  object(expression: "HEAD:action.yml")  { ... on Blob { text } }
  actionYaml: object(expression: "HEAD:action.yaml") { ... on Blob { text } }
  readme1:    object(expression: "HEAD:README.md")   { ... on Blob { text } }
  readme2:    object(expression: "HEAD:readme.md")   { ... on Blob { text } }
  readme3:    object(expression: "HEAD:Readme.md")   { ... on Blob { text } }
  securityMd: object(expression: "HEAD:SECURITY.md") { ... on Blob { byteSize } }
  dependabot: object(expression: "HEAD:.github/dependabot.yml") { ... on Blob { byteSize } }
"""

def gql(query):
    for attempt in range(5):
        r = requests.post("https://api.github.com/graphql",
                          json={"query": query},
                          headers={"Authorization": f"bearer {TOKEN}"},
                          timeout=90)
        if r.status_code == 200:
            return r.json()
        wait = 30 * (attempt + 1)
        print(f"  HTTP {r.status_code}; retrying in {wait}s")
        time.sleep(wait)
    raise SystemExit("GraphQL kept failing; run again later to resume.")

def text(node):
    return (node or {}).get("text")

rows = [json.loads(l) for l in open(IN) if l.strip()]
rows = [r for r in rows if r.get("owner") and r.get("repo")]
done = set()
if os.path.exists(OUT):
    done = {json.loads(l)["slug"] for l in open(OUT) if l.strip()}
todo = [r for r in rows if r["slug"] not in done]
print(f"{len(done)} already done, {len(todo)} to go")

with open(OUT, "a") as out:
    for start in range(0, len(todo), BATCH):
        batch = todo[start:start + BATCH]
        parts = [f'r{i}: repository(owner: {json.dumps(r["owner"])}, name: {json.dumps(r["repo"])}) {{ {FIELDS} }}'
                 for i, r in enumerate(batch)]
        res = gql("query { " + " ".join(parts) + " rateLimit { remaining resetAt } }")
        data = res.get("data") or {}
        for i, r in enumerate(batch):
            d = data.get(f"r{i}")
            if not d:
                out.write(json.dumps({"slug": r["slug"], "error": "repo not found"}) + "\n")
                continue
            readme = text(d["readme1"]) or text(d["readme2"]) or text(d["readme3"]) or ""
            out.write(json.dumps({
                "slug": r["slug"],
                "repo": d["nameWithOwner"],
                "repo_description": d["description"],
                "owner_type": d["owner"]["__typename"],          # User / Organization
                "stars": d["stargazerCount"],
                "forks": d["forkCount"],
                "archived": d["isArchived"],
                "is_fork": d["isFork"],
                "created_at": d["createdAt"],
                "pushed_at": d["pushedAt"],
                "license": (d["licenseInfo"] or {}).get("spdxId"),
                "topics": [n["topic"]["name"] for n in d["repositoryTopics"]["nodes"]],
                "latest_release": (d["latestRelease"] or {}).get("tagName"),
                "latest_release_at": (d["latestRelease"] or {}).get("publishedAt"),
                "release_count": d["releases"]["totalCount"],
                "open_issues": d["openIssues"]["totalCount"],
                "closed_issues": d["closedIssues"]["totalCount"],
                "mentionable_users": d["mentionableUsers"]["totalCount"],
                "has_security_md": d["securityMd"] is not None,
                "has_dependabot": d["dependabot"] is not None,
                "action_yml": text(d["actionYml"]) or text(d["actionYaml"]),
                "readme": readme[:README_MAX],
            }) + "\n")
        out.flush()
        rl = data.get("rateLimit", {})
        print(f"[{min(start + BATCH, len(todo))}/{len(todo)}] rate limit left: {rl.get('remaining')}")
        time.sleep(1)
