"""Build two Excalidraw diagrams in docs/ (run: python docs/make_diagrams.py):
  system_overview.excalidraw    the current, code-based recommender (steps 1-34)
  system_before_gbm.excalidraw  the original metadata recommender (gradient boosting, steps 01-21)
One colour = one meaning, explained in a legend; numbered lanes read top to bottom, left to right."""
import json
import random
import sys

TITLE_FONT, BODY_FONT = 5, 6         # Excalifont (hand-drawn) for titles, Nunito (clean) for box text
CW = 0.56                            # average character width / font size (Nunito)

DATA, STEP, MODEL, OUT, CHECK = "#a5d8ff", "#fff3bf", "#b2f2bb", "#ffd8a8", "#f1f3f5"
INK, GREY, LANE = "#1e1e1e", "#495057", "#f8f9fa"


class D:
    def __init__(self, seed):
        random.seed(seed)
        self.E = []

    def base(self, t, id, x, y, w, h, **kw):
        d = dict(id=id, type=t, x=x, y=y, width=w, height=h, angle=0, strokeColor=INK,
                 backgroundColor="transparent", fillStyle="solid", strokeWidth=2, strokeStyle="solid",
                 roughness=1, opacity=100, groupIds=[], frameId=None, roundness=None,
                 seed=random.randint(1, 2 ** 31 - 1), version=1, versionNonce=random.randint(1, 2 ** 31 - 1),
                 isDeleted=False, boundElements=[], updated=1, link=None, locked=False)
        d.update(kw)
        self.E.append(d)
        return d

    def text(self, id, x, y, s, fs=18, color=INK, container=None, w=None, align="center", font=BODY_FONT):
        lines = s.split("\n")
        tw = w or max(len(l) for l in lines) * fs * CW
        th = len(lines) * fs * 1.25
        return self.base("text", id, x, y, tw, th, strokeColor=color, text=s, originalText=s, fontSize=fs,
                         fontFamily=font, textAlign=align, verticalAlign="middle", containerId=container,
                         lineHeight=1.25, autoResize=True)

    def box(self, id, x, y, w, h, bg, s, fs=17, new=False, dashed=False):
        """A component. new=True: thick outline (added in the code-based model)."""
        r = self.base("rectangle", id, x, y, w, h, backgroundColor=bg, roundness={"type": 3},
                      strokeWidth=4 if new else 2, strokeStyle="dashed" if dashed else "solid")
        lines = s.split("\n")
        tw = min(max(len(l) for l in lines) * fs * CW, w - 16)
        th = len(lines) * fs * 1.25
        t = self.text(id + "_t", x + (w - tw) / 2, y + (h - th) / 2, s, fs, container=id, w=tw)
        r["boundElements"].append({"type": "text", "id": t["id"]})
        return r

    def lane(self, id, x, y, w, h, title, sub=None):
        self.base("rectangle", id, x, y, w, h, backgroundColor=LANE, strokeColor="#ced4da",
                  roundness={"type": 3}, strokeWidth=1)
        self.text(id + "_title", x + 24, y + 14, title, 28, color=INK, align="left", font=TITLE_FONT)
        if sub:
            self.text(id + "_sub", x + 26, y + 54, sub, 17, color=GREY, align="left")

    def note(self, id, x, y, s, fs=16, color=GREY, w=None):
        return self.text(id, x, y, s, fs, color=color, align="left", w=w)

    @staticmethod
    def anchor(el, side, off=0):
        x, y, w, h = el["x"], el["y"], el["width"], el["height"]
        return {"top": (x + w / 2 + off, y), "bottom": (x + w / 2 + off, y + h),
                "left": (x, y + h / 2 + off), "right": (x + w, y + h / 2 + off)}[side]

    def arrow(self, id, a, b, s="right", e="left", via=(), label=None, so=0, eo=0, dashed=False, label_at=None):
        sx, sy = self.anchor(a, s, so)
        ex, ey = self.anchor(b, e, eo)
        pts = [[0, 0]] + [[px - sx, py - sy] for px, py in via] + [[ex - sx, ey - sy]]
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        ar = self.base("arrow", id, sx, sy, max(xs) - min(xs), max(ys) - min(ys), points=pts,
                       strokeColor=GREY, strokeStyle="dashed" if dashed else "solid",
                       startBinding={"elementId": a["id"], "focus": 0, "gap": 6},
                       endBinding={"elementId": b["id"], "focus": 0, "gap": 6},
                       startArrowhead=None, endArrowhead="arrow", lastCommittedPoint=None,
                       roundness=None, elbowed=False)
        a["boundElements"].append({"type": "arrow", "id": id})
        b["boundElements"].append({"type": "arrow", "id": id})
        if label and label_at:                     # free text just above the given point (Excalidraw would
            lines = label.split("\n")             # otherwise put a bound label at the middle of the path)
            tw = max(len(l) for l in lines) * 15 * CW
            self.text(id + "_l", label_at[0] - tw / 2, label_at[1] - 24, label, 15, color=GREY, w=tw)
        elif label:
            segs = list(zip(pts, pts[1:]))
            p, q = max(segs, key=lambda pq: abs(pq[1][0] - pq[0][0]) + abs(pq[1][1] - pq[0][1]))
            mx, my = sx + (p[0] + q[0]) / 2, sy + (p[1] + q[1]) / 2
            lines = label.split("\n")
            tw, th = max(len(l) for l in lines) * 15 * CW, len(lines) * 15 * 1.25
            t = self.text(id + "_l", mx - tw / 2, my - th / 2, label, 15, color=GREY, container=id, w=tw)
            ar["boundElements"].append({"type": "text", "id": t["id"]})
        return ar

    def legend(self, x, y, show_new=True):
        items = [(DATA, "Data", False), (STEP, "Processing step", False), (MODEL, "Learned model", False),
                 (OUT, "What the user sees", False), (CHECK, "Evaluation / check", True)]
        self.text("lg_title", x, y, "Legend", 22, font=TITLE_FONT, align="left")
        for i, (c, label, dashed) in enumerate(items):
            yy = y + 40 + i * 40
            self.base("rectangle", f"lg_{i}", x, yy, 46, 28, backgroundColor=c, roundness={"type": 3},
                      strokeStyle="dashed" if dashed else "solid")
            self.text(f"lg_{i}_t", x + 60, yy + 3, label, 18, align="left")
        if show_new:
            yy = y + 40 + len(items) * 40
            self.base("rectangle", "lg_new", x, yy, 46, 28, backgroundColor="#ffffff", roundness={"type": 3},
                      strokeWidth=4)
            self.text("lg_new_t", x + 60, yy + 3, "Thick outline = new in the\ncode-based model", 18, align="left")

    def save(self, path):
        json.dump({"type": "excalidraw", "version": 2, "source": "https://excalidraw.com", "elements": self.E,
                   "appState": {"viewBackgroundColor": "#ffffff", "gridSize": None}, "files": {}},
                  open(path, "w"), indent=1)
        print(f"{path}: {len(self.E)} elements")


# ============================================================================ shared top lane
def labels_lane(d, y, X0, W, new_model):
    d.lane("L1", X0, y, W, 330, "1  Labels: which security tools did projects adopt, and when?",
           "From real workflow histories. A label is taken at the commit just before the first security action.")
    bx = d.box("mk", X0 + 40, y + 110, 300, 110, DATA,
               "GitHub Marketplace\n~3,100 security actions\n(steps 1-5)")
    cat = d.box("cat", X0 + 420, y + 110, 340, 110, MODEL,
                "Action categoriser (12-14)\nTF-IDF + SetFit on READMEs\n-> 8 security categories")
    wh = d.box("wh", X0 + 40, y + 240 - 10, 300, 80, DATA,
               "Workflow histories: Cardoen et al. (6)\n+ dependents via code search (9-11)", fs=15)
    ev = d.box("ev", X0 + 420, y + 240 - 10, 340, 80, STEP,
               "Adoption events: first commit\nthat added each security action", fs=16)
    lab = d.box("lab", X0 + 860, y + 150, 360, 130, DATA,
                "Labels per repository\nadopted a security action? (yes/no)\n+ which of the 8 categories\n"
                + ("e.g. SAST, dependency scanning,\ncontainer scanning, secret scanning ..." if new_model else
                   "e.g. SAST, dependency scanning ..."), fs=16)
    catalog = d.box("catalog", X0 + 1320, y + 110, 330, 110, DATA,
                    "Action catalogue\nevery action with its categories,\nstars, verified creator")
    d.arrow("a_mk_cat", bx, cat)
    d.arrow("a_wh_ev", wh, ev)
    d.arrow("a_ev_lab", ev, lab, via=[(X0 + 810, y + 270), (X0 + 810, y + 250)], eo=35)
    d.arrow("a_cat_lab", cat, lab, via=[(X0 + 810, y + 165), (X0 + 810, y + 180)], eo=-35)
    d.arrow("a_cat_catalog", cat, catalog, s="top", e="top", via=[(X0 + 590, y + 90), (X0 + 1485, y + 90)])
    return lab, catalog


# ============================================================================ diagram 1: current system
def current():
    d = D(11)
    X0, W = 0, 2080
    d.text("title", X0, -170, "Security GitHub Actions recommender: code-based model", 44, font=TITLE_FONT,
           align="left")
    d.note("subtitle", X0 + 2, -105,
           "Reads a repository's code, predicts which kinds of security tooling it needs, explains why, and "
           "suggests concrete GitHub Actions.\nRead the numbered lanes top to bottom; numbers in brackets are the "
           "pipeline steps (scripts) in src/.", 20)
    d.legend(X0 + 2160, 0)

    lab, catalog = labels_lane(d, 0, X0, W, True)

    # ---------------------------------------------------------------- lane 2: reading the code
    y = 380
    d.lane("L2", X0, y, W, 360, "2  Reading the code as it was just before adoption",
           "Same kind of snapshot for adopters and non-adopters (2,782 repositories). Nothing from after the "
           "snapshot is used.")
    r1, r2 = y + 100, y + 255
    snap = d.box("snap", X0 + 40, r1, 300, 130, STEP,
                 "Pick the snapshot (22, 24)\nparent of the adoption\ncommit; skip repos with\nnothing to secure",
                 fs=16, new=True)
    fetch = d.box("fetch", X0 + 400, r1, 300, 130, STEP,
                  "Fetch the code with git (22)\nlabel every file: source,\ntest, Dockerfile, workflow,\n"
                  "IaC, manifest, lockfile", fs=16, new=True)
    scan = d.box("scan", X0 + 760, r1, 390, 130, STEP,
                 "Six security scanners (25)\nSemgrep (code), osv-scanner (deps),\nzizmor (workflows), Gitleaks "
                 "(secrets),\nHadolint (Dockerfiles), Checkov (IaC)\nonly advisories known at that date",
                 fs=15, new=True)
    find = d.box("find", X0 + 1210, r1 + 15, 350, 100, DATA,
                 "Findings per file\ntool, rule, severity, file:line", new=True)
    tab = d.box("tab", X0 + 1640, r1 + 10, 400, 110, DATA,
                "Repo table (28)\nfile counts, languages, size,\nscanner counts per tool", fs=16, new=True)
    emb = d.box("emb", X0 + 760, r2, 390, 85, STEP,
                "Embed files (27): up to 256 files,\nCodeT5+ encoder, one vector per file", fs=16, new=True)
    vec = d.box("vec", X0 + 1210, r2, 350, 85, DATA,
                "One input per file: vector + kind,\nlanguage, size + its findings", fs=15, new=True)
    d.arrow("a_snap_fetch", snap, fetch)
    d.arrow("a_fetch_scan", fetch, scan)
    d.arrow("a_fetch_emb", fetch, emb, s="bottom", e="left", via=[(X0 + 550, r2 + 42)])
    d.arrow("a_scan_find", scan, find)
    d.arrow("a_find_tab", find, tab, label="counts")
    d.arrow("a_find_vec", find, vec, s="bottom", e="top")
    d.arrow("a_emb_vec", emb, vec)

    # ---------------------------------------------------------------- lane 3: the model
    y = 790
    d.lane("L3", X0, y, W, 500, "3  Model: a transformer that reads the files of a repository (29)",
           "One token per file plus two summary tokens. Attention lets every file look at every other file, then "
           "the [REPO] token makes the prediction.")
    ty = y + 115
    t_repo = d.box("t_repo", X0 + 40, ty, 170, 90, MODEL, "[REPO]\nsummary token", fs=16, new=True)
    d.note("t_note", X0 + 250, ty + 12,
           "Each file is one token. The order of\nfiles does not matter; at most 256\nfiles per repository.", 16)
    d.base("rectangle", "t_box", X0 + 830, ty - 12, 880, 114, backgroundColor="transparent",
           strokeColor="#868e96", strokeStyle="dashed", roundness={"type": 3}, strokeWidth=1)
    t_f1 = d.box("t_f1", X0 + 845, ty, 250, 90, DATA, "file 1\nvector, kind, language,\nsize, findings",
                 fs=15, new=True)
    t_f2 = d.box("t_f2", X0 + 1110, ty, 250, 90, DATA, "file 2\nvector, kind, language,\nsize, findings",
                 fs=15, new=True)
    d.text("t_dots", X0 + 1373, ty + 28, "...", 30, color=GREY)
    t_fn = d.box("t_fn", X0 + 1445, ty, 250, 90, DATA, "file n\nvector, kind, language,\nsize, findings",
                 fs=15, new=True)
    t_tab = d.box("t_tab", X0 + 1760, ty, 280, 90, DATA, "[TAB]\nthe repo table", fs=16, new=True)
    att = d.box("att", X0 + 40, y + 255, 2000, 65, MODEL,
                "2 self-attention layers (4 heads, 128 dimensions): files and the repo table exchange information",
                fs=18, new=True)
    by = y + 360
    base_ = d.box("base", X0 + 40, by, 520, 110, CHECK,
                  "Compared with (28): popularity (same list for everyone),\nscanner rules, gradient-boosted "
                  "trees on the\nrepo table and on averaged file vectors", fs=15, dashed=True)
    final = d.box("final", X0 + 1010, by, 320, 110, STEP,
                  "Final models (32)\ntrained on all 2,782\nsnapshots, 3 averaged", fs=16, new=True)
    outb = d.box("outb", X0 + 1430, by - 5, 420, 120, MODEL,
                 "9 outputs from [REPO]\nadopts any security action? + 8 categories\n(calibrated probabilities)",
                 fs=16, new=True)
    for i, t in enumerate([t_repo, t_f1, t_f2, t_fn, t_tab]):
        d.arrow(f"a_tok{i}", t, att, s="bottom", e="top", eo=t["x"] + t["width"] / 2 - (att["x"] + att["width"] / 2))
    d.arrow("a_att_out", att, outb, s="bottom", e="top", so=outb["x"] + outb["width"] / 2 - 1040)
    d.arrow("a_out_final", outb, final, s="left", e="right")
    d.arrow("a_vec_tok", vec, t_f2, s="bottom", e="top", via=[(X0 + 1385, y - 25), (X0 + 1235, y - 25)])
    d.arrow("a_tab_ttab", tab, t_tab, s="bottom", e="top", so=60)
    d.arrow("a_lab_out", lab, outb, s="right", e="right",
            via=[(X0 + 1270, 215), (X0 + 1270, 262), (X0 + 2060, 262), (X0 + 2060, by + 55)],
            label="labels = what it learns to predict", dashed=True, label_at=(X0 + 1665, 262))

    # ---------------------------------------------------------------- lane 4: recommending
    y = 1340
    d.lane("L4", X0, y, W, 400, "4  Recommending for a repository today (33)",
           "Same steps as in training, so the model sees the same kind of input (checked on 20 repositories: "
           "identical). The code is deleted afterwards.")
    u = d.box("u", X0 + 40, y + 110, 220, 110, OUT, "User enters\nowner/repo\n(public, no token)", fs=16)
    p1 = d.box("p1", X0 + 320, y + 110, 280, 110, STEP,
               "Fetch latest code, six\nscanners (today's\nadvisories), embed files", fs=16, new=True)
    p2 = d.box("p2", X0 + 660, y + 110, 240, 110, MODEL, "Final transformer\n-> probability per\ncategory",
               fs=16, new=True)
    p3 = d.box("p3", X0 + 960, y + 110, 290, 110, STEP,
               "Skip categories already\ncovered (actions in workflows,\nDependabot, Renovate)", fs=15)
    p4 = d.box("p4", X0 + 1310, y + 95, 340, 140, STEP,
               "Explain each recommendation\n- which scanner / structure numbers\n- which kinds of files\n"
               "- findings with file:line\n- similar repos that adopted it", fs=15, new=True)
    p5 = d.box("p5", X0 + 1710, y + 110, 330, 110, STEP,
               "Pick actions from the catalogue\ntrust ranking: verified, well\nknown, fits the language", fs=15)
    ia = d.box("ia", X0 + 960, y + 270, 290, 100, STEP,
               "+ IaC scanning by a rule\n(repo has Terraform,\nKubernetes, Helm ...)", fs=15)
    o = d.box("o", X0 + 1310, y + 275, 730, 95, OUT,
              "Top 3 categories, each with reasons, findings, similar repos and 3 actions\n"
              "Terminal tool (recommend_code.py) and Streamlit app, 'Code model' tab", fs=17)
    d.arrow("a_u_p1", u, p1)
    d.arrow("a_p1_p2", p1, p2)
    d.arrow("a_p2_p3", p2, p3)
    d.arrow("a_p3_p4", p3, p4)
    d.arrow("a_p4_p5", p4, p5)
    d.arrow("a_p5_o", p5, o, s="bottom", e="top", so=0, eo=p5["x"] + p5["width"] / 2 - (o["x"] + o["width"] / 2))
    d.arrow("a_ia_o", ia, o)
    d.arrow("a_final_p2", final, p2, s="bottom", e="top", via=[(X0 + 1170, y - 25), (X0 + 780, y - 25)],
            label="saved models")
    d.arrow("a_catalog_p5", catalog, p5, s="right", e="right",
            via=[(X0 + 2110, 165), (X0 + 2110, y + 165)], label="catalogue", dashed=True)

    # ---------------------------------------------------------------- lane 5: checks
    y = 1790
    d.lane("L5", X0, y, W, 250, "5  How we check that it works",
           "Every result in the paper comes from repositories the model did not see during training.")
    checks = [
        ("c1", "Cross-validation (28, 29)\nowner-grouped folds + newest 20%\nAUC, MRR, hit@3 vs baselines"),
        ("c2", "Ablations (29)\ncode only -> + file findings\n-> + repo table"),
        ("c3", "Attention check (31)\nremove files / groups and\nscore again: is attention\nfaithful?"),
        ("c4", "Live = training (33)\nrebuild 20 snapshots live:\nidentical features + scores"),
        ("c5", "Human judgments (34)\n2 raters, blind: is the top 3\nuseful? ours vs popularity"),
    ]
    for i, (cid, txt) in enumerate(checks):
        d.box(cid, X0 + 40 + i * 403, y + 100, 375, 125, CHECK, txt, fs=16, dashed=True,
              new=cid in ("c2", "c3", "c4", "c5"))
    d.save(sys.argv[1] + "/system_overview.excalidraw")


# ============================================================================ diagram 2: before (GBM)
def before():
    d = D(23)
    X0, W = 0, 2080
    d.text("title", X0, -170, "Original recommender: metadata model (gradient boosting)", 44, font=TITLE_FONT,
           align="left")
    d.note("subtitle", X0 + 2, -105,
           "Before the code-based redesign. Describes a repository with about 58 facts from the GitHub API, "
           "not its code,\nand ranks security categories with one gradient-boosted tree model per category. "
           "Numbers in brackets are pipeline steps in src/.", 20)
    d.legend(X0 + 2160, 0, show_new=False)

    lab, catalog = labels_lane(d, 0, X0, W, False)

    # ---------------------------------------------------------------- lane 2: features
    y = 380
    d.lane("L2", X0, y, W, 330, "2  Describing each repository with GitHub metadata (8, 10)",
           "Taken at the commit just before the first security action; repositories that never adopted one are "
           "described as they are today.")
    cut = d.box("cut", X0 + 40, y + 110, 300, 120, STEP,
                "Cutoff commit (6, 10)\njust before the first\nsecurity action", fs=16)
    api = d.box("api", X0 + 420, y + 110, 300, 120, STEP,
                "GitHub API (8)\nneeds a token;\nfile list, workflows,\nrepo statistics", fs=16)
    feats = d.box("feats", X0 + 800, y + 95, 480, 150, DATA,
                  "About 58 repository facts\nlanguages, stars, contributors, age\nhas Dockerfile / lockfile / "
                  "Terraform\nworkflow triggers, uses secrets,\npublishes packages or releases", fs=16)
    need = d.box("need", X0 + 1360, y + 110, 360, 120, STEP,
                 "Need scores (17)\nrule-based evidence per category\n(scanners only on a small sample)",
                 fs=15)
    d.arrow("a_cut_api", cut, api)
    d.arrow("a_api_feats", api, feats)
    d.arrow("a_feats_need", feats, need)

    # ---------------------------------------------------------------- lane 3: model
    y = 760
    d.lane("L3", X0, y, W, 330, "3  Model: gradient-boosted trees, one per category (15, 18)",
           "Trained on Cardoen repositories plus dependents found by code search; owner-grouped train/test split.")
    base_ = d.box("base", X0 + 40, y + 110, 440, 150, CHECK,
                  "Compared with (15, 18)\npopularity: same list for everyone\nkNN: 'repos like yours use X'\n"
                  "logistic regression", fs=16, dashed=True)
    gbm = d.box("gbm", X0 + 960, y + 110, 460, 150, MODEL,
                "Gradient-boosted trees (18)\none classifier per category\ninput: the 58 repository facts\n"
                "output: how likely the repo\nadopts that category", fs=16)
    cal = d.box("cal", X0 + 1500, y + 125, 360, 120, MODEL,
                "Isotonic calibration\n-> a probability per category\n(0.3 = about 30% chance)", fs=16)
    d.arrow("a_gbm_cal", gbm, cal)
    d.arrow("a_feats_gbm", feats, gbm, s="bottom", e="top", via=[(X0 + 1040, y - 25), (X0 + 1110, y - 25)],
            eo=-80)
    d.arrow("a_lab_gbm", lab, gbm, s="right", e="top",
            via=[(X0 + 1270, 215), (X0 + 1270, 262), (X0 + 2060, 262), (X0 + 2060, y + 75), (X0 + 1310, y + 75)],
            eo=120, label="labels = what it learns to predict", dashed=True, label_at=(X0 + 1665, 262))

    # ---------------------------------------------------------------- lane 4: recommending
    y = 1140
    d.lane("L4", X0, y, W, 380, "4  Recommending for a repository (7, web app)", None)
    u = d.box("u", X0 + 40, y + 90, 220, 110, OUT, "User enters\nowner/repo\n+ GitHub token", fs=16)
    p1 = d.box("p1", X0 + 320, y + 90, 260, 110, STEP, "Fetch the 58 facts\nvia the GitHub API", fs=16)
    p2 = d.box("p2", X0 + 640, y + 90, 260, 110, MODEL, "Trees + calibration\n-> probability per\ncategory",
               fs=16)
    p3 = d.box("p3", X0 + 960, y + 90, 290, 110, STEP,
               "Skip categories already\ncovered (actions in workflows,\nDependabot, Renovate)", fs=15)
    p4 = d.box("p4", X0 + 1310, y + 90, 330, 110, STEP,
               "Explain with SHAP (19)\nthe facts that pushed this\ncategory's score up", fs=15)
    p5 = d.box("p5", X0 + 1700, y + 90, 340, 110, STEP,
               "Pick actions from the catalogue\ntrust ranking: verified, well\nknown, fits the language", fs=15)
    o = d.box("o", X0 + 960, y + 250, 1080, 100, OUT,
              "Top 5 categories, each with SHAP reasons and 3 actions\nTerminal demo (recommend_metadata.py)  and  "
              "Streamlit app: 'Recommend' and 'Backtest' tabs", fs=17)
    d.arrow("a_u_p1", u, p1)
    d.arrow("a_p1_p2", p1, p2)
    d.arrow("a_p2_p3", p2, p3)
    d.arrow("a_p3_p4", p3, p4)
    d.arrow("a_p4_p5", p4, p5)
    d.arrow("a_p5_o", p5, o, s="bottom", e="top", eo=p5["x"] + p5["width"] / 2 - (o["x"] + o["width"] / 2))
    d.arrow("a_cal_p2", cal, p2, s="bottom", e="top", via=[(X0 + 1680, y - 25), (X0 + 770, y - 25)],
            label="saved model")
    d.arrow("a_catalog_p5", catalog, p5, s="right", e="right",
            via=[(X0 + 2110, 165), (X0 + 2110, y + 145)], label="catalogue", dashed=True)

    # ---------------------------------------------------------------- lane 5: analyses + limitation
    y = 1570
    d.lane("L5", X0, y, W, 250, "5  How it was checked", None)
    checks = [
        ("c1", "Held-out test repositories (15, 18)\nprecision / recall@k, MRR,\nper-category AUC vs baselines"),
        ("c2", "Categoriser evaluation (13, 14)\nhand-labelled actions, two raters\nagreement (kappa), F1"),
        ("c3", "RQ3 adoption regression (21)\nwhich repository facts go with\nadopting security actions"),
    ]
    for i, (cid, s) in enumerate(checks):
        d.box(cid, X0 + 40 + i * 440, y + 80, 410, 130, CHECK, s, fs=16, dashed=True)
    lim = d.box("lim", X0 + 1380, y + 70, 660, 150, "#ffe3e3",
                "Why we redesigned it\n- it never reads the code, only facts about the repo\n"
                "- explanations are about metadata (e.g. 'many contributors')\n"
                "- needs a GitHub token for every lookup", fs=16)
    d.save(sys.argv[1] + "/system_before_gbm.excalidraw")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.argv.append(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))
    current()
    before()
