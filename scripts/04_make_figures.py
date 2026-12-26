#!/usr/bin/env python3
"""Generate the four study figures and export their underlying values.

Plot styling follows https://github.com/ChenLiu-1996/figures4papers.

Inputs (read-only): outputs/phase1_kg_sparql.json, outputs/phase2_network.json, outputs/phase2_semantic_gap.json,
outputs/tables/phase2_repo_metrics.csv. The only statistics computed here are Wilson 95% intervals for the plotted
self-approval proportions; every plotted value is written to outputs/figure_data.json.

Outputs: paper/figures/fig1_overview.pdf (fig1_schema_alt.pdf: previous class diagram, unused), fig2_loophole_concentration.pdf, fig3_triadic_profile.pdf,
         fig4_semantic_gap.pdf (+ .png previews)
Run from the repository root with python scripts/04_make_figures.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import haorg_common as C  # noqa: E402

FIG = C.ROOT / "paper" / "figures"
PALETTE = {"blue_main": "#0F4D92", "blue_secondary": "#3775BA", "green_1": "#DDF3DE", "green_2": "#AADCA9",
           "green_3": "#8BCF8B", "red_1": "#F6CFCB", "red_2": "#E9A6A1", "red_strong": "#B64342",
           "neutral": "#CFCECE", "highlight": "#FFD700", "teal": "#42949E", "violet": "#9A4D8E",
           "grey_dark": "#4D4D4D", "grey_mid": "#767676"}
HUMAN_AUTHORED = ["Agent_A", "Agent_B", "Cursor"]   # author of record = delegating human
BOT_AUTHORED = ["Copilot", "Devin", "Google_Jules"]          # author of record = the agent's bot account
AGENT_ORDER = HUMAN_AUTHORED + BOT_AUTHORED
FIGDATA: dict = {}


def apply_publication_style(font_size: int = 16, axes_linewidth: float = 2.0) -> None:
    from matplotlib import font_manager
    for f in sorted(Path("/usr/share/fonts/truetype/liberation").glob("LiberationSans-*.ttf")):  # Arial-metric clone
        font_manager.fontManager.addfont(str(f))
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "font.size": font_size, "axes.titlesize": font_size, "axes.labelsize": font_size,
        "xtick.labelsize": font_size - 2, "ytick.labelsize": font_size - 2, "legend.fontsize": font_size - 2,
        "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": axes_linewidth,
        "xtick.major.width": axes_linewidth * 0.75, "ytick.major.width": axes_linewidth * 0.75,
        "legend.frameon": False, "svg.fonttype": "none", "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.dpi": 300, "figure.dpi": 100,
    })


def finalize_figure(fig, name: str, pad: float = 1.0, tight: bool = True) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    if tight:
        fig.tight_layout(pad=pad)
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.03, facecolor="white")
    plt.close(fig)


def wilson(p: float, n: int, z: float = 1.959964) -> tuple[float, float]:
    if not n:
        return (np.nan, np.nan)
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def load(name: str) -> dict:
    return json.loads((C.OUT / name).read_text())


# ------------------------------------------------------------------------------------------------ Fig. 1
def _box(ax, x, y, title, sub, fc, ec, w=15.0, h=6.4, tc="black", lw=2.0, fs=13.0, sfs=10.5):
    """Rounded box with a bold title and an optional (multi-line) grey subtitle; offsets in points, so the text
    block is vertically centred regardless of the axes' data scale."""
    from matplotlib.transforms import offset_copy
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.0,rounding_size=1.0",
                                fc=fc, ec=ec, lw=lw, zorder=3))
    n = sub.count("\n") + 1 if sub else 0
    block = fs * 1.2 + n * sfs * 1.18
    t_dy = block / 2 - fs * 0.6
    ax.text(x, y, title, ha="center", va="center", fontsize=fs, fontweight="bold", color=tc, zorder=4,
            transform=offset_copy(ax.transData, fig=ax.figure, y=t_dy, units="points"))
    if sub:
        ax.text(x, y, sub, ha="center", va="center", fontsize=sfs, color=PALETTE["grey_dark"], zorder=4, linespacing=1.1,
                transform=offset_copy(ax.transData, fig=ax.figure, y=-block / 2 + n * sfs * 0.59, units="points"))
    return (x, y, w, h)


def _edge(ax, a, b, label="", color="black", ls="-", lw=1.8, rad=0.0, fs=11.5, lpos=0.5, loff=(0, 0), lcolor=None):
    """Arrow from box a to box b, clipped at the box borders; label at fraction lpos along the segment."""
    (x0, y0, w0, h0), (x1, y1, w1, h1) = a, b

    def clip(x, y, w, h, dx, dy):
        tx = (w / 2) / abs(dx) if dx else np.inf
        ty = (h / 2) / abs(dy) if dy else np.inf
        t = min(tx, ty)
        return x + dx * t, y + dy * t
    dx, dy = x1 - x0, y1 - y0
    sx, sy = clip(x0, y0, w0 + 0.6, h0 + 0.6, dx, dy)
    ex, ey = clip(x1, y1, w1 + 0.6, h1 + 0.6, -dx, -dy)
    ax.add_patch(FancyArrowPatch((sx, sy), (ex, ey), arrowstyle="-|>", mutation_scale=16, lw=lw, color=color,
                                 ls=ls, connectionstyle=f"arc3,rad={rad}", zorder=2, shrinkA=0, shrinkB=0))
    if label:
        mx, my = sx + (ex - sx) * lpos + loff[0], sy + (ey - sy) * lpos + loff[1]
        ax.text(mx, my, label, ha="center", va="center", fontsize=fs, color=lcolor or color, zorder=5,
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.95))


def fig1_schema_alt(k: dict) -> None:
    """Previous Fig. 1 (full class diagram); kept as an alternate, not used by main.tex."""
    ex = k.get("example_hidden_self_approval") or {}
    tr = [[s_, {"http://www.w3.org/1999/02/22-rdf-syntax-ns#type": "rdf:type"}.get(p_, p_), o_] for s_, p_, o_ in ex["triples"]]
    pr = ex["artifact"]
    dlg = next(s_ for s_, p_, o_ in tr if p_ == "rdf:type" and o_ == "haorg:DelegationAct")
    human = next(o_ for s_, p_, o_ in tr if s_ == dlg and p_.endswith("wasAssociatedWith"))
    reviews = sorted({s_ for s_, p_, o_ in tr if p_ == "haorg:reviewsArtifact" and o_ == pr})
    rev_by = {s_: o_ for s_, p_, o_ in tr if p_ == "haorg:reviewedBy"}
    gen = {s_: o_ for s_, p_, o_ in tr if p_.endswith("generated")}
    verdict = {s_: o_ for s_, p_, o_ in tr if p_ == "haorg:hasVerdict"}
    integ = next(s_ for s_, p_, o_ in tr if p_ == "haorg:decidesOn" and o_ == pr and s_.startswith("d:integration/"))
    appr = [r for r in reviews if verdict.get(gen.get(r)) == "haorg:APPROVED" and rev_by.get(r) == human]
    assert appr and next(o_ for s_, p_, o_ in tr if s_ == integ and p_ == "haorg:decidedBy") == human
    others = sorted({rev_by[r] for r in reviews} - {human})
    FIGDATA["fig1"] = {"artifact": pr, "org": ex["org"], "agent_family": ex["agent_family"], "delegation": dlg,
                       "human": human, "approving_reviews": appr, "all_reviews": reviews, "other_reviewers": others,
                       "integration": integ, "n_candidates": ex["n_candidates"],
                       "query": "outputs/sparql/example_hidden_self_approval.rq"}
    P = PALETTE
    hum = dict(fc="#E3ECF7", ec=P["blue_main"])
    cod = dict(fc="#F1E4EF", ec=P["violet"])
    rva = dict(fc="#DDEFF1", ec=P["teal"])
    act = dict(fc=P["green_1"], ec="#4F9A4F")
    ent = dict(fc="#F2F2F2", ec=P["grey_mid"])
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(14.6, 6.9), gridspec_kw={"height_ratios": [4.6, 2.3], "hspace": 0.03})
    ax.set_xlim(0, 100); ax.set_ylim(0.3, 44.0); ax.axis("off")
    sq = r"$\sqsubseteq$"
    W, H1, H2 = 18.0, 6.6, 7.8
    XA, XB, XC, XD = 9.2, 36.4, 63.6, 90.8
    # --- (a) schema: planar layout -- delegation triangle on top, review row below, posts on the right
    H = _box(ax, XA, 21, "HumanActor", f"{sq} prov:Person", w=W, h=H1, **hum)
    D = _box(ax, XB, 35.5, "DelegationAct", f"{sq} prov:Activity", w=W, h=H1, **act)
    CA = _box(ax, XB, 21, "CodingAgent", f"{sq} AutonomousAgent\n{sq} prov:SoftwareAgent", w=W, h=H2, **cod)
    A = _box(ax, XC, 21, "AgenticArtifact", f"{sq} prov:Entity, sioc:Item", w=W, h=H1, **ent)
    RA = _box(ax, XA, 5, "ReviewAgent", f"{sq} AutonomousAgent\n{sq} prov:SoftwareAgent", w=W, h=H2, **rva)
    R = _box(ax, XB, 5, "ReviewAct", f"{sq} prov:Activity", w=W, h=H1, **act)
    G = _box(ax, XC, 5, "GovernanceDecision", f"{sq} sioc:Post, prov:Entity", w=W, h=H1, **ent)
    V = _box(ax, XD, 5, "Verdict", "{APPROVED, MERGED,\nCHANGES_REQUESTED, \u2026}", w=W, h=H2, sfs=10, **ent)
    F = _box(ax, XC, 35.5, "SemanticFeedback", f"{sq} sioc:Post", w=W, h=H1, **ent)
    K = _box(ax, XD, 35.5, "KnowledgeType", f"{sq} skos:Concept (5 types)", w=W, h=H1, **ent)
    O = _box(ax, XD, 21, "HybridOrganization", f"{sq} prov:Organization,\nsioc:Space, sioc:Community", w=W, h=H2, **ent)
    _edge(ax, D, H, "prov:wasAssociatedWith", lpos=0.5, loff=(-3.0, 1.3))
    _edge(ax, D, CA, "delegatesTo", lpos=0.5, loff=(0, 0))
    _edge(ax, CA, H, "prov:actedOnBehalfOf", color=P["violet"], lpos=0.5, loff=(0, 1.9), fs=10.5)
    _edge(ax, A, D, "hasDelegation", lpos=0.5, loff=(2.6, 1.2))
    _edge(ax, A, CA, "authoredByAgent", lpos=0.5, loff=(0, 1.9))
    _edge(ax, R, H, "reviewedBy", lpos=0.5, loff=(-2.4, -0.7))
    _edge(ax, R, RA, "reviewedBy", lpos=0.5, loff=(0, 1.9))
    _edge(ax, R, A, "reviewsArtifact", lpos=0.5, loff=(3.0, -0.7))
    _edge(ax, R, G, "prov:generated", lpos=0.5, loff=(0, 1.9))
    _edge(ax, G, A, "decidesOn", lpos=0.5, loff=(0, 0))
    _edge(ax, G, V, "hasVerdict", lpos=0.5, loff=(0, 1.9))
    _edge(ax, F, A, "feedbackOn", lpos=0.5, loff=(0, 0))
    _edge(ax, F, K, "groundedInKnowledgeType", lpos=0.5, loff=(0, 4.6), fs=10.5)
    _edge(ax, A, O, "belongsToOrg", lpos=0.5, loff=(0, 1.9))
    ax.text(0.6, 37.2, r"delegatedBy $\equiv$ hasDelegation $\circ$" + "\nprov:wasAssociatedWith (property chain)",
            ha="left", va="center", fontsize=11, color=P["grey_dark"], style="italic")
    ax.text(0.2, 43.2, "(a) HA-ORG schema: the Human\u2013CodingAgent\u2013ReviewAgent triad over PROV-O, SIOC and SKOS",
            ha="left", va="center", fontsize=14, fontweight="bold")

    # --- (b) instance strip: one real hidden self-approval from the KG slice
    bx.set_xlim(0, 100); bx.set_ylim(-0.6, 22.5); bx.axis("off")
    short = lambda s_: s_.split("/")[-1]
    hid = short(human)[:8] + "\u2026"
    fam = C.AGENT_LABEL.get(ex["agent_family"], ex["agent_family"])
    bx.text(0.2, 21.6, f"(b) KG instance: delegator approval ({ex['n_candidates']} such merged PRs in the 20-repository slice)",
            ha="left", va="center", fontsize=14, fontweight="bold")
    IP = _box(bx, 10.2, 9.5, f"pr/{short(pr)}", f"AgenticArtifact, {fam} PR\n{ex['org']}", w=19, h=9.4, fs=12.5, sfs=11, **ent)
    ID = _box(bx, 49, 16.8, f"delegation/{short(dlg)}", "", w=31, h=4.4, fs=12.5, **act)
    IR = _box(bx, 49, 9.5, f"review/{short(appr[0])}  \u2192  APPROVED", "", w=31, h=4.4, fs=12.5, **act)
    II = _box(bx, 49, 2.2, f"integration/{short(integ)}  \u2192  MERGED", "", w=31, h=4.4, fs=12.5, **ent)
    IH = _box(bx, 88.5, 9.5, f"{hid} (HumanActor)", "delegator = sole human\napprover = merger", w=21, h=9.4, fs=12.5, sfs=11,
              fc=P["red_1"], ec=P["red_strong"], lw=3.0, tc=P["red_strong"])
    _edge(bx, IP, ID, "hasDelegation", fs=11, lpos=0.62, loff=(0, 0.6))
    _edge(bx, IR, IP, "reviewsArtifact", fs=11, lpos=0.5, loff=(0, -1.25))
    _edge(bx, II, IP, "decidesOn", fs=11, lpos=0.38, loff=(0, -0.6))
    for src, lab in [(ID, "prov:wasAssociatedWith"), (IR, "reviewedBy"), (II, "decidedBy")]:
        _edge(bx, src, IH, lab, color=P["red_strong"], fs=11, lpos={id(ID): 0.4, id(IR): 0.5, id(II): 0.4}[id(src)],
              loff={id(ID): (0, 1.3), id(IR): (0, 1.2), id(II): (0, -1.3)}[id(src)], lw=2.4)
    finalize_figure(fig, "fig1_schema_alt", pad=0.2)


def _stage(ax, x0, x1, y0, y1, title, fc="#F7F7F7", ec=None, fs=15.0):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0.0,rounding_size=1.2",
                                fc=fc, ec=ec or PALETTE["grey_mid"], lw=1.6, zorder=1))
    ax.text((x0 + x1) / 2, y1 - 1.8, title, ha="center", va="center", fontsize=fs, fontweight="bold", zorder=4)


def _lines(ax, x, y, rows, fs=14.0, step=2.05):
    """rows: list of (text, style) with style in {"", "b", "i", "r"} (bold, italic grey, red italic)."""
    for i, (t, st) in enumerate(rows):
        kw = dict(fontweight="bold") if st == "b" else dict(style="italic", color=PALETTE["grey_dark"]) if st == "i" \
            else dict(style="italic", color=PALETTE["red_strong"]) if st == "r" else {}
        ax.text(x, y - i * step, t, ha="center", va="center", fontsize=fs, zorder=4, **kw)


def fig1(k: dict, n: dict) -> None:
    """Fig. 1: (a) method overview with the HA-ORG core; (b) one real hidden self-approval path from the KG slice."""
    ex = k["example_hidden_self_approval"]
    tr = [[s_, {"http://www.w3.org/1999/02/22-rdf-syntax-ns#type": "rdf:type"}.get(p_, p_), o_] for s_, p_, o_ in ex["triples"]]
    has = lambda s_, p_, o_=None: any(a == s_ and b.endswith(p_) and (o_ is None or c == o_) for a, b, c in tr)
    pr = ex["artifact"]
    dlg = next(s_ for s_, p_, o_ in tr if p_ == "rdf:type" and o_ == "haorg:DelegationAct")
    human = next(o_ for s_, p_, o_ in tr if s_ == dlg and p_.endswith("wasAssociatedWith"))
    agent = next(o_ for s_, p_, o_ in tr if s_ == dlg and p_ == "haorg:delegatesTo")
    gen = {s_: o_ for s_, p_, o_ in tr if p_.endswith("generated")}
    verdict = {s_: o_ for s_, p_, o_ in tr if p_ == "haorg:hasVerdict"}
    reviews = sorted({s_ for s_, p_, o_ in tr if p_ == "haorg:reviewsArtifact" and o_ == pr})
    appr = [r for r in reviews if has(r, "haorg:reviewedBy", human) and verdict.get(gen.get(r)) == "haorg:APPROVED"]
    integ = next(s_ for s_, p_, o_ in tr if p_ == "haorg:decidesOn" and o_ == pr and s_.startswith("d:integration/"))
    # every edge drawn in (b) must be a triple of the returned path
    assert appr and has(integ, "haorg:decidedBy", human) and verdict[integ] == "haorg:MERGED"
    assert has(pr, "haorg:authoredByAgent", agent) and has(pr, "haorg:hasDelegation", dlg) and has(pr, "haorg:delegatedBy", human)
    others = sorted({o_ for s_, p_, o_ in tr if p_ == "haorg:reviewedBy" and s_ in reviews} - {human})
    nums = {"prs": n["filters"]["prs_kept"], "repos": n["filters"]["repos_kept"], "agents": len(n["filters"]["prs_kept_by_agent"]),
            "templated_accounts": n["templated_accounts"]["accounts"], "kg_triples": k["kg_stats"]["triples"],
            "kg_repos": len(k["slice"]["repos"]), "cqs": len(k["competency_questions"])}
    FIGDATA["fig1"] = {"artifact": pr, "org": ex["org"], "agent_family": ex["agent_family"], "delegation": dlg,
                       "coding_agent": agent, "human": human, "approving_reviews": appr, "all_reviews": reviews,
                       "other_reviewers": others, "integration": integ, "n_candidates": ex["n_candidates"],
                       "panel_a_numbers": nums, "query": "outputs/sparql/example_hidden_self_approval.rq"}
    P = PALETTE
    hum = dict(fc="#E3ECF7", ec=P["blue_main"])
    cod = dict(fc="#F1E4EF", ec=P["violet"])
    rva = dict(fc="#DDEFF1", ec=P["teal"])
    act = dict(fc=P["green_1"], ec="#4F9A4F")
    ent = dict(fc="#F2F2F2", ec=P["grey_mid"])
    red = dict(fc=P["red_1"], ec=P["red_strong"], tc=P["red_strong"], lw=2.6)
    green_t = "#2F7A2F"
    # printed at \textwidth (7.16 in) from an 11.4 in canvas: font size 12 prints at about 7.5 pt
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(11.4, 5.45), gridspec_kw={"height_ratios": [30.5, 29.0]})
    fig.subplots_adjust(left=0.003, right=0.997, top=0.997, bottom=0.003, hspace=0.035)
    ax.set_xlim(0, 100); ax.set_ylim(0, 30.5); ax.axis("off")
    c = lambda v: f"{v:,}"
    ax.text(0.2, 29.5, "(a) Method: from platform accounts to delegation provenance", ha="left", va="center",
            fontsize=13.5, fontweight="bold")
    # 1 -- platform records
    _stage(ax, 0.3, 15.8, 0.4, 27.4, "Platform records", fs=12.5)
    _lines(ax, 8.05, 22.0, [("AIDev v5 (pinned)", ""), (f"{c(nums['prs'])} PRs", "b"), (f"{c(nums['repos'])} repos", ""),
                            (f"{nums['agents']} coding agents", ""), ("reviews, comments,", ""), ("timeline events", ""),
                            ("", ""), ("actors = accounts:", "r"), ("no delegator,", "r"), ("no role", "r")], fs=12, step=2.2)
    # 2 -- provenance recovery
    _stage(ax, 17.6, 36.0, 0.4, 27.4, "Provenance recovery", fs=12.5)
    _lines(ax, 26.8, 22.0, [("delegator rules R1–R4", "b"), ("(author, timeline,", "i"), ("PR-body patterns)", "i"),
                            ("", ""), ("actor roles: human,", ""), ("coding agent, review", ""), ("agent, bot, protocol", ""),
                            ("", ""), (f"{nums['templated_accounts']} templated", ""), ("accounts → protocol", "")], fs=12, step=2.2)
    # 3 -- HA-ORG core (edges abbreviate the reified acts)
    _stage(ax, 37.8, 75.4, 0.4, 27.4, "HA-ORG semantic model", fs=12.5)
    cx = 56.6
    ax.text(cx, 23.3, r"core terms extend PROV-O, SIOC and SKOS", ha="center", va="center", fontsize=11.5,
            style="italic", color=P["grey_dark"], zorder=4)
    bw, bh = 13.6, 3.3
    H = _box(ax, cx, 18.6, "HumanActor", "", w=bw, h=bh, fs=12, **hum)
    CA = _box(ax, cx - 10.6, 11.6, "CodingAgent", "", w=bw, h=bh, fs=12, **cod)
    RA = _box(ax, cx + 10.6, 11.6, "ReviewAgent", "", w=bw, h=bh, fs=12, **rva)
    A = _box(ax, cx, 4.6, "AgenticArtifact", "", w=bw, h=bh, fs=12, **ent)
    _edge(ax, H, CA, "DelegationAct", color=green_t, fs=11, lpos=0.5, loff=(0, 0))
    ax.add_patch(FancyArrowPatch((cx - 15.4, 13.4), (cx - 6.95, 19.0), arrowstyle="-|>", mutation_scale=13, lw=1.6,
                                 color=P["violet"], connectionstyle="arc3,rad=-0.42", zorder=2, shrinkA=0, shrinkB=0))
    ax.text(cx - 15.2, 20.0, "prov:actedOn-\nBehalfOf", ha="center", va="center", fontsize=11, color=P["violet"], zorder=5,
            linespacing=1.0)
    _edge(ax, A, CA, "authoredByAgent", fs=11, lpos=0.5, loff=(-5.4, -1.0))
    _edge(ax, H, A, "ReviewAct,\nmerge", color=green_t, fs=11, lpos=0.5, loff=(0, 0))
    _edge(ax, RA, A, "ReviewAct", color=green_t, fs=11, lpos=0.5, loff=(4.4, -1.0))
    ax.text(cx, 1.55, "+ SemanticFeedback → 5 SKOS KnowledgeTypes", ha="center", va="center", fontsize=11, zorder=4)
    # 4 -- research questions
    rq = [("RQ1 Semantic provenance", f"KG slice: {nums['kg_repos']} repos,", f"{c(nums['kg_triples'])} triples, {nums['cqs']} CQs"),
          ("RQ2 Governance structure", "review networks, SoD,", "clusters (full dataset)"),
          ("RQ3 Semantic grounding gap", "knowledge types vs.", "rejection (full dataset)")]
    for i, (t, l1, l2) in enumerate(rq):
        y1 = 27.4 - i * 9.0
        ax.add_patch(FancyBboxPatch((77.2, y1 - 8.0), 22.5, 8.0, boxstyle="round,pad=0.0,rounding_size=1.0",
                                    fc="#E3ECF7", ec=P["blue_main"], lw=1.6, zorder=1))
        _lines(ax, 88.45, y1 - 1.75, [(t, "b"), (l1, ""), (l2, "")], fs=11.5, step=2.2)
        ax.add_patch(FancyArrowPatch((75.5, y1 - 4.0), (77.1, y1 - 4.0), arrowstyle="-|>", mutation_scale=14, lw=1.8,
                                     color="black", zorder=2, shrinkA=0, shrinkB=0))
    for x0, x1 in ((15.9, 17.5), (36.1, 37.7)):
        ax.add_patch(FancyArrowPatch((x0, 13.9), (x1, 13.9), arrowstyle="-|>", mutation_scale=14, lw=1.8,
                                     color="black", zorder=2, shrinkA=0, shrinkB=0))

    # (b) -- the KG path; every arrow is one asserted triple (dashed = the materialised property chain)
    bx.set_xlim(0, 100); bx.set_ylim(-4.6, 24.4); bx.axis("off")
    short = lambda s_: s_.split("/")[-1]
    bx.text(0.2, 23.5, f"(b) KG path returned by Listing 2: delegator approval (1 of {ex['n_candidates']} merged PRs in "
            f"the {nums['kg_repos']}-repository slice)", ha="left", va="center", fontsize=13.5, fontweight="bold")
    IH = _box(bx, 7.4, 11.0, short(human)[:8] + "…", "HumanActor\n(delegator,\napprover, merger)",
              w=14.0, h=10.4, fs=12, sfs=11.5, **red)
    xa, wa = 42.0, 21.5
    ID = _box(bx, xa, 18.2, f"delegation/{short(dlg)}", "DelegationAct", w=wa, h=4.6, fs=12, sfs=11.5, **act)
    IR = _box(bx, xa, 11.0, f"review/{short(appr[0])}", "ReviewAct, verdict APPROVED", w=wa, h=4.6, fs=12, sfs=11.5, **act)
    II = _box(bx, xa, 3.8, f"integration/{short(integ)}", "IntegrationDecision, MERGED", w=wa, h=4.6, fs=12, sfs=11.5, **ent)
    xr, wr = 75.4, 19.4
    IB = _box(bx, xr, 18.2, f"agent/coding/{short(agent)}", "CodingAgent (bot account)", w=wr, h=4.6, fs=12, sfs=11.5, **cod)
    IP = _box(bx, xr, 7.4, f"pr/{short(pr)}", f"AgenticArtifact\n{ex['org']}", w=wr, h=6.4, fs=12, sfs=11.5, **ent)
    for src, lab, xo, yo in [(ID, "prov:wasAssociatedWith", -0.5, 1.15), (IR, "reviewedBy", 0, 0.95), (II, "decidedBy", 0, -1.0)]:
        _edge(bx, src, IH, lab, color=P["red_strong"], fs=11, lw=2.0, lpos=0.5, loff=(xo, yo))
    _edge(bx, ID, IB, "delegatesTo", fs=11, lpos=0.5, loff=(0, 1.0))
    _edge(bx, IP, IB, "authoredByAgent", fs=11, lpos=0.5, loff=(0, 0))
    _edge(bx, IP, ID, "hasDelegation", fs=11, lpos=0.45, loff=(1.2, 1.0))
    _edge(bx, IR, IP, "reviewsArtifact", fs=11, lpos=0.5, loff=(0, -1.0))
    _edge(bx, II, IP, "decidesOn", fs=11, lpos=0.5, loff=(0, -1.0))
    bx.add_patch(FancyArrowPatch((73.0, 4.0), (6.0, 5.6), arrowstyle="-|>", mutation_scale=14, lw=1.7, ls=(0, (4, 2.5)),
                                 color=P["red_strong"], connectionstyle="arc3,rad=-0.14", zorder=2, shrinkA=0, shrinkB=0))
    bx.text(42.0, -3.1, r"delegatedBy (materialized property chain: hasDelegation $\circ$ prov:wasAssociatedWith)",
            ha="center", va="center", fontsize=11, color=P["red_strong"], zorder=5,
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none"))
    _lines(bx, 92.9, 15.0, [("author of record", "r"), ("= agent bot", "r"), ("approval credit", "r"),
                            ("under policy", "r"), ("unknown", "r")], fs=11, step=2.0)
    finalize_figure(fig, "fig1_overview", tight=False)

# ------------------------------------------------------------------------------------------------ Fig. 2
def fig2(n: dict) -> None:
    tri = n["triad"]["by_agent"]
    cov = n["delegator_coverage"]
    rm = pd.read_csv(C.OUT / "tables" / "phase2_repo_metrics.csv")
    rh = rm[rm.n_human_reviewers.fillna(0) >= 1]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14.6, 4.3), gridspec_kw={"width_ratios": [1.15, 1]})
    vals, lo, hi, ns = [], [], [], []
    for a in AGENT_ORDER:
        p_, n_ = tri[a]["delegator_self_approval_share"], tri[a]["human_approvals_on_resolved_prs"]
        l_, h_ = wilson(p_, n_)
        vals.append(p_); lo.append(max(0.0, p_ - l_)); hi.append(max(0.0, h_ - p_)); ns.append(n_)
    x = np.arange(len(AGENT_ORDER))
    col = [PALETTE["neutral"]] * 3 + [PALETTE["red_strong"]] * 3
    a1.bar(x, np.array(vals) * 100, color=col, edgecolor="black", lw=1.5, width=0.66,
           yerr=[np.array(lo) * 100, np.array(hi) * 100], capsize=5, error_kw={"lw": 1.6})
    for i, v in enumerate(vals):
        a1.text(x[i], v * 100 + 4.5, f"{v * 100:.0f}%" if v >= 0.005 else ("0%" if not v else f"{v * 100:.3f}%"), ha="center", fontsize=14,
                fontweight="bold")
    a1.set_xticks(x, [f"{C.AGENT_LABEL[a]}\ncov. {cov[a]['kept'] * 100:.0f}%" for a in AGENT_ORDER], fontsize=13)
    a1.set_ylim(0, 100); a1.set_ylabel("Human approvals cast by\nthe delegator (%)")
    a1.axvline(2.5, color=PALETTE["grey_mid"], lw=1.4, ls=(0, (4, 3)))
    a1.text(1.0, 80, "author of record = human\n(GitHub blocks self-approval)", ha="center", fontsize=12.5,
            color=PALETTE["grey_dark"])
    a1.text(4.0, 88, "author of record = agent bot", ha="center", fontsize=12.5, color=PALETTE["red_strong"])
    a1.set_title("(a) Recorded approvals by delegators", loc="left", fontweight="bold")
    FIGDATA["fig2a"] = {a: {"share": v, "n_approvals": n_, "wilson95": [v - l_, v + h_], "coverage_kept": cov[a]["kept"]}
                        for a, v, l_, h_, n_ in zip(AGENT_ORDER, vals, lo, hi, ns)}

    top1 = rh.top1_share.to_numpy()
    single = (rh.n_human_reviewers == 1).to_numpy()
    bins = np.linspace(0, 1, 11)
    multi = top1[~single]
    cnt = pd.cut(pd.Series(multi), bins=bins, right=True, include_lowest=True).value_counts(sort=False).to_numpy()  # (a, b]: 0.5 ties stay left
    share = cnt / len(top1) * 100
    centers = (bins[:-1] + bins[1:]) / 2
    a2.bar(centers, share, width=0.095, color=[PALETTE["blue_secondary"] if c < 0.5 else PALETTE["red_2"] for c in centers],
           edgecolor="black", lw=1.2)
    s_share = single.mean() * 100
    a2.bar([1.1], [s_share], width=0.095, color=PALETTE["red_strong"], edgecolor="black", lw=1.2, hatch="//")
    a2.set_xticks([0, 0.25, 0.5, 0.75, 1.0, 1.1], ["0", ".25", ".5", ".75", "1", "  single"], fontsize=13)
    a2.axvline(0.5, color=PALETTE["grey_dark"], lw=1.4, ls=(0, (4, 3)))
    rl = n["repo_level"]
    a2.text(0.03, max(share.max(), s_share) * 0.97,
            f"top reviewer > 50% of load:\n{rl['repos_top1_gt50_frac'] * 100:.1f}% of {rl['repos_with_human_review']:,} repos\n"
            f"single reviewer: {rl['repos_single_human_reviewer_frac'] * 100:.1f}%",
            ha="left", va="top", fontsize=12.5)
    a2.set_xlabel("Top-1 reviewer share of human review acts (per repository)")
    a2.set_ylabel("Repositories (%)")
    a2.set_title("(b) Review concentration", loc="left", fontweight="bold")
    FIGDATA["fig2b"] = {"repos": int(len(top1)), "bins": bins.tolist(), "multi_reviewer_share_pct": share.tolist(),
                        "single_reviewer_pct": float(s_share),
                        "check_top1_gt50_pct": float((top1 > 0.5).mean() * 100)}
    finalize_figure(fig, "fig2_loophole_concentration")


# ------------------------------------------------------------------------------------------------ Fig. 3
def fig3(n: dict) -> None:
    tri = n["triad"]["by_agent"]
    rc = n["role_clustering"]
    names = C.cluster_names(rc)
    order = AGENT_ORDER[::-1]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14.6, 4.2), gridspec_kw={"width_ratios": [1, 1.05]}, sharey=True)
    y = np.arange(len(order))
    no_h = np.array([tri[a]["unreviewed_merge_rate"] for a in order])
    ai = np.array([tri[a]["ai_only_merge_rate"] for a in order])
    groups = [("Neither", no_h-ai, PALETTE["red_strong"], ""),
              ("AI only", ai, PALETTE["teal"], "//"),
              ("Human (with or without AI)", 1-no_h, PALETTE["blue_main"], "")]
    left = np.zeros(len(order))
    FIGDATA["fig3a"] = {}
    for name, share, color, hatch in groups:
        assert min(share) >= 0
        FIGDATA["fig3a"][name] = dict(zip(order,share.tolist()))
        a1.barh(y, 100*share, left=left, height=.62, color=color, edgecolor="black", hatch=hatch, label=name)
        for i, w in enumerate(100*share):
            a1.text(left[i]+w/2,i,f"{w:.0f}",ha="center",va="center",fontsize=11,
                    color="black" if hatch else "white",bbox=dict(facecolor="white",alpha=.8,edgecolor="none",pad=.3) if hatch else None)
        left += 100*share
    assert np.allclose(left,100)
    a1.set_yticks(y, [C.AGENT_LABEL[a] for a in order])
    a1.set_xlim(0, 100)
    a1.set_xlabel("Share of merged PRs (%)")
    a1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, fontsize=12, handlelength=1.3, columnspacing=0.9)
    a1.set_title("(a) Review coverage of merged PRs", loc="left", fontweight="bold")

    cols = {"Autopilot": PALETTE["red_strong"], "AI-gated": PALETTE["teal"], "Stalled": PALETTE["neutral"],
            "Deliberated": PALETTE["violet"], "Supervised": PALETTE["blue_main"]}
    hatch = {"Autopilot": "", "AI-gated": "//", "Stalled": "..", "Deliberated": "\\\\", "Supervised": ""}
    dist = rc["agent_distribution_pairs"]
    left = np.zeros(len(order))
    seq = ["Autopilot", "AI-gated", "Stalled", "Deliberated", "Supervised"]
    inv = {v: k for k, v in names.items()}
    FIGDATA["fig3b"] = {"cluster_names": names, "silhouette": rc["silhouette_by_k"][str(rc["k_selected"])]
                        if str(rc["k_selected"]) in rc["silhouette_by_k"] else rc["silhouette_by_k"].get(rc["k_selected"])}
    for nm in seq:
        if nm not in inv:
            continue
        v = np.array([dist[a].get(str(inv[nm]), dist[a].get(inv[nm], 0.0)) for a in order]) * 100
        v /= np.array([sum(dist[a].values()) for a in order])
        a2.barh(y, v, left=left, height=0.62, color=cols[nm], edgecolor="black", lw=1.0, hatch=hatch[nm], label=nm)
        boxed = bool(hatch[nm])   # hatched/dotted bars: white semi-transparent box behind the label, black text
        for i, (l_, w_) in enumerate(zip(left, v)):
            if w_ >= 9:
                a2.text(l_ + w_ / 2, y[i], f"{w_:.0f}", ha="center", va="center", fontsize=12,
                        color="black" if boxed or nm not in ("Autopilot", "Supervised") else "white",
                        bbox=dict(facecolor="white", alpha=0.75, edgecolor="none", pad=0.6) if boxed else None)
        left += v
        FIGDATA["fig3b"][nm] = dict(zip(order, (v / 100).tolist()))
    assert np.allclose(left,100)
    a2.set_xlim(0, 100); a2.set_xlabel("Share of repository-agent pairs (%)")
    a2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=5, fontsize=12, handlelength=1.3, columnspacing=0.9)
    a2.set_title("(b) Exploratory working-style clusters", loc="left", fontweight="bold")
    finalize_figure(fig, "fig3_triadic_profile")


# ------------------------------------------------------------------------------------------------ Fig. 4
def fig4(s: dict) -> None:
    dist = s["distribution"]
    KT = C.KT
    short = {"ARCH": "Architecture", "CONV": "Conventions", "CORR": "Correctness", "SEC": "Security", "TEST": "Testing"}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14.6, 4.2), gridspec_kw={"width_ratios": [1.15, 1]})
    ser = [("human_non_delegator", "Independent human reviewers", PALETTE["blue_main"], ""),
           ("human_delegator", "Delegating human", PALETTE["blue_secondary"], "//"),
           ("review_agent", "AI review agents", PALETTE["teal"], "")]
    x = np.arange(len(KT))
    w = 0.26
    FIGDATA["fig4a"] = {}
    for j, (k, lab, c, hat) in enumerate(ser):
        v = np.array([dist[k]["fractional_share"][t] for t in KT]) * 100
        a1.bar(x + (j - 1) * w, v, width=w, color=c, edgecolor="black", lw=1.2, hatch=hat, label=lab)
        FIGDATA["fig4a"][k] = dict(zip(KT, (v / 100).tolist()))
    a1.set_xticks(x, [short[t] for t in KT])
    a1.set_ylabel("Share of labelled feedback (%)")
    a1.legend(loc="upper left", fontsize=12.5, handlelength=1.4)
    a1.set_title("(a) Knowledge types in pre-decision feedback", loc="left", fontweight="bold")

    mods = [("non_delegator_feedback_only", "Independent reviewers (primary)", PALETTE["blue_main"], "o", 0.17),
            ("main", "All human feedback (robustness)", PALETTE["grey_mid"], "s", -0.17)]
    yy = np.arange(len(KT))[::-1]
    FIGDATA["fig4b"] = {}
    for k, lab, c, mk, off in mods:
        co = s["rejection_models"][k]["coef"]
        orr = np.array([co[f"h_{t}"]["or"] for t in KT])
        lo_ = np.array([co[f"h_{t}"]["ci_low"] for t in KT])
        hi_ = np.array([co[f"h_{t}"]["ci_high"] for t in KT])
        a2.errorbar(orr, yy + off, xerr=[orr - lo_, hi_ - orr], fmt=mk, color=c, ms=9, lw=2.2, capsize=4,
                    label=f"{lab}, n={s['rejection_models'][k]['n']:,}")
        FIGDATA["fig4b"][k] = {t: {"or": float(o), "ci": [float(l_), float(h_)]} for t, o, l_, h_ in zip(KT, orr, lo_, hi_)}
    a2.axvline(1.0, color="black", lw=1.4, ls=(0, (4, 3)))
    a2.set_xscale("log")
    a2.set_xticks([0.5, 0.75, 1, 1.5, 2], ["0.5", "0.75", "1", "1.5", "2"])
    a2.minorticks_off()
    a2.set_xlim(0.45, 2.2)
    a2.set_yticks(yy, [short[t] for t in KT])
    a2.set_xlabel("Odds ratio of rejection (95% CI, log scale)")
    a2.text(0.47, 4.62, "← acceptance", fontsize=12, color=PALETTE["grey_dark"], ha="left")
    a2.text(2.15, 4.62, "rejection →", fontsize=12, color=PALETTE["grey_dark"], ha="right")
    a2.set_ylim(-0.6, 4.95)
    a2.legend(loc="lower right", fontsize=11.5, handlelength=1.2, borderaxespad=0.1)
    a2.set_title("(b) Feedback type vs. PR rejection", loc="left", fontweight="bold")
    finalize_figure(fig, "fig4_semantic_gap")


def main() -> int:
    apply_publication_style()
    k, n, s = load("phase1_kg_sparql.json"), load("phase2_network.json"), load("phase2_semantic_gap.json")
    fig1_schema_alt(k); fig1(k, n); fig2(n); fig3(n); fig4(s)
    C.dump_json(FIGDATA, C.OUT / "figure_data.json")
    for f in sorted(FIG.glob("fig*.pdf")):
        print(f"{f.name:40s} {f.stat().st_size / 1024:7.1f} KB")
    print("cluster names:", FIGDATA["fig3b"]["cluster_names"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
