"""Shared, deterministic building blocks for the SCSN-AI 2027 pipeline.

Contents
--------
* paths and table readers (pinned AIDev v5 parquet files in ``data/hf``)
* account rules: bot detection and the act-level *role* of every review, inline
  comment and conversation comment: ``human`` | ``coding_agent`` | ``review_agent``
  | ``automation`` | ``unknown`` (the Human - CodingAgent - ReviewAgent triad)
* human-delegator resolution per agent family (rules R1-R4)
* cached derived tables in ``data/derived`` (acts, per-PR features)
* the organisational-knowledge lexicon used to label feedback (RQ3, CQ5)

Scripts import this with ``sys.path.insert(0, <scripts dir>)`` because they run
under ``python -I``, which does not put the script directory on ``sys.path``.
"""
from __future__ import annotations

import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "hf"
DER = ROOT / "data" / "derived"
OUT = ROOT / "outputs"
DERIVED_VERSION = "march31_aliases"

def source_families():
    """Match the two public aliases to the pinned snapshot before cohort filtering."""
    counts = pd.read_parquet(RAW / "pull_request.parquet", columns=["agent"]).agent.value_counts()
    a = counts[counts == 172597].index.item()
    b = counts[counts == 62731].index.item()
    return a, b

SOURCE_A, SOURCE_B = source_families()
SOURCE_LABELS = {SOURCE_A: "Agent_A", SOURCE_B: "Agent_B"}
TOOL_A = SOURCE_A.split("_")[0].lower()
TOOL_B = SOURCE_B.split("_")[-1]

def connector_login():
    users = pd.read_parquet(RAW / "pr_reviews.parquet", columns=["user"]).user.dropna().unique()
    matches = [u for u in users if u.lower().endswith("-" + TOOL_B.lower() + "-connector[bot]")]
    if len(matches) != 1:
        raise ValueError("Expected one review connector in the pinned release")
    return matches[0]


AGENTS = ["Agent_A", "Copilot", "Agent_B", "Cursor", "Devin", "Google_Jules"]
AGENT_LABEL = {"Agent_A": "Agent A", "Copilot": "Copilot", "Agent_B": "Agent B",
               "Cursor": "Cursor", "Devin": "Devin", "Google_Jules": "Jules"}
LOGIN_RE = r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})"
BOT_NAME_RE = re.compile(r"\[bot\]$|[-_]bot$", re.I)

# Agent-operated accounts (Phase 0 top author / reviewer lists).
AGENT_ACCOUNTS = {
    "Copilot": ["Copilot", "copilot-swe-agent[bot]", "copilot-pull-request-reviewer[bot]"],
    "Devin": ["devin-ai-integration[bot]"],
    "Google_Jules": ["google-labs-jules[bot]"],
    "Agent_A": [TOOL_A + "[bot]"],
    "Cursor": ["cursor[bot]"],
    "Agent_B": [connector_login(), TOOL_B],
}
# Role rules for agent-operated accounts (verified in Phase 1 probe):
#  copilot-swe-agent[bot]: 100% of its reviews are on Copilot PRs, all COMMENTED -> coding-agent replies.
#  copilot-pull-request-reviewer[bot]: reviews PRs of every family -> review agent.
#  DUAL accounts are the coding agent when they act on a PR they authored, else a review agent
CODING_ONLY = {"copilot-swe-agent[bot]"}
REVIEW_ONLY = {"copilot-pull-request-reviewer[bot]"}
DUAL = {account for family, accounts in AGENT_ACCOUNTS.items()
        if family != "Copilot" for account in accounts}
# LLM-based PR review products among the 45 bot accounts that carry 98.9% of bot review volume.
AI_REVIEW_CORE = {
    "coderabbitai[bot]", "gemini-code-assist[bot]", "greptile-apps[bot]", "cubic-dev-ai[bot]",
    "sourcery-ai[bot]", "ellipsis-dev[bot]", "qodo-code-review[bot]", "qodo-merge-pro[bot]",
    "graphite-app[bot]", "baz-reviewer[bot]", "augmentcode[bot]", "bito-code-review[bot]",
    "entelligence-ai-pr-reviews[bot]", "macroscopeapp[bot]", "propel-code-bot[bot]", "kilo-code-bot[bot]",
}
# Probably LLM-based, product not verified: used only in a sensitivity variant.
AI_REVIEW_PROBABLE = {
    "meroreviewer[bot]", "codespect-io[bot]", "gitar-bot[bot]", "blar-app[bot]", "charliecreates[bot]",
    "tembo[bot]", "pullfrog[bot]", "laminar-coding-agent[bot]", "nansen-pr-reviewer[bot]",
    "promptfoo-scanner[bot]", "mondoo-code-review[bot]", "ouroboros-agent[bot]", "sentry[bot]",
}
ALL_AGENT_ACCOUNTS = {a for v in AGENT_ACCOUNTS.values() for a in v}


def read(table: str, columns=None, filters=None) -> pd.DataFrame:
    clock = {"pr_comments":"created_at", "pr_review_comments":"created_at",
             "pr_reviews":"submitted_at", "pull_request":"created_at", "pr_timeline":"created_at"}.get(table)
    cols = list(dict.fromkeys([*columns, clock])) if clock and columns else columns
    df = pd.read_parquet(RAW / f"{table}.parquet", columns=cols, filters=filters)
    if table == "pull_request" and "agent" in df:
        df["agent"] = df.agent.replace(SOURCE_LABELS)
    if clock:
        end = pd.Timestamp("2026-04-01", tz="UTC")
        dates = to_ts(df[clock])
        keep = dates.lt(end)
        if table == "pr_timeline":
            # Commit events lack dates. Retain positions only up to the first known late event.
            late = dates.ge(end).groupby(df.pr_id, sort=False).cummax()
            keep |= df.event.eq("committed") & df.created_at.isna() & ~late
        df = df.loc[keep].reset_index(drop=True)
        if table == "pull_request":
            for col in ("closed_at","merged_at"):
                if col in df:
                    df.loc[to_ts(df[col]).ge(end), col] = None
            if {"state","closed_at"} <= set(df):
                df.loc[df.closed_at.isna(), "state"] = "open"
    return df[columns] if columns else df


def pseudonym(login: str) -> str:
    """Stable pseudonym for a human login (KG URIs / reported examples)."""
    return "h_" + hashlib.sha256(("haorg:" + login).encode()).hexdigest()[:12]


def to_ts(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, format="ISO8601", utc=True, errors="coerce")


def _keys(o):
    """Recursively convert dict keys to JSON-safe python scalars (numpy ints/floats, tuples)."""
    if isinstance(o, dict):
        out = {}
        for k, v in o.items():
            if isinstance(k, np.integer):
                k = int(k)
            elif isinstance(k, np.floating):
                k = float(k)
            elif not isinstance(k, (str, int, float, bool)) and k is not None:
                k = str(k)
            out[k] = _keys(v)
        return out
    if isinstance(o, (list, tuple)):
        return [_keys(v) for v in o]
    return o


def dump_json(obj, path: Path):
    """Write JSON atomically (temp file + rename) so a failed dump never leaves a truncated file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(_keys(obj), f, indent=1, default=_json_default, ensure_ascii=False)
    tmp.replace(path)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (pd.Timestamp,)):
        return o.isoformat()
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    return str(o)


# ---------------------------------------------------------------- accounts
@lru_cache(maxsize=1)
def typed_bots() -> frozenset:
    s = set()
    for t, cols in [("pr_reviews", ["user", "user_type"]), ("pr_comments", ["user", "user_type"]),
                    ("pr_review_comments", ["user", "user_type"])]:
        d = read(t, cols)
        s |= set(d.loc[d.user_type == "Bot", "user"].dropna())
    return frozenset(s)


def is_bot(s: pd.Series) -> pd.Series:
    s = s.fillna("")
    return s.isin(typed_bots()) | s.isin(ALL_AGENT_ACCOUNTS) | s.str.contains(BOT_NAME_RE)


def assign_role(user: pd.Series, user_type: pd.Series | None, pr_author: pd.Series,
                parent_user: pd.Series | None = None, ai_set: set = AI_REVIEW_CORE) -> np.ndarray:
    """Act-level role: human / coding_agent / review_agent / automation / unknown."""
    u = user.fillna("")
    bot = is_bot(u)
    if user_type is not None:
        bot = bot | (user_type.fillna("") == "Bot")
    role = np.where(bot, "automation", "human").astype(object)
    role[(u.isin(ai_set)).to_numpy()] = "review_agent"
    role[(u.isin(REVIEW_ONLY)).to_numpy()] = "review_agent"
    dual = u.isin(DUAL).to_numpy()
    own = (u.to_numpy() == pr_author.fillna("").to_numpy())
    role[dual & own] = "coding_agent"
    role[dual & ~own] = "review_agent"
    role[(u.isin(CODING_ONLY)).to_numpy()] = "coding_agent"
    cop = (u == "Copilot").to_numpy()
    if parent_user is not None:
        p = parent_user.fillna("").to_numpy()
        role[cop & (p == "copilot-pull-request-reviewer[bot]")] = "review_agent"
        role[cop & (p == "copilot-swe-agent[bot]")] = "coding_agent"
        rest = cop & ~np.isin(p, ["copilot-pull-request-reviewer[bot]", "copilot-swe-agent[bot]"])
    else:
        rest = cop
    role[rest & own] = "coding_agent"
    role[rest & ~own] = "review_agent"
    role[(user.isna()).to_numpy()] = "unknown"
    return role


# ---------------------------------------------------------------- delegators
def resolve_delegators(pr: pd.DataFrame, tl: pd.DataFrame, rv: pd.DataFrame, cm: pd.DataFrame):
    """Return (delegator, method, has_requested_by_line) Series aligned to ``pr.index``.

    pr needs id, agent, user, body, repo_url; tl needs pr_id, event, actor;
    rv / cm need pr_id, user.
    """
    pr_repo = pr[["id", "repo_url"]].rename(columns={"id": "pr_id"})
    act = pd.concat([
        tl[["pr_id", "actor"]].rename(columns={"actor": "login"}),
        rv[["pr_id", "user"]].rename(columns={"user": "login"}),
        cm[["pr_id", "user"]].rename(columns={"user": "login"}),
    ]).dropna().merge(pr_repo, on="pr_id")[["repo_url", "login"]].drop_duplicates()
    act = act[~is_bot(act.login)]
    keys = act.repo_url + "\t" + act.login.str.lower()
    active_keys = set(keys)
    canon = dict(zip(keys, act.login))

    body = pr.body.fillna("")
    is_bot_author = is_bot(pr.user)
    deleg = pd.Series(pd.NA, index=pr.index, dtype="object")
    method = pd.Series("unresolved", index=pr.index, dtype="object")

    m = pr.agent.isin(["Agent_A", "Agent_B", "Cursor"]) & ~is_bot_author          # R1
    deleg[m] = pr.user[m]
    method[m] = "R1_pr_author"

    cws = tl[(tl.event == "copilot_work_started") & ~is_bot(tl.actor)].groupby("pr_id", sort=False).actor.first()
    m = pr.agent.eq("Copilot")                                                               # R2
    v = pr.id[m].map(cws).dropna()
    deleg[v.index] = v
    method[v.index] = "R2_copilot_work_started_actor"

    m = pr.agent.eq("Google_Jules")                                                          # R3
    v = body[m].str.extract(rf"started by @({LOGIN_RE})")[0].dropna()
    deleg[v.index] = v
    method[v.index] = "R3_jules_started_by"

    m = pr.agent.eq("Devin")                                                                 # R4
    line = body[m].str.extract(r"[Rr]equested by\W{0,6}\n?\s*([^\n]{0,120})")[0]
    at = line.str.extract(rf"(?<![\w.])@({LOGIN_RE})(?![\w-]*\.\w)")[0]
    bare = line.str.extract(rf"^\s*\**\s*({LOGIN_RE})\b(?!@)")[0]
    for idx in line.index:
        cand, how = at.get(idx), "R4a_devin_requested_by_at"
        if not isinstance(cand, str):
            cand, how = bare.get(idx), "R4b_devin_requested_by_bare_login_resolved"
        if isinstance(cand, str):
            key = pr.at[idx, "repo_url"] + "\t" + cand.lower()
            if how.startswith("R4a") or key in active_keys:
                deleg[idx] = canon.get(key, cand)
                method[idx] = how
    has_line = pd.Series(False, index=pr.index)
    has_line[line.index] = line.notna()
    return deleg, method, has_line, active_keys


# ---------------------------------------------------------------- derived tables
def _cache(name: str) -> Path:
    return DER / f"{name}_{DERIVED_VERSION}.parquet"


def build_derived(force: bool = False) -> dict[str, pd.DataFrame]:
    """Build (or load) acts_reviews, acts_inline, acts_conv and pr_table."""
    names = ["acts_reviews", "acts_inline", "acts_conv", "pr_table", "templated_accounts"]
    if not force and all(_cache(n).exists() for n in names):
        return {n: pd.read_parquet(_cache(n)) for n in names}
    DER.mkdir(parents=True, exist_ok=True)

    pr = read("pull_request", ["id", "number", "agent", "user", "body", "state", "created_at", "closed_at",
                               "merged_at", "repo_url", "html_url"])
    pr["body_len"] = pr.body.fillna("").str.len().astype("int64")
    tl = read("pr_timeline", ["pr_id", "event", "actor", "created_at", "commit_id"])
    rv = read("pr_reviews", ["id", "pr_id", "user", "user_type", "state", "submitted_at", "body"])
    cm = read("pr_comments", ["id", "pr_id", "user", "user_type", "created_at", "body"])
    rc = read("pr_review_comments", ["id", "pull_request_review_id", "user", "user_type", "body", "pull_request_url",
                                     "created_at", "in_reply_to_id", "original_commit_id", "commit_id", "path"])

    deleg, method, _, _ = resolve_delegators(pr, tl, rv, cm)
    pr["delegator"], pr["delegator_method"] = deleg, method
    author = pr.set_index("id").user
    agent_of = pr.set_index("id").agent

    # ---- timeline commit order (file order is chronological for 99.95% of PRs)
    is_c = (tl.event == "committed").to_numpy()
    tl["k_before"] = pd.Series(is_c.astype(np.int32)).groupby(tl.pr_id.to_numpy()).cumsum().to_numpy() - is_c
    n_commits_tl = tl[is_c].groupby("pr_id").size()
    cpos = tl[is_c][["pr_id", "commit_id", "k_before"]].drop_duplicates(["pr_id", "commit_id"])
    cpos = cpos.assign(k=cpos.k_before + 1)[["pr_id", "commit_id", "k"]].rename(columns={"commit_id": "original_commit_id"})

    def _fbr(df):  # nullable boolean: feedback on version k was followed by later commits
        f = (df.k < df.n_commits_tl).astype("boolean")
        f[df.k.isna() | df.n_commits_tl.isna()] = pd.NA
        return f

    # ---- reviews
    rv["pr_author"] = rv.pr_id.map(author)
    rv["role"] = assign_role(rv.user, rv.user_type, rv.pr_author)
    rv["agent"] = rv.pr_id.map(agent_of)

    # ---- inline review comments
    url2pr = pd.Series(pr.id.to_numpy(), index=(pr.repo_url + "/pulls/" + pr.number.astype(str)).to_numpy())
    rc["pr_id"] = rc.pull_request_url.map(url2pr)
    rc = rc[rc.pr_id.notna()].copy()
    rc["pr_id"] = rc.pr_id.astype("int64")
    rc["pr_author"] = rc.pr_id.map(author)
    parent = rc.pull_request_review_id.map(rv.set_index("id").user)
    rc["role"] = assign_role(rc.user, rc.user_type, rc.pr_author, parent_user=parent)
    rc["agent"] = rc.pr_id.map(agent_of)
    rc = rc.merge(cpos, on=["pr_id", "original_commit_id"], how="left")
    rc["n_commits_tl"] = rc.pr_id.map(n_commits_tl)
    rc["followed_by_revision"] = _fbr(rc)

    # ---- conversation comments (k = commits existing when the comment was posted)
    cm["pr_author"] = cm.pr_id.map(author)
    cm["role"] = assign_role(cm.user, cm.user_type, cm.pr_author)
    cm["agent"] = cm.pr_id.map(agent_of)
    ce = tl[tl.event == "commented"][["pr_id", "actor", "created_at", "k_before"]] \
        .drop_duplicates(["pr_id", "actor", "created_at"])
    cm = cm.merge(ce.rename(columns={"actor": "user", "k_before": "k"}), on=["pr_id", "user", "created_at"], how="left")
    cm["n_commits_tl"] = cm.pr_id.map(n_commits_tl)
    cm["followed_by_revision"] = _fbr(cm)

    # ---- protocol items: slash commands and templated human-typed accounts are not human feedback (v2)
    tmpl = _templated_accounts(rc, cm)
    tmpl.to_parquet(_cache("templated_accounts"), index=False)
    for df in (rc, cm):
        slash = df.body.fillna("").str.match(SLASH_RX) & df.role.isin(["human", "review_agent"])
        templ = (df.role == "human") & df.user.isin(set(tmpl.user))
        df.loc[slash | templ, "role"] = "protocol"

    # ---- per-PR table
    t = pr.drop(columns=["body"]).copy()
    t["outcome"] = np.where(t.merged_at.notna(), "merged", np.where(t.state == "closed", "rejected", "open"))
    t["commit_count"] = t.id.map(read("pr_commits", ["pr_id", "sha"]).groupby("pr_id").sha.nunique()).fillna(0).astype(int)
    t["has_linked_issue"] = t.id.isin(set(read("related_issue", ["pr_id"]).pr_id))
    repo = read("repository", ["url", "full_name", "stars", "language"]).set_index("url")
    t["repo"] = t.repo_url.map(repo.full_name)
    t["stars"] = t.repo_url.map(repo.stars)
    first_ev = lambda ev, how: tl[tl.event == ev].groupby("pr_id").actor.agg(how)
    t["merger"] = t.id.map(first_ev("merged", "first"))
    t["closer"] = t.id.map(first_ev("closed", "last"))
    t["n_commits_tl"] = t.id.map(n_commits_tl).fillna(0).astype(int)

    def cnt(df, mask, name):
        return df[mask].groupby("pr_id").size().rename(name)

    hr = rv.role == "human"
    feats = [
        cnt(rv, hr, "n_rev_human"), cnt(rv, rv.role == "review_agent", "n_rev_ai"),
        cnt(rv, rv.role == "coding_agent", "n_rev_coding"), cnt(rv, rv.role == "automation", "n_rev_auto"),
        cnt(rv, hr & (rv.state == "APPROVED"), "n_h_approved"),
        cnt(rv, hr & (rv.state == "CHANGES_REQUESTED"), "n_h_changes"),
        cnt(rv, (rv.role == "review_agent") & (rv.state == "APPROVED"), "n_ai_approved"),
        cnt(rv, (rv.role == "review_agent") & (rv.state == "CHANGES_REQUESTED"), "n_ai_changes"),
        cnt(rc, rc.role == "human", "n_inline_human"), cnt(rc, rc.role == "review_agent", "n_inline_ai"),
        cnt(cm, cm.role == "human", "n_conv_human"), cnt(cm, cm.role == "review_agent", "n_conv_ai"),
        rv[hr].groupby("pr_id").user.nunique().rename("n_human_reviewers"),
        rv[hr].groupby("pr_id").submitted_at.min().rename("first_human_review_at"),
    ]
    t = t.join(pd.concat(feats, axis=1), on="id")
    for c in [f.name for f in feats if f.name not in ("first_human_review_at",)]:
        t[c] = t[c].fillna(0).astype(int)

    # independent human review = a human review act by someone other than the delegator
    rvh = rv[hr][["pr_id", "user"]].copy()
    rvh["delegator"] = rvh.pr_id.map(t.set_index("id").delegator)
    rvh["indep"] = rvh.user != rvh.delegator
    t["has_indep_human_review"] = t.id.isin(set(rvh.loc[rvh.indep & rvh.delegator.notna(), "pr_id"]))

    # distinct humans who reviewed or commented, with / without the delegator
    hum = pd.concat([rv.loc[hr, ["pr_id", "user"]], rc.loc[rc.role == "human", ["pr_id", "user"]],
                     cm.loc[cm.role == "human", ["pr_id", "user"]]]).drop_duplicates()
    hum["delegator"] = hum.pr_id.map(t.set_index("id").delegator)
    t["n_humans"] = t.id.map(hum.groupby("pr_id").size()).fillna(0).astype(int)
    t["n_humans_nondelegator"] = t.id.map(hum[hum.user != hum.delegator].groupby("pr_id").size()).fillna(0).astype(int)

    # human-triggered revision rounds: distinct code versions k that got human feedback and were later revised
    fb = pd.concat([rc.loc[rc.role == "human", ["pr_id", "k", "followed_by_revision"]],
                    cm.loc[cm.role == "human", ["pr_id", "k", "followed_by_revision"]]])
    fb = fb[fb.followed_by_revision.fillna(False).astype(bool)]
    t["revision_rounds"] = t.id.map(fb.groupby("pr_id").k.nunique()).fillna(0).astype(int)

    cr, cl, mg, fh = to_ts(t.created_at), to_ts(t.closed_at), to_ts(t.merged_at), to_ts(t.first_human_review_at)
    t["ttm_h"] = (mg - cr).dt.total_seconds() / 3600
    t["ttc_h"] = (cl - cr).dt.total_seconds() / 3600
    t["ttfr_h"] = ((fh - cr).dt.total_seconds() / 3600).where(lambda x: x >= 0)
    t["is_bot_author"] = is_bot(t.user)
    mid = (t.merger == t.delegator).astype("boolean")
    mid[t.merger.isna() | t.delegator.isna()] = pd.NA
    t["merger_is_delegator"] = mid
    t["merger_role"] = np.where(t.merger.isna(), "none", np.where(is_bot(t.merger), "bot", "human"))

    keep_rv = ["id", "pr_id", "user", "state", "submitted_at", "role", "agent", "body"]
    keep_rc = ["id", "pr_id", "pull_request_review_id", "user", "role", "agent", "created_at", "in_reply_to_id",
               "path", "k", "n_commits_tl", "followed_by_revision", "body"]
    keep_cm = ["id", "pr_id", "user", "role", "agent", "created_at", "k", "n_commits_tl", "followed_by_revision", "body"]
    out = {"acts_reviews": rv[keep_rv], "acts_inline": rc[keep_rc], "acts_conv": cm[keep_cm], "pr_table": t}
    for n, df in out.items():
        df.to_parquet(_cache(n), index=False)
    return {n: pd.read_parquet(_cache(n)) for n in names}


# ---------------------------------------------------------------- knowledge-gap lexicon (RQ3 / CQ5)
KT = ["ARCH", "CONV", "CORR", "SEC", "TEST"]
KT_LABEL = {
    "ARCH": "Architecture & design constraints",
    "CONV": "Organizational norms & conventions",
    "CORR": "Functional correctness & edge cases",
    "SEC": "Security, privacy & dependency governance",
    "TEST": "Testing & verification / CI",
}
LEXICON = {
    "ARCH": [
        r"architect\w*", r"abstraction\w*", r"(public|stable|internal) api", r"api (contract|surface|design|boundar\w*)",
        r"breaking change\w*", r"backwards?[- ]compat\w*", r"module boundar\w*", r"separation of concerns",
        r"single responsibility", r"(tight|loose)ly coupled", r"coupling", r"decoupl\w*", r"design (decision|choice|pattern|issue|flaw)s?",
        r"refactor\w*", r"duplicat\w*", r"re-?use (the )?existing", r"existing (helper|util\w*|function|method|class|component|hook|implementation|abstraction)s?",
        r"should (live|be moved|belong)", r"move (this|it|these) (to|into)", r"belongs? (in|to) (the )?\w+ (layer|module|package|service|file)",
        r"over-?engineer\w*", r"over-?complicat\w*", r"unnecessar\w* complex\w*", r"simplif\w*", r"hard-?cod\w*",
        r"dependency injection", r"data model", r"circular (import|dependenc)\w*", r"encapsulat\w*", r"global state",
        r"layering", r"(presentation|domain|service|data|business) layer", r"monolith\w*", r"interface (design|contract)",
    ],
    "CONV": [
        r"naming", r"rename\w*", r"conventions?", r"code style", r"style ?guide", r"lint\w*",
        r"(eslint|prettier|ruff|flake8|pylint|clippy|rubocop|gofmt|rustfmt|stylelint|biome|black formatter)",
        r"formatt(ing|er)", r"typos?", r"nit", r"nitpick\w*", r"inconsisten\w*", r"consistent\w*", r"docstrings?", r"jsdoc",
        r"changelog", r"commit messages?", r"pr (title|description)", r"contributing(\.md)?", r"guidelines?",
        r"indent\w*", r"whitespace", r"trailing (space|comma|newline)s?", r"camel ?case", r"snake_case", r"kebab-case", r"pascal ?case",
        r"import order", r"sort(ed)? imports", r"unused (import|variable|code|function|parameter)s?", r"dead code",
        r"(remove|unnecessary|redundant|outdated) comments?", r"documentation", r"docs", r"readme", r"wording", r"grammar", r"spelling",
        r"in this (repo|repository|project|codebase)", r"(our|the) codebase", r"we (usually|normally|typically|prefer|always|never|don'?t)",
        r"project (rules?|polic\w+|conventions?)", re.escape(TOOL_A) + r"\.md", r"agents\.md", r"copilot-instructions(\.md)?", r"\.cursorrules",
        r"rebase", r"squash", r"sign(ed)?-off", r"dco",
    ],
    "CORR": [
        r"bugs?", r"buggy", r"wrong", r"incorrect\w*", r"edge[- ]cases?", r"corner[- ]cases?", r"null", r"nil", r"undefined", r"nan",
        r"null pointer", r"npe", r"off[- ]by[- ]one", r"race conditions?", r"deadlocks?", r"thread[- ]safe\w*", r"crash\w*",
        r"exceptions?", r"error handling", r"handle (the )?errors?", r"(does not|doesn'?t|won'?t|will not|didn'?t) work",
        r"broken", r"breaks", r"regressions?", r"infinite loop", r"(integer|buffer|stack) overflow", r"boundary",
        r"empty (list|array|string|input|case|result)", r"what happens (if|when)", r"handle (the|this) case",
        r"logic", r"fails? (when|if|for)", r"unexpected\w*", r"(changes?|different|unexpected|intended|expected) behaviou?r",
        r"invariants?", r"memory leaks?", r"time ?zones?", r"divi(sion|de) by zero", r"type ?error", r"panics?", r"unhandled",
        r"corrupt\w*", r"missing (check|validation|guard|return|await|null check)s?", r"fallback",
    ],
    "SEC": [
        r"secur\w*", r"vulnerab\w*", r"injection", r"xss", r"csrf", r"ssrf", r"rce", r"secrets?", r"credentials?",
        r"passwords?", r"api[ _-]?keys?", r"(access|auth|bearer|jwt|refresh|session) tokens?", r"authenticat\w*", r"authori[sz]\w*",
        r"permissions?", r"saniti[sz]\w*", r"privacy", r"pii", r"gdpr", r"personal data", r"licen[cs]\w*",
        r"dependenc(y|ies)", r"(bump|upgrade|downgrade|pin)(ning|ned|s)? (the )?(version|dependency|package)s?", r"pinned",
        r"package\.json", r"requirements\.txt", r"pyproject(\.toml)?", r"cargo\.toml", r"go\.mod", r"lock ?files?",
        r"package-lock(\.json)?", r"yarn\.lock", r"pnpm-lock(\.yaml)?", r"uv\.lock", r"poetry\.lock", r"supply[- ]chain",
        r"unsafe", r"eval", r"cve(-\d+)*", r"encrypt\w*", r"decrypt\w*", r"path traversal", r"sandbox\w*", r"cors",
    ],
    "TEST": [
        r"tests?", r"testing", r"unit[- ]tests?", r"test coverage", r"coverage", r"asserts?", r"assertions?", r"flak(y|iness)",
        r"ci", r"pipelines?", r"build (is )?(fail\w*|broken|break\w*|error\w*)", r"github actions?", r"workflow (file|run|fail\w*)s?",
        r"mock\w*", r"fixtures?", r"e2e", r"end[- ]to[- ]end", r"integration tests?", r"snapshots?",
        r"(pytest|jest|vitest|mocha|junit|rspec|playwright|cypress|unittest)", r"test (case|suite|file)s?",
        r"checks? (are |is )?(fail\w*|red|green|pass\w*)", r"type ?check\w*", r"mypy", r"tsc", r"verif(y|ied|ication)",
    ],
}
def _nc(p: str) -> str:  # make every group non-capturing
    return re.sub(r"\((?!\?)", "(?:", p)


KT_RX = {k: re.compile(r"\b(?:" + "|".join(_nc(p) for p in v) + r")\b", re.I) for k, v in LEXICON.items()}
ALL_RX = re.compile(r"\b(?:" + "|".join(_nc(p) for v in LEXICON.values() for p in v) + r")\b", re.I)

_CLEAN = [
    (r"(?s)```.*?```", " "), (r"(?s)<details>.*?</details>", " "), (r"(?s)<!--.*?-->", " "),
    (r"<[^>]+>", " "), (r"!\[[^\]]*\]\([^)]*\)", " "), (r"\[([^\]]*)\]\([^)]*\)", r"\1"), (r"`[^`\n]*`", " "),
    (r"(?m)^\s*>.*$", " "), (r"https?://\S+", " "), (r"@[\w\-\[\]]+", " "), (r"\s+", " "),
]


def clean_text(s: pd.Series) -> pd.Series:
    s = s.fillna("")
    for pat, rep in _CLEAN:
        s = s.str.replace(pat, rep, regex=True)
    return s.str.strip().str.lower()


def label_knowledge(clean: pd.Series) -> pd.DataFrame:
    """Multi-label indicators for the 5 knowledge types (+ OTHER when none match)."""
    d = pd.DataFrame({k: clean.str.contains(KT_RX[k]) for k in KT}, index=clean.index)
    d["OTHER"] = ~d[KT].any(axis=1)
    return d


# ---------------------------------------------------------------- non-semantic "human" feedback
SLASH_RX = r"^\s*/[a-z][\w-]*"          # /retest, /lgtm, /azp run ... (CI / bot command protocol)
TEMPLATE_MIN_ITEMS, TEMPLATE_PREFIX_SHARE, TEMPLATE_PREFIX_LEN = 20, 0.5, 50


AI_DECLARED_RX = rf"\bai\b|a\.i\.|agent|llm|gpt|{re.escape(TOOL_A)}|copilot|gemini|generated (?:by|with|using)|co-authored with"
TEMPLATE_CMD_MAX_TOKENS = 3


def _templated_accounts(rc: pd.DataFrame, cm: pd.DataFrame) -> pd.DataFrame:
    """Human-typed accounts whose inline + conversation feedback is mostly one template (CI reports posted
    with a personal token, CLA notices, '@bugbot run'): >= 20 items and one digit-normalised 50-char prefix
    >= 50%. Kind: 'command' = template is a bot command (starts with @ or /, or <= 3 tokens), i.e. a human
    driving bots; 'proxied_automation' = longer machine template posted under a human-typed account;
    'proxied_ai' = proxied automation whose template self-declares AI generation."""
    h = pd.concat([rc.loc[rc.role == "human", ["user", "body"]], cm.loc[cm.role == "human", ["user", "body"]]])
    pre = h.body.fillna("").str.strip().str.lower().str.replace(r"\d+", "#", regex=True).str.slice(0, TEMPLATE_PREFIX_LEN)
    g = pd.DataFrame({"user": h.user, "pre": pre}).groupby("user").pre
    a = pd.DataFrame({"n_items": g.size(), "top_share": g.agg(lambda s: s.value_counts(normalize=True).iloc[0]),
                      "template": g.agg(lambda s: s.value_counts().index[0])})
    a = a[(a.n_items >= TEMPLATE_MIN_ITEMS) & (a.top_share >= TEMPLATE_PREFIX_SHARE)].copy()
    cmd = a.template.str.match(r"^\s*[@/]") | (a.template.str.split().str.len() <= TEMPLATE_CMD_MAX_TOKENS)
    ai = a.template.str.contains(AI_DECLARED_RX, regex=True)
    a["kind"] = np.where(cmd, "command", np.where(ai, "proxied_ai", "proxied_automation"))
    return a.rename_axis("user").reset_index()


@lru_cache(maxsize=1)
def templated_accounts() -> pd.DataFrame:
    if not _cache("templated_accounts").exists():
        build_derived()
    return pd.read_parquet(_cache("templated_accounts"))


def templated_human_accounts() -> frozenset:
    return frozenset(templated_accounts().user)


def non_semantic_mask(df: pd.DataFrame) -> pd.Series:
    """True for protocol items (v2 role 'protocol'): slash commands, or any item of a templated human-typed account."""
    return df.role == "protocol"


# ---------------------------------------------------------------- role-cluster names (Fig. 3, paper text)
CLUSTER_NAMING_RULES = [("Autopilot", "autonomy_unreviewed_merge", "max"), ("AI-gated", "ai_governance", "max"),
                        ("Stalled", "acceptance", "min"), ("Deliberated", "review_friction_cr", "max"),
                        ("Supervised", "independent_oversight", "max")]


def cluster_names(role_clustering: dict) -> dict[int, str]:
    """Deterministic names for the KMeans role clusters: each rule, in order, takes the remaining cluster with the
    extreme z-scored centroid on its feature. Falls back to C<i> unless exactly len(rules) clusters exist."""
    cz = {int(k): v for k, v in role_clustering["centroids_z"].items()}
    if len(cz) != len(CLUSTER_NAMING_RULES):
        return {k: f"C{k}" for k in cz}
    left, names = set(cz), {}
    for name, feat, how in CLUSTER_NAMING_RULES:
        pick = (max if how == "max" else min)(sorted(left), key=lambda k: cz[k][feat])
        names[pick] = name
        left.remove(pick)
    return dict(sorted(names.items()))
