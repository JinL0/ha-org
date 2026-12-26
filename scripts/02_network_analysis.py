#!/usr/bin/env python3
"""RQ2: organizational network structure, review centralization, the AI review
layer, separation of duties, and an empirical AI-coworker role taxonomy.

Scope: AIDev-pop v5, all six agent families, repositories with >= MIN_REPO_PRS agentic PRs.
Agent-level comparisons use repo-agent pairs with >= MIN_PAIR_PRS PRs, so each
organization counts once per agent instead of being dominated by PR volume.

Per repository we build a heterogeneous directed multigraph
G = (V_human u V_coding u V_review, E_delegate u E_review u E_discuss):
  delegate: human delegator -> coding-agent node (weight = #PRs)
  review:   human / review-agent reviewer -> coding-agent node (weight = #review acts)
  discuss:  human / review-agent commenter -> coding-agent node (weight = #comments)
Coding-agent self-replies and automation bots are not governance and are excluded.

Outputs: outputs/phase2_network.json, outputs/tables/phase2_*.csv
Run from the repository root with python scripts/02_network_analysis.py
"""
from __future__ import annotations

import itertools
import sys
import time
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import haorg_common as C  # noqa: E402

MIN_REPO_PRS, MIN_PAIR_PRS = 5, 5
SEED = 20270101
K_RANGE = range(2, 9)
SIZE_BINS = [5, 10, 25, 100, np.inf]
SIZE_LABELS = ["5-9", "10-24", "25-99", "100+"]


# ------------------------------------------------------------------ helpers
def gini(x) -> float:
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    if n < 2 or x.sum() == 0:
        return np.nan
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def topk_share(x, k) -> float:
    x = np.sort(np.asarray(x, dtype=float))[::-1]
    return float(x[:k].sum() / x.sum()) if x.sum() > 0 else np.nan


def cliffs_delta(x, y) -> float:
    u = stats.mannwhitneyu(x, y, alternative="two-sided").statistic
    return float(2 * u / (len(x) * len(y)) - 1)


def compare_agents(df: pd.DataFrame, col: str, group="agent", min_n=5) -> dict:
    g = {a: df.loc[df[group] == a, col].dropna().to_numpy() for a in C.AGENTS}
    g = {a: v for a, v in g.items() if len(v) >= min_n}
    n = sum(len(v) for v in g.values())
    out = {"n": int(n), "per_agent": {a: {"n": int(len(v)), "median": float(np.median(v)), "mean": float(np.mean(v)),
                                          "q1": float(np.percentile(v, 25)), "q3": float(np.percentile(v, 75))}
                                      for a, v in g.items()}}
    if len(g) < 2:
        return out
    h, p = stats.kruskal(*g.values())
    out["kruskal"] = {"H": float(h), "p": float(p), "epsilon_sq": float(h / (n - 1)), "df": len(g) - 1}
    pairs = list(itertools.combinations(g.keys(), 2))
    ps, ds = [], []
    for a, b in pairs:
        ps.append(stats.mannwhitneyu(g[a], g[b], alternative="two-sided").pvalue)
        ds.append(cliffs_delta(g[a], g[b]))
    rej, p_holm, _, _ = multipletests(ps, method="holm")
    out["pairwise"] = [{"a": a, "b": b, "p_holm": float(ph), "cliffs_delta": round(d, 4), "significant": bool(r)}
                       for (a, b), ph, d, r in zip(pairs, p_holm, ds, rej)]
    out["n_pairs_significant"] = int(sum(rej))
    out["n_pairs_negligible_effect"] = int(sum(abs(d) < 0.147 for d in ds))   # Romano et al. thresholds
    return out


def build_graphs(t, rv, rc, cm):
    """One nx.MultiDiGraph per repository (keyed by edge type)."""
    gov_r = rv.loc[rv.role.isin(["human", "review_agent"]), ["pr_id", "user", "role"]]
    disc = pd.concat([rc.loc[rc.role.isin(["human", "review_agent"]), ["pr_id", "user", "role"]],
                      cm.loc[cm.role.isin(["human", "review_agent"]), ["pr_id", "user", "role"]]])
    pr_info = t.set_index("id")[["repo_url", "agent"]]
    e = []
    d = t[t.delegator.notna()].groupby(["repo_url", "delegator", "agent"]).size().rename("w").reset_index()
    e.append(pd.DataFrame({"repo_url": d.repo_url, "src": "h:" + d.delegator, "dst": "c:" + d.agent,
                           "etype": "delegate", "w": d.w}))
    for frame, et in [(gov_r, "review"), (disc, "discuss")]:
        x = frame.join(pr_info, on="pr_id", how="inner")
        x = x.assign(src=pd.Series(np.where(x.role == "human", "h:", "r:"), index=x.index) + x.user)
        x = x.groupby(["repo_url", "src", "agent"]).size().rename("w").reset_index()
        e.append(pd.DataFrame({"repo_url": x.repo_url, "src": x.src, "dst": "c:" + x.agent, "etype": et, "w": x.w}))
    edges = pd.concat(e, ignore_index=True)
    graphs = {}
    for repo, g_ in edges.groupby("repo_url", sort=True):
        G = nx.MultiDiGraph(repo=repo)
        for r in g_.itertuples(index=False):
            for node in (r.src, r.dst):
                if node not in G:
                    G.add_node(node, kind={"h": "human", "r": "review_agent", "c": "coding_agent"}[node[0]])
            G.add_edge(r.src, r.dst, key=r.etype, weight=int(r.w))
        graphs[repo] = G
    return graphs, edges


def repo_graph_metrics(G: nx.MultiDiGraph) -> dict:
    kinds = nx.get_node_attributes(G, "kind")
    load = {}
    ai_acts = hum_acts = 0
    for u, v, k, w in G.edges(keys=True, data="weight"):
        if k != "review":
            continue
        if kinds[u] == "human":
            load[u] = load.get(u, 0) + w
            hum_acts += w
        else:
            ai_acts += w
    delegators = {u for u, v, k in G.edges(keys=True) if k == "delegate"}
    x = list(load.values())
    return {"n_humans": sum(1 for k in kinds.values() if k == "human"),
            "n_review_agents": sum(1 for k in kinds.values() if k == "review_agent"),
            "n_coding_agents": sum(1 for k in kinds.values() if k == "coding_agent"),
            "n_edges_delegate": sum(1 for *_, k in G.edges(keys=True) if k == "delegate"),
            "n_edges_review": sum(1 for *_, k in G.edges(keys=True) if k == "review"),
            "n_edges_discuss": sum(1 for *_, k in G.edges(keys=True) if k == "discuss"),
            "n_delegators": len(delegators), "n_human_reviewers": len(x),
            "human_review_acts": hum_acts, "ai_review_acts": ai_acts,
            "gini_human_review_load": gini(x), "top1_share": topk_share(x, 1) if x else np.nan,
            "top3_share": topk_share(x, 3) if x else np.nan,
            "ai_share_review_acts": ai_acts / (ai_acts + hum_acts) if (ai_acts + hum_acts) else np.nan,
            "reviewers_per_delegator": len(x) / len(delegators) if delegators else np.nan,
            "delegator_also_reviewer_frac": len(delegators & set(load)) / len(delegators) if delegators else np.nan}


def pr_flags(t: pd.DataFrame) -> pd.DataFrame:
    t = t.copy()
    t["closed"] = t.outcome.isin(["merged", "rejected"])
    t["merged_b"] = t.outcome.eq("merged")
    t["human_reviewed"] = t.n_rev_human > 0
    t["ai_reviewed"] = (t.n_rev_ai + t.n_inline_ai) > 0
    t["human_feedback_n"] = t.n_inline_human + t.n_conv_human
    f = lambda b: b.astype(float)
    t["unreviewed_merge"] = f(t.merged_b & ~t.human_reviewed).where(t.merged_b)
    t["ai_only_merge"] = f(t.merged_b & ~t.human_reviewed & t.ai_reviewed).where(t.merged_b)
    has_d = t.delegator.notna()
    t["has_indep_human_review"] = f(t.has_indep_human_review)
    t["indep_review"] = t.has_indep_human_review.where(has_d & t.human_reviewed)       # SoD among human-reviewed
    mid = t.merger_is_delegator.map({True: 1.0, False: 0.0}).astype(float)
    t["self_merge"] = mid.where(t.merged_b & has_d)
    t["unilateral_merge"] = f((mid == 1) & (t.has_indep_human_review == 0)).where(t.merged_b & has_d & mid.notna())
    t["cr_per_pr"] = t.n_h_changes
    return t


def main() -> int:
    t0 = time.time()
    if not C._cache("pr_table").exists():
        C.build_derived()
    d = {n: pd.read_parquet(C._cache(n), columns=["pr_id","user","role","agent"] if n in ["acts_inline","acts_conv"] else None)
         for n in ["pr_table","acts_reviews","acts_inline","acts_conv"]}
    t, rv, rc, cm = d["pr_table"], d["acts_reviews"], d["acts_inline"], d["acts_conv"]
    t = pr_flags(t)
    repo_n = t.groupby("repo_url").size()
    keep_repos = repo_n.index[repo_n >= MIN_REPO_PRS]
    tf = t[t.repo_url.isin(keep_repos)].copy()
    out = {"generated_by": "scripts/02_network_analysis.py",
           "filters": {"min_agentic_prs_per_repo": MIN_REPO_PRS, "min_prs_per_repo_agent_pair": MIN_PAIR_PRS,
                       "repos_all": int(len(repo_n)), "repos_kept": int(len(keep_repos)),
                       "prs_all": int(len(t)), "prs_kept": int(len(tf)),
                       "prs_kept_by_agent": tf.agent.value_counts().to_dict(),
                       "outcomes_kept": tf.outcome.value_counts().to_dict()}}

    # ---------------- delegator coverage (needed to read every SoD number)
    cov = pd.DataFrame({"all": t.groupby("agent").delegator.apply(lambda s: s.notna().mean()),
                        "kept": tf.groupby("agent").delegator.apply(lambda s: s.notna().mean())}).round(4)
    out["delegator_coverage"] = cov.to_dict(orient="index")

    # ---------------- triad: human vs AI governance layer, per agent (PR-pooled, kept repos)
    rvk = rv[rv.pr_id.isin(set(tf.id))]
    rck = rc[rc.pr_id.isin(set(tf.id))]
    tri = {}
    for a, g in tf.groupby("agent"):
        ids = set(g.id)
        r_a = rvk[rvk.pr_id.isin(ids)]
        c_a = rck[rck.pr_id.isin(ids)]
        gov_acts = r_a.role.isin(["human", "review_agent"]).sum()
        # Count observed approvals on resolved PRs. Branch policy credit is unknown.
        appr = r_a[(r_a.role == "human") & (r_a.state == "APPROVED")][["pr_id", "user"]]
        appr = appr.assign(dg=appr.pr_id.map(g.set_index("id").delegator)).dropna(subset=["dg"])
        appr_by_dg = appr.user == appr.dg
        only_dg = appr.assign(s=appr_by_dg).groupby("pr_id").s.all()
        tri.setdefault(a, {})
        tri[a].update({"human_approvals_on_resolved_prs": int(len(appr)),
                       "delegator_self_approval_share": float(appr_by_dg.mean()) if len(appr) else None,
                       "approved_prs_resolved": int(len(only_dg)),
                       "approved_only_by_delegator_rate": float(only_dg.mean()) if len(only_dg) else None})
        tri[a] = {**tri[a], "prs": int(len(g)), "human_reviewed_pr_rate": float(g.human_reviewed.mean()),
                  "ai_reviewed_pr_rate": float(g.ai_reviewed.mean()),
                  "both_reviewed_pr_rate": float((g.human_reviewed & g.ai_reviewed).mean()),
                  "ai_share_of_review_acts": float((r_a.role == "review_agent").sum() / gov_acts) if gov_acts else None,
                  "ai_share_of_inline_comments": float((c_a.role == "review_agent").sum() /
                                                       max(1, c_a.role.isin(["human", "review_agent"]).sum())),
                  "ai_review_verdicts": r_a.loc[r_a.role == "review_agent", "state"].value_counts().to_dict(),
                  "human_review_verdicts": r_a.loc[r_a.role == "human", "state"].value_counts().to_dict(),
                  "merge_rate_closed": float(g.loc[g.closed, "merged_b"].mean()),
                  "unreviewed_merge_rate": float(g.unreviewed_merge.mean()),
                  "ai_only_merge_rate": float(g.ai_only_merge.mean()),
                  "sod_indep_review_rate": float(g.indep_review.mean()), "sod_n": int(g.indep_review.notna().sum()),
                  "self_merge_rate": float(g.self_merge.mean()), "self_merge_n": int(g.self_merge.notna().sum()),
                  "unilateral_merge_rate": float(g.unilateral_merge.mean()),
                  "unilateral_merge_n": int(g.unilateral_merge.notna().sum())}
    allr = rvk[rvk.role.isin(["human", "review_agent"])]
    out["triad"] = {"by_agent": tri, "overall": {
        "review_acts_human": int((allr.role == "human").sum()), "review_acts_ai": int((allr.role == "review_agent").sum()),
        "ai_share_of_review_acts": float((allr.role == "review_agent").mean()),
        "ai_changes_requested_share_of_ai_acts": float((allr[allr.role == "review_agent"].state == "CHANGES_REQUESTED").mean()),
        "human_changes_requested_share_of_human_acts": float((allr[allr.role == "human"].state == "CHANGES_REQUESTED").mean()),
        "unreviewed_merge_rate": float(tf.unreviewed_merge.mean()), "ai_only_merge_rate": float(tf.ai_only_merge.mean()),
        "ai_reviewer_accounts_core": len(C.AI_REVIEW_CORE),
        "sensitivity_probable_ai_accounts_share_of_automation_review_acts":
            float(rvk[rvk.role == "automation"].user.isin(C.AI_REVIEW_PROBABLE).mean())}}

    # ---------------- disguised / templated human-typed accounts (v2 role "protocol") + account-level sensitivity
    ta = C.templated_accounts()
    cmk = cm[cm.pr_id.isin(set(tf.id))]
    rv_t = rvk[(rvk.role == "human") & rvk.user.isin(set(ta.user))]
    out["templated_accounts"] = {
        "rule": f">= {C.TEMPLATE_MIN_ITEMS} human-typed inline+conversation items, one digit-normalised "
                f"{C.TEMPLATE_PREFIX_LEN}-char prefix >= {C.TEMPLATE_PREFIX_SHARE:.0%}; kind: command (starts @ or / or "
                f"<= {C.TEMPLATE_CMD_MAX_TOKENS} tokens) / proxied_ai (template matches AI_DECLARED_RX) / proxied_automation",
        "accounts_by_kind": ta.kind.value_counts().to_dict(), "accounts": int(len(ta)),
        "delegators_by_kind": ta[ta.user.isin(set(t.delegator.dropna()))].kind.value_counts().to_dict(),
        "protocol_items_in_scope": {"inline": int((rck.role == "protocol").sum()), "conversation": int((cmk.role == "protocol").sum())},
        "formal_review_acts_in_scope": int(len(rv_t)), "formal_review_acts_share_of_human": float(len(rv_t) / max(1, (rvk.role == "human").sum())),
        "formal_review_acts_by_kind": rv_t.user.map(ta.set_index("user").kind).value_counts().to_dict(),
        "formal_review_states": rv_t.state.value_counts().to_dict(),
        "formal_review_body_matches_template": int((rv_t.body.fillna("").str.strip().str.lower().str.replace(r"\d+", "#", regex=True)
                                                    .str.slice(0, C.TEMPLATE_PREFIX_LEN) == rv_t.user.map(ta.set_index("user").template)).sum()),
        "formal_review_body_empty": int((rv_t.body.fillna("").str.strip() == "").sum())}

    def gov_summary(drop: set) -> dict:
        r = rvk[~((rvk.role == "human") & rvk.user.isin(drop))]
        h = r[r.role == "human"].drop(columns=["agent"]).merge(tf[["id", "repo_url", "agent", "delegator"]].rename(columns={"id": "pr_id"}), on="pr_id")
        mg = tf[tf.merged_b]
        unrev = ~mg.id.isin(set(h.pr_id))
        acts = r[r.role.isin(["human", "review_agent"])]
        per = h.groupby(["repo_url", "user"]).size()
        top1 = per.groupby(level=0).max() / per.groupby(level=0).sum()
        nrev = per.groupby(level=0).size()
        ap = h[(h.state == "APPROVED") & h.delegator.notna()]
        hr_ = h[h.delegator.notna()].assign(ind=lambda x: x.user != x.delegator).groupby(["agent", "pr_id"]).ind.any()
        return {"dropped_accounts": len(drop), "unreviewed_merge_rate": float(unrev.mean()),
                "ai_only_merge_rate": float((unrev & mg.ai_reviewed.to_numpy()).mean()),
                "ai_share_of_review_acts": float((acts.role == "review_agent").mean()),
                "human_changes_requested_share_of_human_acts": float((acts[acts.role == "human"].state == "CHANGES_REQUESTED").mean()),
                "repos_with_human_review": int(len(top1)), "repos_top1_gt50_frac": float((top1 > 0.5).mean()),
                "repos_single_human_reviewer_frac": float((nrev == 1).mean()),
                "delegator_self_approval_share": ap.assign(s=ap.user == ap.delegator).groupby("agent").s.mean().round(4).to_dict(),
                "sod_indep_review_rate": hr_.groupby(level=0).mean().round(4).to_dict()}
    out["sensitivity_templated_accounts"] = {
        "baseline_recomputed": gov_summary(set()),
        "drop_all_templated": gov_summary(set(ta.user)),
        "drop_proxied_only": gov_summary(set(ta.user[ta.kind != "command"]))}

    # ---------------- per-repo heterogeneous networks
    t1 = time.time()
    graphs, edges = build_graphs(tf, rvk, rck, cm[cm.pr_id.isin(set(tf.id))])
    rm = pd.DataFrame({r: repo_graph_metrics(G) for r, G in graphs.items()}).T
    rm = rm.apply(pd.to_numeric)
    per_repo = tf.groupby("repo_url").agg(n_prs=("id", "size"), n_agents=("agent", "nunique"),
                                          human_reviewed_pr_rate=("human_reviewed", "mean"),
                                          unreviewed_merge_rate=("unreviewed_merge", "mean"),
                                          stars=("stars", "first"), repo=("repo", "first"))
    rm = per_repo.join(rm, how="left")
    rm["size_bin"] = pd.cut(rm.n_prs, SIZE_BINS, right=False, labels=SIZE_LABELS)
    has_h = rm.n_human_reviewers.fillna(0) >= 1
    multi = rm.n_human_reviewers.fillna(0) >= 2
    sp = lambda a, b, m: dict(zip(("rho", "p"), map(float, stats.spearmanr(rm.loc[m, a], rm.loc[m, b]))))
    hr = rvk[rvk.role == "human"].groupby("user").size().sort_values(ascending=False)
    out["repo_level"] = {
        "graphs_built": len(graphs), "graph_build_seconds": round(time.time() - t1, 1),
        "edges_by_type": edges.groupby("etype").size().to_dict(),
        "edge_weight_by_type": edges.groupby("etype").w.sum().to_dict(),
        "repos": int(len(rm)), "repos_with_human_review": int(has_h.sum()),
        "repos_single_human_reviewer_frac": float((rm.loc[has_h, "n_human_reviewers"] == 1).mean()),
        "repos_top1_gt50_frac": float((rm.loc[has_h, "top1_share"] > 0.5).mean()),
        "median": rm.loc[has_h, ["gini_human_review_load", "top1_share", "top3_share", "ai_share_review_acts",
                                 "n_human_reviewers", "n_delegators", "reviewers_per_delegator",
                                 "delegator_also_reviewer_frac"]].median().to_dict(),
        "gini_median_repos_2plus_reviewers": float(rm.loc[multi, "gini_human_review_load"].median()),
        "by_size_bin": rm.loc[has_h].groupby("size_bin", observed=True).agg(
            repos=("n_prs", "size"), top1_median=("top1_share", "median"), top3_median=("top3_share", "median"),
            gini_median=("gini_human_review_load", "median"), reviewers_median=("n_human_reviewers", "median"),
            ai_share_median=("ai_share_review_acts", "median"),
            human_reviewed_pr_rate_median=("human_reviewed_pr_rate", "median")).reset_index().to_dict(orient="records"),
        "spearman_volume_vs": {"top1_share": sp("n_prs", "top1_share", has_h),
                               "gini": sp("n_prs", "gini_human_review_load", multi),
                               "human_reviewed_pr_rate": sp("n_prs", "human_reviewed_pr_rate", rm.n_prs > 0),
                               "reviewers_per_delegator": sp("n_prs", "reviewers_per_delegator", has_h & rm.n_delegators.gt(0))},
        "global_human_reviewer_concentration": {"reviewers": int(len(hr)), "gini": gini(hr.to_numpy()),
                                                "top1pct_share": topk_share(hr.to_numpy(), max(1, len(hr) // 100)),
                                                "top10pct_share": topk_share(hr.to_numpy(), max(1, len(hr) // 10))},
    }

    # ---------------- repo-agent pairs
    pair_n = tf.groupby(["repo_url", "agent"]).size()
    keep_pairs = pair_n[pair_n >= MIN_PAIR_PRS].index
    tp = tf.set_index(["repo_url", "agent"]).loc[keep_pairs].reset_index()
    rv_h = rvk.loc[rvk.role == "human", ["pr_id", "user"]].merge(tf[["id", "repo_url", "agent"]].rename(columns={"id": "pr_id"}), on="pr_id")
    load = rv_h.groupby(["repo_url", "agent", "user"]).size()
    conc = load.groupby(level=[0, 1]).agg(gini_pair=gini, top1_pair=lambda x: topk_share(x, 1), n_reviewers_pair="size")
    ai_acts = rvk.loc[rvk.role == "review_agent", ["pr_id", "user"]].merge(tf[["id", "repo_url", "agent"]].rename(columns={"id": "pr_id"}),
                                                    on="pr_id").groupby(["repo_url", "agent"]).size()
    pm = tp.groupby(["repo_url", "agent"]).agg(
        n_prs=("id", "size"), acceptance_rate=("merged_b", lambda s: s[tp.loc[s.index, "closed"]].mean()),
        human_reviewed_pr_rate=("human_reviewed", "mean"), ai_reviewed_pr_rate=("ai_reviewed", "mean"),
        unreviewed_merge_rate=("unreviewed_merge", "mean"), indep_oversight_rate=("has_indep_human_review", "mean"),
        sod_rate=("indep_review", "mean"), self_merge_rate=("self_merge", "mean"),
        cr_per_pr=("cr_per_pr", "mean"), human_feedback_per_pr=("human_feedback_n", "mean"),
        humans_per_pr=("n_humans_nondelegator", "mean"), revision_rounds_per_pr=("revision_rounds", "mean"),
        median_ttc_h=("ttc_h", "median"), median_ttfr_h=("ttfr_h", "median"),
        human_review_acts=("n_rev_human", "sum"))
    pm = pm.join(conc).join(ai_acts.rename("ai_review_acts"))
    pm["ai_review_acts"] = pm.ai_review_acts.fillna(0)
    pm["ai_share_review_acts"] = (pm.ai_review_acts / (pm.ai_review_acts + pm.human_review_acts)).where(
        (pm.ai_review_acts + pm.human_review_acts) > 0)
    pm = pm.reset_index()
    pair_metrics = ["acceptance_rate", "human_reviewed_pr_rate", "ai_reviewed_pr_rate", "unreviewed_merge_rate",
                    "sod_rate", "self_merge_rate", "cr_per_pr", "human_feedback_per_pr", "humans_per_pr",
                    "revision_rounds_per_pr", "median_ttc_h", "median_ttfr_h", "top1_pair", "gini_pair",
                    "ai_share_review_acts"]
    out["pair_level"] = {"pairs": int(len(pm)), "pairs_by_agent": pm.agent.value_counts().to_dict(),
                         "tests": {m: compare_agents(pm, m) for m in pair_metrics}}

    # within-repo robustness: repos with >=2 agents that each have a qualifying pair; metric minus repo mean
    mr = pm.groupby("repo_url").agent.transform("nunique") >= 2
    rob = pm[mr].copy()
    rob_metrics = ["acceptance_rate", "human_reviewed_pr_rate", "unreviewed_merge_rate", "ai_reviewed_pr_rate",
                   "cr_per_pr", "sod_rate"]
    for m in rob_metrics:
        rob[m + "_dm"] = rob[m] - rob.groupby("repo_url")[m].transform("mean")
    out["pair_level"]["within_repo_robustness"] = {
        "repos": int(rob.repo_url.nunique()), "pairs": int(len(rob)),
        "tests": {m: compare_agents(rob, m + "_dm") for m in rob_metrics}}

    # ---------------- PR level (interaction depth)
    pr_metrics = {"ttfr_h": tf[tf.human_reviewed], "ttm_h": tf[tf.merged_b], "ttc_h": tf[tf.closed],
                  "n_rev_human": tf, "n_humans_nondelegator": tf, "revision_rounds": tf, "human_feedback_n": tf}
    out["pr_level"] = {m: compare_agents(df, m) for m, df in pr_metrics.items()}

    # ---------------- role clustering on repo-agent pairs
    feats = {"autonomy_unreviewed_merge": "unreviewed_merge_rate", "review_friction_cr": "cr_per_pr",
             "discussion_depth": "human_feedback_per_pr", "ai_governance": "ai_reviewed_pr_rate",
             "independent_oversight": "indep_oversight_rate", "acceptance": "acceptance_rate",
             "turnaround_log_h": "median_ttc_h", "footprint_log_prs": "n_prs"}
    X = pm[list(feats.values())].copy()
    X["median_ttc_h"] = np.log1p(X.median_ttc_h)
    X["n_prs"] = np.log1p(X.n_prs)
    ok = X.notna().all(axis=1)
    Xs = StandardScaler().fit_transform(X[ok])
    sil = {}
    models = {}
    for k in K_RANGE:
        km = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit(Xs)
        sil[k] = float(silhouette_score(Xs, km.labels_, sample_size=min(5000, len(Xs)), random_state=SEED))
        models[k] = km
    k_best = max((k for k in K_RANGE if k >= 3), key=lambda k: sil[k])   # >=3 roles for a taxonomy
    km = models[k_best]
    lab = pd.Series(km.labels_, index=X[ok].index)
    # order clusters by autonomy (unreviewed-merge) z-score for stable ids
    cz = pd.DataFrame(km.cluster_centers_, columns=list(feats))
    order = cz["autonomy_unreviewed_merge"].sort_values(ascending=False).index
    remap = {old: new for new, old in enumerate(order)}
    lab = lab.map(remap)
    cz = cz.loc[order].reset_index(drop=True)
    pm["role_cluster"] = pd.Series(lab, dtype="Int64").reindex(pm.index)
    raw = pm.loc[lab.index].groupby("role_cluster")[list(feats.values())].median()
    desc = {}
    for c, row in cz.iterrows():
        hi = [f for f in feats if row[f] > 0.5]
        lo = [f for f in feats if row[f] < -0.5]
        desc[int(c)] = {"high": hi, "low": lo}
    dist = pd.crosstab(pm.loc[lab.index, "agent"], lab, normalize="index").round(4)
    distw = pm.loc[lab.index].groupby(["agent", "role_cluster"]).n_prs.sum().unstack(fill_value=0)
    distw = distw.div(distw.sum(axis=1), axis=0).round(4)
    out["role_clustering"] = {
        "unit": f"repo-agent pairs with >= {MIN_PAIR_PRS} PRs", "features": feats,
        "transforms": "log1p for median_ttc_h and n_prs; z-standardised; KMeans n_init=20",
        "n_clustered": int(ok.sum()), "silhouette_by_k": sil, "k_selected": int(k_best),
        "k_rule": "max silhouette for k>=3", "centroids_z": cz.round(3).to_dict(orient="index"),
        "centroids_raw_median": raw.round(4).to_dict(orient="index"), "descriptors": desc,
        "cluster_sizes": lab.value_counts().sort_index().to_dict(),
        "agent_distribution_pairs": {a: {int(k): v for k, v in r.items()} for a, r in dist.iterrows()},
        "agent_distribution_pr_weighted": {a: {int(k): v for k, v in r.items()} for a, r in distw.iterrows()},
        "chi2_agent_x_cluster": dict(zip(("chi2", "p", "dof"), map(float, stats.chi2_contingency(
            pd.crosstab(pm.loc[lab.index, "agent"], lab))[:3])))}

    # ---------------- agent profile (Fig. 3): medians over repo-agent pairs + pooled PR rates
    prof = pm.groupby("agent")[pair_metrics].median()
    prof["pairs"] = pm.groupby("agent").size()
    out["agent_profile_pair_median"] = prof.round(4).to_dict(orient="index")

    tabs = C.OUT / "tables"
    tabs.mkdir(parents=True, exist_ok=True)
    rm.drop(columns=["repo"]).to_csv(tabs / "phase2_repo_metrics.csv")
    pm.to_csv(tabs / "phase2_pair_metrics.csv", index=False)
    prof.round(4).to_csv(tabs / "phase2_agent_profile.csv")
    pd.DataFrame(tri).T.drop(columns=["ai_review_verdicts", "human_review_verdicts"]).to_csv(tabs / "phase2_triad_by_agent.csv")
    out["runtime_seconds"] = round(time.time() - t0, 1)
    C.dump_json(out, C.OUT / "phase2_network.json")

    # ---------------- compact console summary
    f, rl, ov = out["filters"], out["repo_level"], out["triad"]["overall"]
    print(f"kept {f['repos_kept']:,}/{f['repos_all']:,} repos, {f['prs_kept']:,} PRs; pairs {len(pm):,}; graphs {rl['graphs_built']:,}")
    print(f"AI share of review acts {ov['ai_share_of_review_acts']:.1%}; AI CR share {ov['ai_changes_requested_share_of_ai_acts']:.3%} "
          f"vs human {ov['human_changes_requested_share_of_human_acts']:.1%}; unreviewed merges {ov['unreviewed_merge_rate']:.1%}; "
          f"AI-only merges {ov['ai_only_merge_rate']:.1%}")
    print(f"repos w/ human review {rl['repos_with_human_review']:,}: single reviewer {rl['repos_single_human_reviewer_frac']:.1%}, "
          f"top1>50% {rl['repos_top1_gt50_frac']:.1%}, median top1 {rl['median']['top1_share']:.2f}, "
          f"gini(2+) {rl['gini_median_repos_2plus_reviewers']:.2f}")
    print(f"global reviewers {rl['global_human_reviewer_concentration']['reviewers']:,}: top1% carry "
          f"{rl['global_human_reviewer_concentration']['top1pct_share']:.1%} of human review acts")
    print("spearman(volume, top1) rho={rho:.3f} p={p:.2g}".format(**rl["spearman_volume_vs"]["top1_share"]))
    ta_ = out["templated_accounts"]
    print(f"templated accounts {ta_['accounts_by_kind']}; their formal reviews {ta_['formal_review_acts_in_scope']:,} "
          f"({ta_['formal_review_acts_share_of_human']:.2%}); body=template {ta_['formal_review_body_matches_template']}")
    for k_, v_ in out["sensitivity_templated_accounts"].items():
        print(f"  {k_:20s} unrev={v_['unreviewed_merge_rate']:.4f} top1>50={v_['repos_top1_gt50_frac']:.4f} "
              f"single={v_['repos_single_human_reviewer_frac']:.4f} AIshare={v_['ai_share_of_review_acts']:.4f} "
              f"selfappr={ {a[:6]: round(x, 3) for a, x in v_['delegator_self_approval_share'].items()} }")
    print("agent | hum-rev | ai-rev | unrev-merge | ai-only | SoD (n) | self-merge | self-approval (n) | deleg-cov")
    for a in C.AGENTS:
        x = tri[a]
        print(f"  {a:12s} {x['human_reviewed_pr_rate']:.2f} {x['ai_reviewed_pr_rate']:.2f} {x['unreviewed_merge_rate']:.2f} "
              f"{x['ai_only_merge_rate']:.2f} {x['sod_indep_review_rate']:.2f} ({x['sod_n']:,}) {x['self_merge_rate']:.2f} "
              f"{x['delegator_self_approval_share']:.2f} ({x['human_approvals_on_resolved_prs']:,}) "
              f"{out['delegator_coverage'][a]['kept']:.2f}")
    kw = out["pair_level"]["tests"]
    print("pair KW eps^2: " + ", ".join(f"{m}={kw[m]['kruskal']['epsilon_sq']:.3f}" for m in
                                         ["acceptance_rate", "human_reviewed_pr_rate", "unreviewed_merge_rate", "sod_rate", "top1_pair", "ai_share_review_acts"]))
    rc_ = out["role_clustering"]
    print(f"clusters k={rc_['k_selected']} silhouette={rc_['silhouette_by_k'][rc_['k_selected']]:.3f} sizes={rc_['cluster_sizes']}")
    for c, dsc in rc_["descriptors"].items():
        print(f"  C{c}: high={dsc['high']} low={dsc['low']}")
    print(f"runtime {out['runtime_seconds']}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
