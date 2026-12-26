#!/usr/bin/env python3
"""Export every number quoted in the paper as a LaTeX macro, and the three tables, straight from outputs/*.json.

paper/numbers.tex           \\newcommand definitions (\\input by main.tex); never edit by hand
paper/tables/tab_*.tex      Table I (CQs), Table II (delegator rules + coverage), Table III (per-agent governance)
outputs/paper_numbers.json  macro -> source file, JSON path, raw value, formatted text

Rule: the manuscript may only contain numbers that are macros defined here, numbers inside the generated tables, or
fixed design constants of the method (thresholds such as ">= 5 PRs", which are also recorded in outputs/).
Re-run after any analysis script changes.

Run from the repository root with python scripts/05_paper_numbers.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import haorg_common as C  # noqa: E402

WORDS = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten"}
BOT_AUTHORED = ["Copilot", "Devin", "Google_Jules"]           # PR author of record is the agent's bot account
HUMAN_AUTHORED = ["Agent_A", "Agent_B", "Cursor"]    # PR author of record is the delegating human
ORDER = HUMAN_AUTHORED + BOT_AUTHORED
AG = {"Agent_A": "AgentA", "Copilot": "Copilot", "Agent_B": "AgentB", "Cursor": "Cursor", "Devin": "Devin",
      "Google_Jules": "Jules"}
KT = {"ARCH": "Arch", "CONV": "Conv", "CORR": "Corr", "SEC": "Sec", "TEST": "Test"}
KG_IRI = {"ARCH": "haorg:ArchitecturalConstraint", "CONV": "haorg:OrganizationalConvention",
          "CORR": "haorg:FunctionalCorrectness", "SEC": "haorg:SecurityDependencyGovernance", "TEST": "haorg:TestingVerification"}

intc = lambda v: f"{int(round(v)):,}"
pct1 = lambda v: f"{100 * v:.1f}\\%"
pct0 = lambda v: f"{100 * v:.0f}\\%"
dec2 = lambda v: f"{v:.2f}"
dec3 = lambda v: f"{v:.3f}"
dec1 = lambda v: f"{v:.1f}"
word = lambda v: WORDS[int(v)]


def pfmt(p: float) -> str:
    if p < 1e-3:
        e = 0
        while p < 10 ** -(e + 1):
            e += 1
        return f"$p<10^{{-{e}}}$" if e >= 4 else "$p<0.001$"
    return f"$p={p:.3f}$" if p < 0.01 else f"$p={p:.2f}$"


def load(name):
    return json.loads((C.OUT / name).read_text())


def get(obj, path):
    for k in path:
        obj = obj[k]
    return obj


def main() -> int:
    F = {"K": "phase1_kg_sparql.json", "N": "phase2_network.json", "S": "phase2_semantic_gap.json"}
    src = {k: load(v) for k, v in F.items()}
    K, N, S = src["K"], src["N"], src["S"]
    rows = {}

    def put(macro, f, path, fmt, value=None, note=None):
        assert macro.isalpha(), macro
        assert macro not in rows, macro
        v = get(src[f], path) if value is None else value
        rows[macro] = {"file": f"outputs/{F[f]}", "path": "/".join(map(str, path)), "raw": v, "tex": fmt(v),
                       **({"note": note} if note else {})}
        return v

    tri = N["triad"]["by_agent"]
    # ---------------------------------------------------------------- scope
    put("NPRs", "N", ["filters", "prs_kept"], intc)
    put("NRepos", "N", ["filters", "repos_kept"], intc)
    put("NPRsAll", "N", ["filters", "prs_all"], intc)
    put("NReposAll", "N", ["filters", "repos_all"], intc)
    for o in ("merged", "rejected", "open"):
        put(f"NOutcome{o.capitalize()}", "N", ["filters", "outcomes_kept", o], intc)
    put("NAgentsWord", "N", ["filters", "prs_kept_by_agent"], word, value=len(N["filters"]["prs_kept_by_agent"]))
    for a in ORDER:
        put(f"NPRs{AG[a]}", "N", ["filters", "prs_kept_by_agent", a], intc)
        put(f"Cov{AG[a]}", "N", ["delegator_coverage", a, "kept"], pct0)
    # ---------------------------------------------------------------- ontology + KG (RQ1)
    ov = K["ontology_validation"]
    put("OntoTriples", "K", ["ontology_validation", "triples"], intc)
    put("OntoClasses", "K", ["ontology_validation", "classes"], intc, value=len(ov["classes"]) if isinstance(ov["classes"], list) else ov["classes"])
    put("OntoObjProps", "K", ["ontology_validation", "object_properties"], intc,
        value=len(ov["object_properties"]) if isinstance(ov["object_properties"], list) else ov["object_properties"])
    put("OntoDataProps", "K", ["ontology_validation", "datatype_properties"], intc,
        value=len(ov["datatype_properties"]) if isinstance(ov["datatype_properties"], list) else ov["datatype_properties"])
    put("OntoRestrictions", "K", ["ontology_validation", "restrictions"], intc)
    put("KGTriples", "K", ["kg_stats", "triples"], intc)
    put("KGSubjects", "K", ["kg_stats", "distinct_subjects"], intc)
    put("KGRepos", "K", ["slice", "repos"], intc, value=len(K["slice"]["repos"]))
    kg_prs = sum(r["prs_in_slice"] for r in K["slice"]["repos"])
    put("KGPRs", "K", ["slice", "repos", "*", "prs_in_slice"], intc, value=kg_prs, note="sum over slice repos")
    put("KGBuildSec", "K", ["timing", "kg_build_s"], dec1)
    put("KGSparqlSec", "K", ["timing", "sparql_total_s"], dec1)
    put("KGScriptSec", "K", ["timing", "script_total_s"], dec1)
    put("KGConfChecked", "K", ["conformance", "haorg_triples_checked"], intc)
    put("KGConfViolations", "K", ["conformance", "domain_range_violations"], intc)
    ig = K["integrity_checks_violations"]
    put("KGIntegrityChecks", "K", ["integrity_checks_violations"], word, value=len(ig))
    put("KGIntegrityViolations", "K", ["integrity_checks_violations"], intc, value=sum(ig.values()))
    put("NCQWord", "K", ["competency_questions"], word, value=len(K["competency_questions"]))
    ca = K["cq_answers_compact"]
    put("CQOneMerged", "K", ["cq_answers_compact", "CQ1", "merged"], intc)
    put("CQOneNoApproval", "K", ["cq_answers_compact", "CQ1", "noHumanApproval"], intc)
    put("CQOneNoReview", "K", ["cq_answers_compact", "CQ1", "noHumanReview"], intc)
    put("CQOneAIOnly", "K", ["cq_answers_compact", "CQ1", "aiOnlyGovernance"], intc)
    put("CQTwoMajority", "K", ["cq_answers_compact", "CQ2", "orgs_with_majority_delegator"], intc)
    put("CQThreeMajority", "K", ["cq_answers_compact", "CQ3", "orgs_with_majority_human_reviewer"], intc)
    put("CQThreeAIShare", "K", ["cq_answers_compact", "CQ3", "ai_share_of_review_acts"], pct1)
    put("CQThreeAIExceeds", "K", ["cq_answers_compact", "CQ3", "orgs_where_ai_acts_exceed_human"], intc)
    c4 = {a: ca["CQ4"][a]["cr_human_per_merged"] for a in ORDER}
    put("CQFourHumanMin", "K", ["cq_answers_compact", "CQ4", "*", "cr_human_per_merged"], dec2, value=min(c4.values()))
    put("CQFourHumanMax", "K", ["cq_answers_compact", "CQ4", "*", "cr_human_per_merged"], dec2, value=max(c4.values()))
    put("CQFourAIMax", "K", ["cq_answers_compact", "CQ4", "*", "cr_ai_per_merged"], dec2,
        value=max(ca["CQ4"][a]["cr_ai_per_merged"] for a in ORDER))
    c5 = {k: ca["CQ5"][KG_IRI[k]]["rate_ratio"] for k in KT}
    put("CQFiveSec", "K", ["cq_answers_compact", "CQ5", KG_IRI["SEC"], "rate_ratio"], dec2)
    put("CQFiveOtherMin", "K", ["cq_answers_compact", "CQ5", "*", "rate_ratio"], dec2, value=min(v for k, v in c5.items() if k != "SEC"))
    put("CQFiveOtherMax", "K", ["cq_answers_compact", "CQ5", "*", "rate_ratio"], dec2, value=max(v for k, v in c5.items() if k != "SEC"))
    c6 = {a: ca["CQ6"][a]["sod_review_rate"] for a in ORDER}
    put("CQSixMin", "K", ["cq_answers_compact", "CQ6", "*", "sod_review_rate"], dec2, value=min(c6.values()))
    put("CQSixMax", "K", ["cq_answers_compact", "CQ6", "*", "sod_review_rate"], dec2, value=max(c6.values()))
    put("CQSixDevinCov", "K", ["cq_answers_compact", "CQ6", "Devin", "delegator_coverage"], dec2)
    ex = K["example_hidden_self_approval"]
    put("HiddenSelfApprovalPRs", "K", ["example_hidden_self_approval", "n_candidates"], intc)
    put("HiddenSelfApprovalSec", "K", ["example_hidden_self_approval", "query_seconds"], dec1)
    # ---------------------------------------------------------------- disguised / templated accounts
    ta = N["templated_accounts"]
    put("TmplAccounts", "N", ["templated_accounts", "accounts"], intc)
    for k, m in [("command", "TmplCommand"), ("proxied_automation", "TmplProxied"), ("proxied_ai", "TmplProxiedAI")]:
        put(m, "N", ["templated_accounts", "accounts_by_kind", k], intc)
    put("TmplProxiedAll", "N", ["templated_accounts", "accounts_by_kind", "proxied_*"], intc,
        value=ta["accounts_by_kind"]["proxied_automation"] + ta["accounts_by_kind"]["proxied_ai"])
    put("TmplProtocolItems", "N", ["templated_accounts", "protocol_items_in_scope"], intc, value=sum(ta["protocol_items_in_scope"].values()))
    put("TmplReviewActs", "N", ["templated_accounts", "formal_review_acts_in_scope"], intc)
    put("TmplReviewShare", "N", ["templated_accounts", "formal_review_acts_share_of_human"], pct1)
    put("TmplReviewMatch", "N", ["templated_accounts", "formal_review_body_matches_template"], intc)
    put("TmplReviewEmpty", "N", ["templated_accounts", "formal_review_body_empty"], intc)
    sens = N["sensitivity_templated_accounts"]["drop_all_templated"]
    put("SensUnreviewedPct", "N", ["sensitivity_templated_accounts", "drop_all_templated", "unreviewed_merge_rate"], pct1)
    put("SensTopOnePct", "N", ["sensitivity_templated_accounts", "drop_all_templated", "repos_top1_gt50_frac"], pct1)
    put("SensAISharePct", "N", ["sensitivity_templated_accounts", "drop_all_templated", "ai_share_of_review_acts"], pct1)
    sa_s = sens["delegator_self_approval_share"]
    put("SensSelfApprovalMinPct", "N", ["sensitivity_templated_accounts", "drop_all_templated", "delegator_self_approval_share"], pct0,
        value=min(sa_s[a] for a in BOT_AUTHORED))
    put("SensSelfApprovalMaxPct", "N", ["sensitivity_templated_accounts", "drop_all_templated", "delegator_self_approval_share"], pct0,
        value=max(sa_s[a] for a in BOT_AUTHORED))
    # ---------------------------------------------------------------- RQ2: triad, concentration, loophole
    put("UnreviewedMergePct", "N", ["triad", "overall", "unreviewed_merge_rate"], pct1)
    put("AIOnlyMergePct", "N", ["triad", "overall", "ai_only_merge_rate"], pct1)
    put("AIReviewSharePct", "N", ["triad", "overall", "ai_share_of_review_acts"], pct1)
    put("AICRPct", "N", ["triad", "overall", "ai_changes_requested_share_of_ai_acts"], pct1)
    put("HumanCRPct", "N", ["triad", "overall", "human_changes_requested_share_of_human_acts"], pct1)
    put("ReviewActsHuman", "N", ["triad", "overall", "review_acts_human"], intc)
    put("ReviewActsAI", "N", ["triad", "overall", "review_acts_ai"], intc)
    put("ReviewActsTotal", "N", ["triad", "overall", "review_acts_human+review_acts_ai"], intc,
        value=N["triad"]["overall"]["review_acts_human"] + N["triad"]["overall"]["review_acts_ai"])
    put("AIReviewerAccounts", "N", ["triad", "overall", "ai_reviewer_accounts_core"], intc)
    sa = {a: tri[a]["delegator_self_approval_share"] for a in ORDER}
    put("SelfApprovalMinPct", "N", ["triad", "by_agent", "{bot-authored}", "delegator_self_approval_share"], pct0,
        value=min(sa[a] for a in BOT_AUTHORED))
    put("SelfApprovalMaxPct", "N", ["triad", "by_agent", "{bot-authored}", "delegator_self_approval_share"], pct0,
        value=max(sa[a] for a in BOT_AUTHORED))
    put("SelfApprovalHumanMaxPct", "N", ["triad", "by_agent", "{human-authored}", "delegator_self_approval_share"],
        lambda v: f"{100 * v:.2f}\\%", value=max(sa[a] for a in HUMAN_AUTHORED))
    ao = {a: tri[a]["approved_only_by_delegator_rate"] for a in BOT_AUTHORED}
    put("OnlyDelegatorApprovedMinPct", "N", ["triad", "by_agent", "{bot-authored}", "approved_only_by_delegator_rate"], pct0, value=min(ao.values()))
    put("OnlyDelegatorApprovedMaxPct", "N", ["triad", "by_agent", "{bot-authored}", "approved_only_by_delegator_rate"], pct0, value=max(ao.values()))
    for a in ORDER:
        for key, m, fmt in [("unreviewed_merge_rate", "Unrev", pct0), ("human_reviewed_pr_rate", "HumRev", pct0),
                            ("ai_reviewed_pr_rate", "AIRev", pct0), ("ai_only_merge_rate", "AIOnly", pct0),
                            ("sod_indep_review_rate", "SoD", pct0), ("self_merge_rate", "SelfMerge", pct0),
                            ("delegator_self_approval_share", "SelfAppr", pct0)]:
            put(f"{m}{AG[a]}", "N", ["triad", "by_agent", a, key], fmt)
    rl = N["repo_level"]
    put("ReposWithHumanReview", "N", ["repo_level", "repos_with_human_review"], intc)
    put("TopOneMajorityPct", "N", ["repo_level", "repos_top1_gt50_frac"], pct1)
    put("SingleReviewerPct", "N", ["repo_level", "repos_single_human_reviewer_frac"], pct1)
    put("MedianTopOne", "N", ["repo_level", "median", "top1_share"], dec2)
    put("MedianGini", "N", ["repo_level", "gini_median_repos_2plus_reviewers"], dec2)
    g = rl["global_human_reviewer_concentration"]
    put("GlobalReviewers", "N", ["repo_level", "global_human_reviewer_concentration", "reviewers"], intc)
    put("GlobalTopOnePct", "N", ["repo_level", "global_human_reviewer_concentration", "top1pct_share"], pct1)
    put("GlobalTopTenPct", "N", ["repo_level", "global_human_reviewer_concentration", "top10pct_share"], pct1)
    put("GlobalGini", "N", ["repo_level", "global_human_reviewer_concentration", "gini"], dec2)
    put("SpearmanVolTopOne", "N", ["repo_level", "spearman_volume_vs", "top1_share", "rho"], lambda v: f"${v:.2f}$")
    put("NGraphs", "N", ["repo_level", "graphs_built"], intc)
    put("NReposNoGraph", "N", ["filters/repos_kept-repo_level/graphs_built"], intc,
        value=N["filters"]["repos_kept"] - N["repo_level"]["graphs_built"],
        note="repositories with no resolved delegation, review, or discussion edge")
    for e in ("delegate", "review", "discuss"):
        put(f"NEdges{e.capitalize()}", "N", ["repo_level", "edges_by_type", e], intc)
    put("NPairs", "N", ["pair_level", "pairs"], intc)
    pt = N["pair_level"]["tests"]
    put("EpsSoD", "N", ["pair_level", "tests", "sod_rate", "kruskal", "epsilon_sq"], dec3)
    put("EpsUnrev", "N", ["pair_level", "tests", "unreviewed_merge_rate", "kruskal", "epsilon_sq"], dec3)
    put("EpsHumRev", "N", ["pair_level", "tests", "human_reviewed_pr_rate", "kruskal", "epsilon_sq"], dec3)
    put("EpsTopOne", "N", ["pair_level", "tests", "top1_pair", "kruskal", "epsilon_sq"], dec3)
    put("EpsRevRounds", "N", ["pair_level", "tests", "revision_rounds_per_pr", "kruskal", "epsilon_sq"], dec3)
    put("SoDPairsSig", "N", ["pair_level", "tests", "sod_rate", "n_pairs_significant"], intc)
    wr = N["pair_level"]["within_repo_robustness"]
    put("WithinRepos", "N", ["pair_level", "within_repo_robustness", "repos"], intc)
    put("WithinPairs", "N", ["pair_level", "within_repo_robustness", "pairs"], intc)
    we = {k: v["kruskal"]["epsilon_sq"] for k, v in wr["tests"].items() if "kruskal" in v}
    wp = {k: v["kruskal"]["p"] for k, v in wr["tests"].items() if "kruskal" in v}
    put("WithinEpsMin", "N", ["pair_level", "within_repo_robustness", "tests", "*", "kruskal", "epsilon_sq"], dec3, value=min(we.values()))
    put("WithinEpsMax", "N", ["pair_level", "within_repo_robustness", "tests", "*", "kruskal", "epsilon_sq"], dec3, value=max(we.values()))
    put("WithinEpsSoD", "N", ["pair_level", "within_repo_robustness", "tests", "sod_rate", "kruskal", "epsilon_sq"], dec3)
    put("WithinPMax", "N", ["pair_level", "within_repo_robustness", "tests", "*", "kruskal", "p"], pfmt, value=max(wp.values()))
    put("WithinMetricsWord", "N", ["pair_level", "within_repo_robustness", "tests"], word, value=len(we))
    tm = N["pr_level"]["ttm_h"]
    put("EpsTTM", "N", ["pr_level", "ttm_h", "kruskal", "epsilon_sq"], dec3)
    for a in ORDER:
        put(f"TTM{AG[a]}", "N", ["pr_level", "ttm_h", "per_agent", a, "median"], dec1)
    # ---------------------------------------------------------------- RQ2: clusters
    rc = N["role_clustering"]
    names = C.cluster_names(rc)
    inv = {v: k for k, v in names.items()}
    put("ClusterK", "N", ["role_clustering", "k_selected"], word)
    put("Silhouette", "N", ["role_clustering", "silhouette_by_k", str(rc["k_selected"])], dec2)
    put("SilhouetteTwo", "N", ["role_clustering", "silhouette_by_k", "2"], dec2)
    put("ClusterPairs", "N", ["role_clustering", "n_clustered"], intc)
    put("ClusterChi", "N", ["role_clustering", "chi2_agent_x_cluster", "chi2"], dec1)
    put("ClusterP", "N", ["role_clustering", "chi2_agent_x_cluster", "p"], pfmt)
    raw = rc["centroids_raw_median"]
    sizes = rc["cluster_sizes"]
    dist = rc["agent_distribution_pairs"]
    for nm in ["Autopilot", "AI-gated", "Stalled", "Deliberated", "Supervised"]:
        c = str(inv[nm])
        m = nm.replace("-", "")
        put(f"Size{m}", "N", ["role_clustering", "cluster_sizes", c], intc)
        for f, mm, fmt in [("unreviewed_merge_rate", "Unrev", pct0), ("acceptance_rate", "Acc", pct0),
                           ("median_ttc_h", "TTC", dec1), ("ai_reviewed_pr_rate", "AIRev", pct0),
                           ("indep_oversight_rate", "Indep", pct0), ("cr_per_pr", "CR", dec2),
                           ("human_feedback_per_pr", "Fb", dec2)]:
            put(f"{m}{mm}", "N", ["role_clustering", "centroids_raw_median", c, f], fmt)
        for a in ORDER:
            put(f"{m}Share{AG[a]}", "N", ["role_clustering", "agent_distribution_pairs", a, c], pct0)
    # ---------------------------------------------------------------- RQ3: semantic gap
    put("NFeedback", "S", ["scope", "feedback_items"], intc)
    brc = S["scope"]["by_role_channel"]
    put("NFeedbackHuman", "S", ["scope", "by_role_channel", "human|*"], intc, value=brc["human|conversation"] + brc["human|inline"])
    put("NFeedbackAI", "S", ["scope", "by_role_channel", "review_agent|*"], intc,
        value=brc["review_agent|conversation"] + brc["review_agent|inline"])
    put("NExcluded", "S", ["scope", "excluded_non_semantic", "slash_or_templated_items"], intc)
    put("LLMCalls", "S", ["llm_calls"], intc)
    d = S["distribution"]
    put("LabelRateHuman", "S", ["distribution", "human", "label_rate"], pct1)
    put("LabelRateAI", "S", ["distribution", "review_agent", "label_rate"], pct1)
    put("NIndepFeedback", "S", ["distribution", "human_non_delegator", "comments"], intc)
    for k, m in KT.items():
        put(f"ShareIndep{m}", "S", ["distribution", "human_non_delegator", "fractional_share", k], pct1)
        put(f"ShareDeleg{m}", "S", ["distribution", "human_delegator", "fractional_share", k], pct1)
        put(f"ShareAI{m}", "S", ["distribution", "review_agent", "fractional_share", k], pct1)
    put("JSDistance", "S", ["distribution", "js_distance_human_vs_ai"], dec3)
    put("CramerV", "S", ["distribution", "chi2_agent_x_category_human", "cramers_v"], dec3)
    ds = d["human_from_delegator_share_by_agent"]
    put("DelegFbMinPct", "S", ["distribution", "human_from_delegator_share_by_agent", "*"], pct0, value=min(ds.values()))
    put("DelegFbMaxPct", "S", ["distribution", "human_from_delegator_share_by_agent", "*"], pct0, value=max(ds.values()))
    for a in ORDER:
        put(f"DelegFb{AG[a]}", "S", ["distribution", "human_from_delegator_share_by_agent", a], pct0)
    v = S["validation_masked_tfidf"]
    put("TfidfSample", "S", ["validation_masked_tfidf", "sample"], intc)
    put("TfidfAUC", "S", ["validation_masked_tfidf", "macro_auc"], dec3)
    put("TfidfKappa", "S", ["validation_masked_tfidf", "macro_kappa"], dec2)
    aucs = {k: x["auc"] for k, x in v["per_category"].items()}
    kap = {k: x["cohen_kappa"] for k, x in v["per_category"].items()}
    put("TfidfAUCMin", "S", ["validation_masked_tfidf", "per_category", "*", "auc"], dec2, value=min(aucs.values()))
    put("TfidfAUCMax", "S", ["validation_masked_tfidf", "per_category", "*", "auc"], dec2, value=max(aucs.values()))
    put("TfidfKappaMin", "S", ["validation_masked_tfidf", "per_category", "*", "cohen_kappa"], dec2, value=min(kap.values()))
    put("TfidfKappaMax", "S", ["validation_masked_tfidf", "per_category", "*", "cohen_kappa"], dec2, value=max(kap.values()))
    put("AuditRows", "S", ["audit_sheet", "rows"], intc)
    for mk, pre in [("non_delegator_feedback_only", "Indep"), ("main", "All")]:
        mo = S["rejection_models"][mk]
        put(f"N{pre}Model", "S", ["rejection_models", mk, "n"], intc)
        put(f"N{pre}ModelRejected", "S", ["rejection_models", mk, "events"], intc)
        put(f"N{pre}ModelRepos", "S", ["rejection_models", mk, "repos"], intc)
        put(f"{pre}ModelAUC", "S", ["rejection_models", mk, "auc_in_sample"], dec2)
        for k, m in KT.items():
            c = ["rejection_models", mk, "coef", f"h_{k}"]
            put(f"Or{pre}{m}", "S", c + ["or"], dec2)
            put(f"Ci{pre}{m}", "S", c, lambda x: f"[{x['ci_low']:.2f}, {x['ci_high']:.2f}]")
            put(f"P{pre}{m}", "S", c + ["p"], pfmt)
        put(f"Or{pre}Commits", "S", ["rejection_models", mk, "coef", "log_commits", "or"], dec2)
    mo = S["rejection_models"]["ai_feedback"]
    put("NAIFbModel", "S", ["rejection_models", "ai_feedback", "n"], intc)
    put("NAIFbModelRepos", "S", ["rejection_models", "ai_feedback", "repos"], intc)
    for k, m in KT.items():
        put(f"OrAIFb{m}", "S", ["rejection_models", "ai_feedback", "coef", f"ai_{k}", "or"], dec2)
        put(f"PAIFb{m}", "S", ["rejection_models", "ai_feedback", "coef", f"ai_{k}", "p"], pfmt)
    put("PAIFbMinNonConv", "S", ["rejection_models", "ai_feedback", "coef", "ai_{ARCH,CORR,SEC,TEST}", "p"], lambda x: f"{x:.2f}",
        value=min(mo["coef"][f"ai_{k}"]["p"] for k in ("ARCH", "CORR", "SEC", "TEST")))
    for tmk, pre in [("human_review_acts", "IrrRev"), ("revision_rounds", "IrrRound")]:
        put(f"N{pre}", "S", ["turn_models", tmk, "n"], intc)
        for k, m in KT.items():
            put(f"{pre}{m}", "S", ["turn_models", tmk, "coef", f"h_{k}", "irr"], dec2)
            put(f"P{pre}{m}", "S", ["turn_models", tmk, "coef", f"h_{k}", "p"], pfmt)

    for k, m in KT.items():
        put(f"OldRound{m}", "S", ["turn_models_unadjusted_volume","revision_rounds","coef",f"h_{k}","irr"], dec2)
    put("VolumeIRR","S",["turn_models","revision_rounds","coef","log_h_n","irr"],dec2)
    # ---------------------------------------------------------------- write macros
    tex = ["% AUTO-GENERATED by scripts/05_paper_numbers.py from outputs/*.json -- do not edit by hand."]
    tex += [f"\\newcommand{{\\{k}}}{{{v['tex']}}}  % {v['file']} :: {v['path']}" for k, v in rows.items()]
    P = C.ROOT / "paper"
    (P / "tables").mkdir(parents=True, exist_ok=True)
    (P / "numbers.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")

    # ---------------------------------------------------------------- Table I: competency questions
    cq = K["competency_questions"]
    lat = {c: sum(x["runtime_s"] for x in v.values() if isinstance(x, dict) and "runtime_s" in x) for c, v in cq.items()}
    T = lambda m: rows[m]["tex"]
    cq_rows = [
        ("CQ1", "Accountability: merged artifacts without a human APPROVED act; AI-only governance",
         f"{T('CQOneNoApproval')} of {T('CQOneMerged')} merged lack human approval; {T('CQOneNoReview')} lack any human review; {T('CQOneAIOnly')} AI-only"),
        ("CQ2", "Delegation concentration: one delegator triggers $>$50\\% of an org's agentic work",
         f"{T('CQTwoMajority')} of {T('KGRepos')} organizations"),
        ("CQ3", "Review bottleneck: one human carries $>$50\\% of review load; size of AI layer",
         f"{T('CQThreeMajority')} of {T('KGRepos')} orgs; AI casts {T('CQThreeAIShare')} of review acts, more than humans in {T('CQThreeAIExceeds')} orgs"),
        ("CQ4", "Requests for changes per merged artifact, human vs.\\ AI layer",
         f"human {T('CQFourHumanMin')}--{T('CQFourHumanMax')} per family; AI {T('CQFourAIMax')} in all families"),
        ("CQ5", "Semantic gap: knowledge types preceding rejection vs.\\ merge",
         f"rejected/merged rate ratio: security {T('CQFiveSec')}; other types {T('CQFiveOtherMin')}--{T('CQFiveOtherMax')}"),
        ("CQ6", "Separation of duties: delegator $\\neq$ reviewer, with delegator coverage",
         f"independent reviewer {T('CQSixMin')}--{T('CQSixMax')} of human-reviewed; Devin coverage {T('CQSixDevinCov')}"),
    ]
    t1 = ["% AUTO-GENERATED by scripts/05_paper_numbers.py -- do not edit by hand.",
          "\\begin{table}[t]", "\\centering", "\\caption{Competency questions (CQ) executed as SPARQL~1.1 over the HA-ORG knowledge graph "
          f"({T('KGRepos')} repositories, {T('KGPRs')} PRs, {T('KGTriples')} triples; rdflib, summary + detail query latency)}}",
          "\\label{tab:cq}", "\\scriptsize", "\\setlength{\\tabcolsep}{2.5pt}", "\\renewcommand{\\arraystretch}{1.08}",
          "\\begin{tabular}{@{}l P{3.0cm} P{4.0cm} r@{}}", "\\toprule",
          "& \\textbf{Governance intent} & \\textbf{Result on the KG slice} & \\textbf{s} \\\\", "\\midrule"]
    for c, intent, res in cq_rows:
        t1.append(f"{c} & {intent} & {res} & {lat[c]:.1f} \\\\")
    t1 += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    (P / "tables" / "tab_cq.tex").write_text("\n".join(t1) + "\n", encoding="utf-8")

    # ---------------------------------------------------------------- Table II: delegator rules + coverage
    rule = {"Agent_A": ("human", "R1: PR author (if not a bot)"), "Agent_B": ("human", "R1: PR author (if not a bot)"),
            "Cursor": ("human", "R1: PR author (if not a bot)"),
            "Copilot": ("bot", "R2: first human actor of the \\texttt{copilot\\_work\\_started} timeline event"),
            "Google_Jules": ("bot", "R3: ``started by @login'' in the PR body"),
            "Devin": ("bot", "R4: ``Requested by'' line: @login, or bare login active in the same repo")}
    t2 = ["% AUTO-GENERATED by scripts/05_paper_numbers.py -- do not edit by hand.",
          "\\begin{table}[t]", "\\centering",
          "\\caption{Delegator inference rules, resolution coverage and scope per agent (author: author of record of the PR)}",
          "\\label{tab:delegation}", "\\scriptsize", "\\setlength{\\tabcolsep}{2.5pt}", "\\renewcommand{\\arraystretch}{1.08}",
          "\\begin{tabular}{@{}l l P{4.15cm} r r@{}}", "\\toprule",
          "\\textbf{Agent} & \\textbf{Author} & \\textbf{Delegator rule} & \\textbf{Cov.} & \\textbf{PRs} \\\\", "\\midrule"]
    for a in ORDER:
        au, r = rule[a]
        t2.append(f"{C.AGENT_LABEL[a]} & {au} & {r} & {T('Cov' + AG[a])} & {T('NPRs' + AG[a])} \\\\")
    t2 += ["\\midrule",
           f"\\multicolumn{{5}}{{@{{}}p{{8.2cm}}@{{}}}}{{\\textit{{Disguised automation.}} A human-typed account is \\emph{{templated}} if it has "
           f"$\\geq${C.TEMPLATE_MIN_ITEMS} inline/conversation items and one digit-normalized {C.TEMPLATE_PREFIX_LEN}-character prefix covers "
           f"$\\geq${100 * C.TEMPLATE_PREFIX_SHARE:.0f}\\% of them: {T('TmplAccounts')} accounts ({T('TmplCommand')} humans issuing bot commands, "
           f"{T('TmplProxied')} token-proxied automation, {T('TmplProxiedAI')} self-declared AI). The {T('TmplProtocolItems')} protocol acts "
           f"include slash commands and comments by these accounts. Their {T('TmplReviewActs')} formal reviews "
           f"({T('TmplReviewShare')} of human review acts) stay human, as only {T('TmplReviewMatch')} contain the template.}} \\\\",
           "\\bottomrule", "\\end{tabular}", "\\end{table}"]
    (P / "tables" / "tab_delegation.tex").write_text("\n".join(t2) + "\n", encoding="utf-8")

    # ---------------------------------------------------------------- Table III: per-agent governance
    t3 = ["% AUTO-GENERATED by scripts/05_paper_numbers.py -- do not edit by hand.",
          "\\begin{table}[t]", "\\centering",
          "\\caption{Triadic governance per coding agent (PR-pooled, " + T("NRepos") + " repositories; values in \\%). "
          "Unrev.: merged PRs without a formal human review act; SoD: human-reviewed PRs with a reviewer other than the delegator; "
          "Del.: share of recorded human approvals cast by the delegator on resolved PRs (number of approvals in parentheses)}",
          "\\label{tab:agents}", "\\scriptsize", "\\setlength{\\tabcolsep}{2.0pt}", "\\renewcommand{\\arraystretch}{1.08}",
          "\\begin{tabular}{@{}l l r r r r r r@{}}", "\\toprule",
          "& & & \\multicolumn{2}{c}{\\textbf{Reviewed by}} & & & \\\\", "\\cmidrule(lr){4-5}",
          "\\textbf{Agent} & \\textbf{Author} & \\textbf{PRs} & \\textbf{human} & \\textbf{AI} & \\textbf{Unrev.} & "
          "\\textbf{SoD} & \\textbf{Del.} \\\\", "\\midrule"]
    pc = lambda x: f"{100 * x:.0f}" if x >= 0.005 or x == 0 else f"{100 * x:.3f}"
    for i, a in enumerate(ORDER):
        if i == 3:
            t3.append("\\midrule")
        r = tri[a]
        t3.append(f"{C.AGENT_LABEL[a]} & {'human' if a in HUMAN_AUTHORED else 'bot'} & {T('NPRs' + AG[a])} & "
                  f"{pc(r['human_reviewed_pr_rate'])} & {pc(r['ai_reviewed_pr_rate'])} & {pc(r['unreviewed_merge_rate'])} & "
                  f"{pc(r['sod_indep_review_rate'])} & {pc(r['delegator_self_approval_share'])} ({r['human_approvals_on_resolved_prs']:,}) \\\\")
    ov_ = N["triad"]["overall"]
    t3 += ["\\midrule", f"All & & {T('NPRs')} & & & {pc(ov_['unreviewed_merge_rate'])} & & \\\\",
           "\\bottomrule", "\\end{tabular}", "\\end{table}"]
    (P / "tables" / "tab_agents.tex").write_text("\n".join(t3) + "\n", encoding="utf-8")

    C.dump_json({"macros": rows, "cluster_names": names, "cq_latency_s": lat}, C.OUT / "paper_numbers.json")
    print(f"{len(rows)} macros -> paper/numbers.tex; tables -> paper/tables/tab_{{cq,delegation,agents}}.tex")
    show = ["NPRs", "NRepos", "KGTriples", "UnreviewedMergePct", "AIReviewSharePct", "AICRPct", "HumanCRPct", "TopOneMajorityPct",
            "SelfApprovalMinPct", "SelfApprovalMaxPct", "SelfApprovalHumanMaxPct", "OrIndepArch", "OrIndepCorr", "OrIndepSec",
            "OrIndepTest", "SensUnreviewedPct", "Silhouette", "WithinPMax", "ClusterP"]
    print("  " + "; ".join(f"{k}={rows[k]['tex']}" for k in show))
    return 0


if __name__ == "__main__":
    sys.exit(main())
