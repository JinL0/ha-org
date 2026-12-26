#!/usr/bin/env python3
"""RQ3: the organizational semantic grounding gap.

Which kinds of organizational knowledge do humans (and AI review agents) have to supply
to coding agents, and which kinds are associated with rejection and with extra review /
revision turns?

Method:
  * Corpus: pre-decision feedback (created_at <= closed_at) on agentic PRs in the RQ2 scope
    (repos with >= 5 agentic PRs). Two channels: inline review comments and PR conversation
    comments. Human and review-agent feedback are kept separate; coding-agent self-replies and
    automation bots are excluded.
  * Labels: transparent multi-label lexicon (haorg_common.LEXICON) over cleaned text
    (code blocks, quotes, URLs, HTML, mentions removed) -> ARCH / CONV / CORR / SEC / TEST / OTHER.
  * Consistency check: TF-IDF + logistic regression trained on lexicon labels with every
    lexicon term MASKED from the text; held-out agreement shows how far each category has a
    coherent context signature beyond its seed terms. A 100-comment stratified CSV is exported
    for manual audit (labels left blank).
  * Models: logit P(rejected) ~ knowledge-type indicators + agent family + log1p(commit_count)
    + log1p(body_len) + has_linked_issue + log1p(#human feedback items), repo-clustered SEs;
    per-agent models; robustness variants; Poisson models (repo-clustered SEs) for human review
    acts and human-triggered revision rounds.
  * PR-size control: pr_commit_details (12.4 GB) is excluded; commit_count
    (pr_commits), PR body length and has_linked_issue are the lightweight size/complexity controls.

Outputs: outputs/phase2_semantic_gap.json, outputs/tables/phase2_*.csv,
         outputs/audit/semantic_gap_audit_100.csv
Run from the repository root with python scripts/03_semantic_gap.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from scipy.spatial.distance import jensenshannon
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
import haorg_common as C  # noqa: E402

SEED = 20270101
MIN_REPO_PRS = 5
TFIDF_SAMPLE = 80_000
AUDIT_PER_CAT, AUDIT_OTHER = 13, 20
KT = C.KT
REF_AGENT = "Agent_A"


def load_feedback(t: pd.DataFrame) -> pd.DataFrame:
    d = C.build_derived()
    cols = ["id", "pr_id", "user", "role", "created_at", "followed_by_revision", "k", "body"]
    fb = pd.concat([d["acts_inline"][cols].assign(channel="inline"), d["acts_conv"][cols].assign(channel="conversation")],
                   ignore_index=True)
    fb = fb[fb.role.isin(["human", "review_agent", "protocol"])]   # protocol items are counted, then excluded
    fb = fb.merge(t[["id", "agent", "repo_url", "repo", "closed_at", "outcome", "delegator", "html_url"]]
                  .rename(columns={"id": "pr_id"}), on="pr_id", how="inner")
    fb = fb[fb.closed_at.isna() | (fb.created_at <= fb.closed_at)].reset_index(drop=True)
    ns = C.non_semantic_mask(fb)
    load_feedback.excluded = {"slash_or_templated_items": int(ns.sum()), "share": float(ns.mean()),
                              "templated_accounts": len(C.templated_human_accounts()),
                              "rule": f"slash command {C.SLASH_RX!r}, or human-typed account with >= {C.TEMPLATE_MIN_ITEMS} items "
                                      f"whose most common {C.TEMPLATE_PREFIX_LEN}-char (digit-normalised) prefix is >= {C.TEMPLATE_PREFIX_SHARE:.0%} of them"}
    fb = fb[~ns].reset_index(drop=True)
    fb["clean"] = C.clean_text(fb.body)
    fb["n_words"] = fb.clean.str.count(r"\S+")
    lab = C.label_knowledge(fb.clean)
    fb = pd.concat([fb, lab], axis=1)
    fb["n_labels"] = fb[KT].sum(axis=1)
    fb["from_delegator"] = fb.user == fb.delegator
    return fb


def category_shares(df: pd.DataFrame) -> dict:
    """Fractional (split multi-label) shares among labelled comments + label rate + per-comment prevalence."""
    lab = df[df.n_labels > 0]
    w = lab[KT].div(lab.n_labels, axis=0).sum()
    return {"comments": int(len(df)), "labelled": int(len(lab)), "label_rate": float(len(lab) / max(1, len(df))),
            "fractional_share": (w / w.sum()).round(4).to_dict() if len(lab) else {},
            "prevalence": df[KT].mean().round(4).to_dict()}


def masked_tfidf_check(fb_h: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    s = fb_h[fb_h.n_words >= 3].sample(min(TFIDF_SAMPLE, (fb_h.n_words >= 3).sum()), random_state=SEED)
    masked = s.clean.str.replace(C.ALL_RX, " ", regex=True)
    tr, te = train_test_split(s.index, test_size=0.2, random_state=SEED)
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_features=200_000, sublinear_tf=True)
    Xtr, Xte = vec.fit_transform(masked.loc[tr]), vec.transform(masked.loc[te])
    vocab = np.array(vec.get_feature_names_out())
    res, preds = {}, pd.DataFrame(index=s.index)
    for k in KT:
        ytr, yte = s.loc[tr, k].astype(int), s.loc[te, k].astype(int)
        clf = LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0, solver="liblinear").fit(Xtr, ytr)
        p = clf.predict_proba(Xte)[:, 1]
        yhat = (p >= 0.5).astype(int)
        preds.loc[te, k] = yhat
        coef = clf.coef_[0]
        res[k] = {"test_n": int(len(te)), "test_pos": int(yte.sum()), "auc": float(roc_auc_score(yte, p)),
                  "f1": float(f1_score(yte, yhat)), "precision": float(precision_score(yte, yhat, zero_division=0)),
                  "recall": float(recall_score(yte, yhat)), "cohen_kappa": float(cohen_kappa_score(yte, yhat)),
                  "top_context_terms": vocab[np.argsort(coef)[::-1][:15]].tolist()}
        # predictions for the whole sample (used to annotate the audit sheet)
        preds.loc[s.index, k + "_p"] = clf.predict_proba(vec.transform(masked))[:, 1]
    summary = {"sample": int(len(s)), "train": int(len(tr)), "test": int(len(te)),
               "masking": "every lexicon match removed before vectorising", "per_category": res,
               "macro_auc": float(np.mean([r["auc"] for r in res.values()])),
               "macro_kappa": float(np.mean([r["cohen_kappa"] for r in res.values()]))}
    return summary, preds


def audit_sheet(fb_h: pd.DataFrame, preds: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    pool = fb_h
    parts = []
    for k in KT:
        c = pool[(pool[k]) & (pool.n_labels == 1)]
        parts.append(c.loc[rng.choice(c.index, size=min(AUDIT_PER_CAT, len(c)), replace=False)].assign(stratum=k))
    c = pool[pool.n_labels > 1]
    parts.append(c.sample(15, random_state=SEED).assign(stratum="MULTI"))
    c = pool[pool.OTHER]
    parts.append(c.loc[rng.choice(c.index, size=min(AUDIT_OTHER, len(c)), replace=False)].assign(stratum="OTHER"))
    a = pd.concat(parts)
    sizes = {k: len(pool[pool[k] & (pool.n_labels == 1)]) for k in KT}
    sizes.update(MULTI=int((pool.n_labels > 1).sum()), OTHER=len(c))
    a["weight"] = a.stratum.map(sizes) / a.groupby("stratum").stratum.transform("size")
    a = a.sample(frac=1, random_state=SEED)   # shuffle so strata are not visible by position
    matched = a.clean.apply(lambda x: "; ".join(sorted({m.group(0) for m in C.ALL_RX.finditer(x)}))[:200])
    p = preds.reindex(a.index)
    out = pd.DataFrame({
        "audit_id": [f"A{i:03d}" for i in range(1, len(a) + 1)], "stratum": a.stratum, "channel": a.channel,
        "agent": a.agent, "repo": a.repo, "pr_url": a.html_url, "comment_id": a.id,
        "weight": a.weight, "text_clean": a.clean, "lexicon_labels": a[KT].apply(lambda r: "|".join(k for k in KT if r[k]) or "OTHER", axis=1),
        "lexicon_terms_matched": matched,
        "masked_tfidf_labels": p[[k + "_p" for k in KT]].apply(
            lambda r: "|".join(k for k in KT if pd.notna(r[k + "_p"]) and r[k + "_p"] >= 0.5) or ("OTHER" if r.notna().any() else "n/a"), axis=1),
    })
    for k in KT + ["OTHER"]:
        out[f"human_{k}"] = ""
    out["human_notes"] = ""
    return out


def fit_logit(df: pd.DataFrame, xcols: list[str], y: str = "rejected") -> dict:
    X = sm.add_constant(df[xcols].astype(float), has_constant="add")
    groups = pd.factorize(df.repo_url)[0]
    m = sm.Logit(df[y].astype(float), X).fit(disp=0, cov_type="cluster", cov_kwds={"groups": groups}, maxiter=200)
    ci = m.conf_int()
    coefs = {c: {"or": float(np.exp(m.params[c])), "ci_low": float(np.exp(ci.loc[c, 0])), "ci_high": float(np.exp(ci.loc[c, 1])),
                 "p": float(m.pvalues[c])} for c in xcols}
    return {"n": int(m.nobs), "events": int(df[y].sum()), "repos": int(len(set(groups))),
            "pseudo_r2_mcfadden": float(m.prsquared), "auc_in_sample": float(roc_auc_score(df[y], m.predict(X))),
            "converged": bool(m.mle_retvals.get("converged", True)), "coef": coefs}


def fit_poisson(df: pd.DataFrame, xcols: list[str], y: str) -> dict:
    X = sm.add_constant(df[xcols].astype(float), has_constant="add")
    groups = pd.factorize(df.repo_url)[0]
    m = sm.GLM(df[y].astype(float), X, family=sm.families.Poisson()).fit(cov_type="cluster", cov_kwds={"groups": groups})
    ci = m.conf_int()
    return {"n": int(m.nobs), "mean_y": float(df[y].mean()),
            "coef": {c: {"irr": float(np.exp(m.params[c])), "ci_low": float(np.exp(ci.loc[c, 0])),
                         "ci_high": float(np.exp(ci.loc[c, 1])), "p": float(m.pvalues[c])} for c in xcols}}


def main() -> int:
    t0 = time.time()
    d = C.build_derived()
    t = d["pr_table"]
    del d
    repo_n = t.groupby("repo_url").size()
    t = t[t.repo_url.isin(repo_n.index[repo_n >= MIN_REPO_PRS])].copy()
    fb = load_feedback(t)
    fb_h, fb_ai = fb[fb.role == "human"], fb[fb.role == "review_agent"]
    out = {"generated_by": "scripts/03_semantic_gap.py", "llm_calls": 0,
           "scope": {"min_agentic_prs_per_repo": MIN_REPO_PRS, "prs": int(len(t)),
                     "feedback_rule": "pre-decision (created_at <= closed_at); human and review-agent only",
                     "feedback_items": int(len(fb)), "excluded_non_semantic": load_feedback.excluded,
                     "by_role_channel": {f"{r}|{c}": int(v) for (r, c), v in fb.groupby(["role", "channel"]).size().items()}},
           "lexicon": {k: len(v) for k, v in C.LEXICON.items()}}

    # ---------------- distributions
    dist = {"human": category_shares(fb_h), "review_agent": category_shares(fb_ai),
            "human_non_delegator": category_shares(fb_h[fb_h.delegator.notna() & ~fb_h.from_delegator]),
            "human_delegator": category_shares(fb_h[fb_h.from_delegator])}
    dist["human_by_channel"] = {c: category_shares(g) for c, g in fb_h.groupby("channel")}
    dist["human_by_agent"] = {a: category_shares(g) for a, g in fb_h.groupby("agent")}
    dist["ai_by_agent"] = {a: category_shares(g) for a, g in fb_ai.groupby("agent")}
    dist["human_non_delegator_by_agent"] = {a: category_shares(g) for a, g in fb_h[fb_h.delegator.notna() & ~fb_h.from_delegator].groupby("agent")}
    dist["human_from_delegator_share_by_agent"] = fb_h[fb_h.delegator.notna()].groupby("agent").from_delegator.mean().round(4).to_dict()
    hs, ai_ = dist["human"]["fractional_share"], dist["review_agent"]["fractional_share"]
    dist["js_distance_human_vs_ai"] = float(jensenshannon([hs[k] for k in KT], [ai_[k] for k in KT], base=2))
    # implicit organizational knowledge (ARCH + CONV) vs code-level (CORR + TEST) per agent
    dist["implicit_norm_share_by_agent"] = {a: round(v["fractional_share"].get("ARCH", 0) + v["fractional_share"].get("CONV", 0), 4)
                                            for a, v in dist["human_by_agent"].items()}
    lab_h = fb_h[fb_h.n_labels > 0]
    ct = pd.DataFrame({k: lab_h.groupby("agent")[k].sum() for k in KT})
    chi2, p, dof, _ = stats.chi2_contingency(ct)
    dist["chi2_agent_x_category_human"] = {"chi2": float(chi2), "p": float(p), "dof": int(dof),
                                           "cramers_v": float(np.sqrt(chi2 / (ct.to_numpy().sum() * (min(ct.shape) - 1))))}
    oth = fb_h[fb_h.OTHER]
    dist["other_composition_human"] = {"share_of_human_feedback": float(fb_h.OTHER.mean()),
                                       "le5_words": float((oth.n_words <= 5).mean()),
                                       "contains_question": float(oth.clean.str.contains(r"\?").mean())}
    out["distribution"] = dist

    # revision-triggering by category (human feedback whose code version was later revised)
    rv_ = fb_h[fb_h.followed_by_revision.notna()].copy()
    rv_["rev"] = rv_.followed_by_revision.astype(bool)
    out["revision_trigger_rate"] = {
        "mapped_items": int(len(rv_)), "overall": float(rv_.rev.mean()),
        "by_category": {k: float(rv_.loc[rv_[k], "rev"].mean()) for k in KT + ["OTHER"]},
        "by_category_inline_only": {k: float(rv_.loc[rv_[k] & (rv_.channel == "inline"), "rev"].mean()) for k in KT + ["OTHER"]}}

    # ---------------- validation
    tfidf, preds = masked_tfidf_check(fb_h)
    out["validation_masked_tfidf"] = tfidf
    (C.OUT / "audit").mkdir(parents=True, exist_ok=True)
    aud = audit_sheet(fb_h, preds)
    aud.to_csv(C.OUT / "audit" / "semantic_gap_audit_100.csv", index=False)
    out["audit_sheet"] = {"path": "outputs/audit/semantic_gap_audit_100.csv", "rows": int(len(aud)),
                          "strata": aud.stratum.value_counts().to_dict(),
                          "lexicon_vs_masked_tfidf_exact_agreement": float((aud.lexicon_labels == aud.masked_tfidf_labels).mean()),
                          "status": "human labels pending (columns human_* blank)"}

    # ---------------- PR-level models
    def pr_level(fbx: pd.DataFrame, prefix: str) -> pd.DataFrame:
        g = fbx.groupby("pr_id")
        x = pd.DataFrame({f"{prefix}{k}": g[k].any() for k in KT})
        x[f"{prefix}n"] = g.size()
        return x

    base = t[t.outcome.isin(["merged", "rejected"])].set_index("id")
    base = base.assign(rejected=(base.outcome == "rejected").astype(int),
                       log_commits=np.log1p(base.commit_count), log_body=np.log1p(base.body_len),
                       linked_issue=base.has_linked_issue.astype(int))
    for a in C.AGENTS:
        if a != REF_AGENT:
            base[f"agent_{a}"] = (base.agent == a).astype(int)
    hum = base.join(pr_level(fb_h, "h_"), how="inner")
    hum["log_h_n"] = np.log1p(hum.h_n)
    hum = hum.reset_index().rename(columns={"index": "id"})
    kcols = [f"h_{k}" for k in KT]
    ctrl = ["log_commits", "log_body", "linked_issue"]
    agents_d = [f"agent_{a}" for a in C.AGENTS if a != REF_AGENT]
    models = {"main": fit_logit(hum, kcols + agents_d + ctrl + ["log_h_n"])}
    models["no_volume_control"] = fit_logit(hum, kcols + agents_d + ctrl)
    nd = base.join(pr_level(fb_h[fb_h.delegator.notna() & ~fb_h.from_delegator], "h_"), how="inner")
    nd["log_h_n"] = np.log1p(nd.h_n)
    models["non_delegator_feedback_only"] = fit_logit(nd.reset_index(), kcols + agents_d + ctrl + ["log_h_n"])
    aif = base.join(pr_level(fb_ai, "ai_"), how="inner")
    aif["log_ai_n"] = np.log1p(aif.ai_n)
    models["ai_feedback"] = fit_logit(aif.reset_index(), [f"ai_{k}" for k in KT] + agents_d + ctrl + ["log_ai_n"])
    per_agent = {}
    for a in C.AGENTS:
        sub = hum[hum.agent == a]
        try:
            per_agent[a] = fit_logit(sub, kcols + ctrl + ["log_h_n"]) if sub.rejected.sum() >= 30 else {"skipped": "events < 30", "n": int(len(sub))}
        except Exception as e:   # record, do not hide
            per_agent[a] = {"error": repr(e)[:200], "n": int(len(sub))}
    models["per_agent"] = per_agent
    out["rejection_models"] = models

    # review / revision turns (all PRs with >= 1 pre-decision human feedback item, open PRs included)
    allp = t.set_index("id").join(pr_level(fb_h, "h_"), how="inner")
    allp = allp.assign(log_commits=np.log1p(allp.commit_count), log_body=np.log1p(allp.body_len),
                       linked_issue=allp.has_linked_issue.astype(int), log_h_n=np.log1p(allp.h_n))
    for a in C.AGENTS:
        if a != REF_AGENT:
            allp[f"agent_{a}"] = (allp.agent == a).astype(int)
    allp = allp.reset_index()
    out["turn_models"] = {"human_review_acts": fit_poisson(allp, kcols + agents_d + ctrl, "n_rev_human"),
                          "revision_rounds": fit_poisson(allp, kcols + agents_d + ctrl, "revision_rounds")}

    out["turn_models_unadjusted_volume"] = out["turn_models"]
    out["turn_models"] = {key: fit_poisson(allp, kcols + agents_d + ctrl + ["log_h_n"], y)
                          for key, y in [("human_review_acts","n_rev_human"), ("revision_rounds","revision_rounds")]}
    # ---------------- tables
    tabs = C.OUT / "tables"
    tabs.mkdir(parents=True, exist_ok=True)
    rows = []
    for role, dd in [("human", dist["human_by_agent"]), ("review_agent", dist["ai_by_agent"])]:
        for a, v in dd.items():
            rows.append({"role": role, "agent": a, "comments": v["comments"], "label_rate": v["label_rate"],
                         **{f"share_{k}": v["fractional_share"].get(k) for k in KT}})
    pd.DataFrame(rows).to_csv(tabs / "phase2_category_by_agent.csv", index=False)
    orr = [{"model": "main", "term": c, **v} for c, v in models["main"]["coef"].items()]
    orr += [{"model": f"agent:{a}", "term": c, **v} for a, m in per_agent.items() if "coef" in m for c, v in m["coef"].items()]
    pd.DataFrame(orr).to_csv(tabs / "phase2_rejection_or.csv", index=False)
    out["runtime_seconds"] = round(time.time() - t0, 1)
    C.dump_json(out, C.OUT / "phase2_semantic_gap.json")

    # ---------------- compact console summary
    print(f"feedback {len(fb):,} (human {len(fb_h):,}, AI {len(fb_ai):,}); excluded non-semantic "
          f"{load_feedback.excluded['slash_or_templated_items']:,}; LLM calls 0")
    print(f"label rate human {dist['human']['label_rate']:.1%} / AI {dist['review_agent']['label_rate']:.1%}; "
          f"JS(human,AI)={dist['js_distance_human_vs_ai']:.3f}; Cramer's V agent x cat={dist['chi2_agent_x_category_human']['cramers_v']:.3f}")
    print("human shares: " + ", ".join(f"{k}={v:.2f}" for k, v in hs.items()))
    print("AI    shares: " + ", ".join(f"{k}={v:.2f}" for k, v in ai_.items()))
    print("implicit-norm (ARCH+CONV) share by agent: " + ", ".join(f"{a}={v:.2f}" for a, v in dist["implicit_norm_share_by_agent"].items()))
    print(f"masked TF-IDF macro AUC={tfidf['macro_auc']:.3f} kappa={tfidf['macro_kappa']:.3f}: " +
          ", ".join(f"{k}={v['auc']:.2f}" for k, v in tfidf["per_category"].items()))
    mm = models["main"]
    print(f"logit main n={mm['n']:,} rejected={mm['events']:,} AUC={mm['auc_in_sample']:.3f} R2={mm['pseudo_r2_mcfadden']:.3f}")
    print("  OR: " + ", ".join(f"{c[2:]}={v['or']:.2f}[{v['ci_low']:.2f},{v['ci_high']:.2f}]" for c, v in mm["coef"].items() if c.startswith("h_")))
    nd_ = models["non_delegator_feedback_only"]["coef"]
    print("  OR non-delegator: " + ", ".join(f"{c[2:]}={v['or']:.2f}" for c, v in nd_.items() if c.startswith("h_")))
    ai_m = models["ai_feedback"]["coef"]
    print("  OR AI feedback: " + ", ".join(f"{c[3:]}={v['or']:.2f}" for c, v in ai_m.items() if c.startswith("ai_") and c != "ai_n"))
    for a, m in per_agent.items():
        if "coef" in m:
            print(f"  {a:12s} n={m['n']:,}: " + ", ".join(f"{c[2:]}={v['or']:.2f}{'*' if v['p'] < 0.05 else ''}"
                                                     for c, v in m["coef"].items() if c.startswith("h_")))
    tm = out["turn_models"]
    print("IRR review acts: " + ", ".join(f"{c[2:]}={v['irr']:.2f}" for c, v in tm["human_review_acts"]["coef"].items() if c.startswith("h_")))
    print("IRR revision rounds: " + ", ".join(f"{c[2:]}={v['irr']:.2f}" for c, v in tm["revision_rounds"]["coef"].items() if c.startswith("h_")))
    print("revision-trigger rate by category: " + ", ".join(f"{k}={v:.2f}" for k, v in out["revision_trigger_rate"]["by_category"].items()))
    print(f"runtime {out['runtime_seconds']}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
