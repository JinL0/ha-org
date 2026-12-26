#!/usr/bin/env python3
"""Phase 1: instantiate the HA-ORG knowledge graph on a bounded multi-agent slice and
answer six governance competency questions (CQ1-CQ6) in SPARQL.

Slice: the 20 repositories with the most distinct agent families (>=3), ranked by
human review volume. Every agent family is forced in, and each repo is capped at
CAP PRs (seeded, with a per-agent floor), so the total is <= 5,000 PRs.

KG content: artifacts, delegation acts, integration decisions, review acts with
verdicts (human + review-agent only), and semantic feedback (human + review-agent
inline and conversation comments) labelled with the knowledge-type lexicon.
No comment text enters the KG. Human logins are pseudonymised.

Outputs:
  outputs/phase1_kg_sparql.json   KG stats, validation, CQ results, example path
  outputs/sparql/cq*.rq           the executed SPARQL queries
  outputs/ha_org_kg_slice.nt.gz   the instantiated KG (N-Triples, gzip)

Run from the repository root with python scripts/01_build_kg_sparql.py
"""
from __future__ import annotations

import gzip
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd
from rdflib import RDF, RDFS, OWL, XSD, Graph, Literal, Namespace, URIRef

sys.path.insert(0, str(Path(__file__).resolve().parent))
import haorg_common as C  # noqa: E402

SEED = 20270101
N_REPOS, CAP, MIN_PER_AGENT, MIN_AGENTS, MIN_FAMILY_PRS = 20, 250, 20, 3, 50
HA = Namespace("http://example.org/ha-org#")
D = Namespace("http://example.org/ha-org/data/")
PROV = Namespace("http://www.w3.org/ns/prov#")
SIOC = Namespace("http://rdfs.org/sioc/ns#")
SKOS = Namespace("http://www.w3.org/2004/02/skos/core#")
KT_IRI = {"ARCH": HA.ArchitecturalConstraint, "CONV": HA.OrganizationalConvention, "CORR": HA.FunctionalCorrectness,
          "SEC": HA.SecurityDependencyGovernance, "TEST": HA.TestingVerification}
PREFIXES = """PREFIX haorg: <http://example.org/ha-org#>
PREFIX prov: <http://www.w3.org/ns/prov#>
PREFIX sioc: <http://rdfs.org/sioc/ns#>
PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
"""


# ------------------------------------------------------------------ slice
def select_slice(t: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    per = t.groupby("repo_url").agg(n=("id", "size"), n_agents=("agent", "nunique"), h_reviews=("n_rev_human", "sum"))
    ranked = per[per.n_agents >= MIN_AGENTS].sort_values(["n_agents", "h_reviews", "n"], ascending=False)
    chosen = list(ranked.index[:N_REPOS])
    agents_in = lambda repos: set(t[t.repo_url.isin(repos)].agent)
    forced = {}
    fam_n = lambda repos, a: int(((t.agent == a) & t.repo_url.isin(repos)).sum())
    for a in C.AGENTS:
        if fam_n(chosen, a) >= MIN_FAMILY_PRS:
            continue
        cand = t[(t.agent == a) & t.repo_url.isin(per.index[per.n_agents >= 2]) & ~t.repo_url.isin(chosen)]
        best = cand.groupby("repo_url").size().sort_values(ascending=False).index[0]  # repo with most PRs of family a
        for victim in reversed(chosen):           # drop the lowest-ranked repo that is not a sole carrier
            rest = [r for r in chosen if r != victim]
            if agents_in(rest + [best]) >= agents_in(chosen) | {a} and all(
                    fam_n(rest + [best], b) >= min(MIN_FAMILY_PRS, fam_n(chosen, b)) for b in C.AGENTS if b != a):
                chosen = rest + [best]
                forced[a] = {"added": t.loc[t.repo_url == best, "repo"].iloc[0], "replaced": t.loc[t.repo_url == victim, "repo"].iloc[0]}
                break
    rng = np.random.default_rng(SEED)
    parts = []
    for repo in chosen:
        g = t[t.repo_url == repo].copy()
        g["key"] = rng.random(len(g))
        if len(g) > CAP:
            g = g.sort_values("key")
            first = g.groupby("agent").head(MIN_PER_AGENT)
            g = pd.concat([first, g.drop(first.index).head(CAP - len(first))])
        parts.append(g)
    s = pd.concat(parts).drop(columns="key")
    s["repo"] = s.repo.fillna(s.repo_url.str.replace("https://api.github.com/repos/", "", regex=False))
    s["stars"] = s.stars.fillna(0)
    info = {"rule": f"repos with >= {MIN_AGENTS} agent families ranked by (n_agents, human review acts, PRs); "
                    f"top {N_REPOS}; a family with < {MIN_FAMILY_PRS} PRs in the chosen repos swaps in its largest multi-agent repo; <= {CAP} PRs per repo, seeded, "
                    f">= {MIN_PER_AGENT} per agent where available (seed {SEED})",
            "repos": [{"repo": t.loc[t.repo_url == r, "repo"].iloc[0], "prs_total": int(per.at[r, "n"]),
                       "prs_in_slice": int((s.repo_url == r).sum()), "n_agents": int(per.at[r, "n_agents"])}
                      for r in chosen],
            "forced_in": forced, "prs": int(len(s)), "prs_by_agent": s.agent.value_counts().to_dict()}
    return s, info


# ------------------------------------------------------------------ KG build
def build_graph(s, rv, rc, cm):
    g = Graph()
    for p, ns in [("haorg", HA), ("prov", PROV), ("sioc", SIOC), ("skos", SKOS), ("d", D)]:
        g.bind(p, ns)
    add = g.add
    ts = lambda v: Literal(v, datatype=XSD.dateTime)
    human_uri = lambda login: D["human/" + C.pseudonym(login)]
    coding_uri = {a: D["agent/coding/" + a] for a in C.AGENTS}
    for a, u in coding_uri.items():
        add((u, RDF.type, HA.CodingAgent)); add((u, HA.hasAgentFamily, Literal(a)))
        add((u, RDFS.label, Literal(C.AGENT_LABEL[a])))
    typed = set()

    def actor(login, role, family=None):
        if role == "human":
            u = human_uri(login); cls = HA.HumanActor
        elif role == "coding_agent":
            return coding_uri[family]
        elif role == "review_agent":
            u = D["agent/review/" + quote(login, safe="")]; cls = HA.ReviewAgent
        else:
            u = D["agent/bot/" + quote(login, safe="")]; cls = HA.AutomationBot
        if u not in typed:
            add((u, RDF.type, cls)); typed.add(u)
            if role != "human":
                add((u, RDFS.label, Literal(login)))
        return u

    org_uri = {}
    for r in s[["repo_url", "repo", "stars"]].drop_duplicates("repo_url").itertuples():
        u = D["org/" + quote(r.repo, safe="/")]
        org_uri[r.repo_url] = u
        add((u, RDF.type, HA.HybridOrganization)); add((u, RDFS.label, Literal(r.repo)))
        add((u, HA.stars, Literal(int(r.stars), datatype=XSD.integer)))

    pr_uri, pr_agent, pr_author, pr_org = {}, {}, {}, {}
    participates = set()
    acted_for = set()
    outcome_iri = {"merged": HA.MERGED, "rejected": HA.CLOSED_UNMERGED, "open": HA.OPEN}
    for r in s.itertuples():
        p = D[f"pr/{r.id}"]
        pr_uri[r.id], pr_agent[r.id], pr_author[r.id], pr_org[r.id] = p, r.agent, r.user, org_uri[r.repo_url]
        add((p, RDF.type, HA.AgenticArtifact)); add((p, HA.belongsToOrg, org_uri[r.repo_url]))
        add((p, HA.hasAgentFamily, Literal(r.agent))); add((p, HA.authoredByAgent, coding_uri[r.agent]))
        add((p, HA.hasTimestamp, ts(r.created_at))); add((p, HA.hasIntegrationOutcome, outcome_iri[r.outcome]))
        add((p, HA.commitCount, Literal(int(r.commit_count), datatype=XSD.integer)))
        if isinstance(r.delegator, str):
            h = actor(r.delegator, "human")
            dl = D[f"delegation/{r.id}"]
            add((dl, RDF.type, HA.DelegationAct)); add((dl, PROV.wasAssociatedWith, h))
            add((dl, HA.delegatesTo, coding_uri[r.agent])); add((dl, HA.hasTimestamp, ts(r.created_at)))
            add((p, HA.hasDelegation, dl)); add((p, HA.delegatedBy, h))
            acted_for.add((r.agent, h)); participates.add((h, org_uri[r.repo_url]))
        if r.outcome in ("merged", "rejected"):
            who = r.merger if r.outcome == "merged" else r.closer
            dec = D[f"integration/{r.id}"]
            add((dec, RDF.type, HA.IntegrationDecision)); add((dec, HA.decidesOn, p))
            add((dec, HA.hasVerdict, outcome_iri[r.outcome]))
            add((dec, HA.hasTimestamp, ts(r.merged_at if r.outcome == "merged" else r.closed_at)))
            if isinstance(who, str):
                if not C.is_bot(pd.Series([who])).iloc[0]:
                    role = "human"
                elif who == r.user:
                    role = "coding_agent"
                elif who in C.AI_REVIEW_CORE or who in C.DUAL or who in C.REVIEW_ONLY:
                    role = "review_agent"
                else:
                    role = "automation"
                add((dec, HA.decidedBy, actor(who, role, r.agent)))
    for a, h in acted_for:
        add((coding_uri[a], PROV.actedOnBehalfOf, h))

    gov = rv[rv.pr_id.isin(pr_uri.keys()) & rv.role.isin(["human", "review_agent"])]
    review_uri = {}
    for r in gov.itertuples():
        ra, dec = D[f"review/{r.id}"], D[f"decision/review/{r.id}"]
        review_uri[r.id] = ra
        who = actor(r.user, r.role)
        add((ra, RDF.type, HA.ReviewAct)); add((ra, HA.reviewsArtifact, pr_uri[r.pr_id]))
        add((ra, HA.reviewedBy, who)); add((ra, HA.hasTimestamp, ts(r.submitted_at)))
        add((ra, PROV.generated, dec)); add((dec, RDF.type, HA.GovernanceDecision))
        add((dec, HA.hasVerdict, HA[r.state])); add((dec, HA.hasTimestamp, ts(r.submitted_at)))
        if r.role == "human":
            participates.add((who, pr_org[r.pr_id]))

    fb_parts = []
    for ch, df in [("inline", rc), ("conversation", cm)]:
        f = df[df.pr_id.isin(pr_uri.keys()) & df.role.isin(["human", "review_agent", "protocol"])].copy()
        f["channel"] = ch
        fb_parts.append(f)
    fb = pd.concat(fb_parts, ignore_index=True)
    ns = C.non_semantic_mask(fb)
    excluded = int(ns.sum())
    fb = fb[~ns].reset_index(drop=True)
    labels = C.label_knowledge(C.clean_text(fb.body))
    fb = pd.concat([fb.drop(columns="body"), labels], axis=1)
    fb["fbr"] = fb.followed_by_revision.fillna(False).astype(bool)
    inline_ids = set(fb.loc[fb.channel == "inline", "id"])
    revs = set()
    for r in fb.itertuples():
        f = D[f"feedback/{r.channel}/{r.id}"]
        who = actor(r.user, r.role)
        add((f, RDF.type, HA.SemanticFeedback)); add((f, HA.feedbackOn, pr_uri[r.pr_id]))
        add((f, HA.feedbackBy, who)); add((f, HA.hasTimestamp, ts(r.created_at)))
        add((f, HA.feedbackChannel, Literal(r.channel)))
        for k in C.KT:
            if getattr(r, k):
                add((f, HA.groundedInKnowledgeType, KT_IRI[k]))
        if r.channel == "inline":
            rid = getattr(r, "pull_request_review_id")
            if rid in review_uri:
                add((f, HA.partOfReview, review_uri[rid]))
            irt = getattr(r, "in_reply_to_id")
            if pd.notna(irt) and int(irt) in inline_ids:
                add((f, SIOC.reply_of, D[f"feedback/inline/{int(irt)}"]))
        if r.fbr and pd.notna(r.k):
            rv_u = D[f"revision/{r.pr_id}/{int(r.k)}"]
            if rv_u not in revs:
                revs.add(rv_u)
                add((rv_u, RDF.type, HA.RevisionTurn)); add((rv_u, HA.revises, pr_uri[r.pr_id]))
                add((rv_u, HA.revisionVersion, Literal(int(r.k), datatype=XSD.integer)))
            add((f, HA.triggersRevisionTurn, rv_u))
        if r.role == "human":
            participates.add((who, pr_org[r.pr_id]))
    for h, o in participates:
        add((h, HA.participatesIn, o))
    fb_stats = {"feedback_items": int(len(fb)), "labelled_frac": round(float((~fb.OTHER).mean()), 4),
                "excluded_non_semantic": excluded}
    fb_stats["by_channel_role"] = {f"{k[0]}|{k[1]}": int(v) for k, v in
                                   fb.groupby(["channel", "role"]).size().items()}
    return g, fb_stats


# ------------------------------------------------------------------ validation
def validate_ontology(onto: Graph) -> dict:
    q = lambda cls: sorted(str(s).split("#")[-1] for s in onto.subjects(RDF.type, cls) if str(s).startswith(str(HA)))
    classes, ops, dps = q(OWL.Class), q(OWL.ObjectProperty), q(OWL.DatatypeProperty)
    sup = defaultdict(set)
    for s_, o in onto.subject_objects(RDFS.subClassOf):
        if isinstance(o, URIRef):
            sup[s_].add(o)
    ext = (str(PROV), str(SIOC), str(SKOS))

    def grounded(c, seen=()):
        return any(str(o).startswith(ext) or (o not in seen and grounded(o, seen + (c,))) for o in sup.get(c, ()))
    ungrounded = [c for c in classes if not grounded(HA[c])]
    return {"triples": len(onto), "classes": classes, "object_properties": ops, "datatype_properties": dps,
            "individuals_verdict": q(HA.Verdict), "individuals_knowledge_type": q(HA.KnowledgeType),
            "restrictions": sum(1 for _ in onto.subjects(RDF.type, OWL.Restriction)),
            "classes_not_grounded_in_prov_sioc_skos": ungrounded}


# Superclass axioms of the imported vocabularies that the conformance check relies on (PROV-O / SIOC).
IMPORTED_SUBCLASS = [(PROV.Person, PROV.Agent), (PROV.SoftwareAgent, PROV.Agent), (PROV.Organization, PROV.Agent),
                     (SIOC.Post, SIOC.Item)]


def conformance(g: Graph, onto: Graph) -> dict:
    """Closed-world domain/range conformance of every haorg-predicate triple."""
    sup = defaultdict(set)
    for a_, b_ in IMPORTED_SUBCLASS:
        sup[a_].add(b_)
    for s_, o in onto.subject_objects(RDFS.subClassOf):
        if isinstance(o, URIRef):
            sup[s_].add(o)

    def closure(c):
        out, todo = {c}, [c]
        while todo:
            for o in sup.get(todo.pop(), ()):
                if o not in out:
                    out.add(o); todo.append(o)
        return out
    types = defaultdict(set)
    for s_, o in g.subject_objects(RDF.type):
        types[s_] |= closure(o)
    for s_, o in onto.subject_objects(RDF.type):  # individuals declared in the ontology
        types[s_] |= closure(o)
    dom = dict(onto.subject_objects(RDFS.domain))
    rng = dict(onto.subject_objects(RDFS.range))
    checked = viol = 0
    undeclared, examples = Counter(), []
    declared = set(onto.subjects(RDF.type, OWL.ObjectProperty)) | set(onto.subjects(RDF.type, OWL.DatatypeProperty))
    for s_, p, o in g:
        if not str(p).startswith(str(HA)):
            continue
        if p not in declared:
            undeclared[str(p)] += 1
            continue
        checked += 1
        ok = True
        if p in dom and dom[p] not in types[s_]:
            ok = False
        if p in rng:
            r = rng[p]
            if isinstance(o, Literal):
                ok &= (o.datatype == r) or (r == XSD.string and o.datatype is None)
            else:
                ok &= r in types[o]
        if not ok:
            viol += 1
            if len(examples) < 5:
                examples.append([str(s_), str(p), str(o)])
    used_classes = {o for o in g.objects(None, RDF.type) if str(o).startswith(str(HA))}
    undeclared_cls = [str(c) for c in used_classes if (c, RDF.type, OWL.Class) not in onto]
    return {"haorg_triples_checked": checked, "domain_range_violations": viol, "violation_examples": examples,
            "undeclared_predicates": dict(undeclared), "undeclared_classes": undeclared_cls}


INTEGRITY = {
    "artifact_without_coding_agent": "SELECT (COUNT(?p) AS ?n) WHERE { ?p a haorg:AgenticArtifact . FILTER NOT EXISTS { ?p haorg:authoredByAgent ?a . ?a a haorg:CodingAgent } }",
    "artifact_with_2plus_authors": "SELECT (COUNT(?p) AS ?n) WHERE { ?p haorg:authoredByAgent ?a1, ?a2 . FILTER(?a1 != ?a2) }",
    "review_by_non_governance_actor": "SELECT (COUNT(?r) AS ?n) WHERE { ?r a haorg:ReviewAct ; haorg:reviewedBy ?x . FILTER NOT EXISTS { ?x a haorg:HumanActor } FILTER NOT EXISTS { ?x a haorg:ReviewAgent } }",
    "feedback_by_non_governance_actor": "SELECT (COUNT(?f) AS ?n) WHERE { ?f a haorg:SemanticFeedback ; haorg:feedbackBy ?x . FILTER NOT EXISTS { ?x a haorg:HumanActor } FILTER NOT EXISTS { ?x a haorg:ReviewAgent } }",
    "human_typed_as_software_agent": "SELECT (COUNT(?x) AS ?n) WHERE { ?x a haorg:HumanActor . { ?x a haorg:CodingAgent } UNION { ?x a haorg:ReviewAgent } UNION { ?x a haorg:AutomationBot } }",
    "delegator_not_human": "SELECT (COUNT(?p) AS ?n) WHERE { ?p haorg:delegatedBy ?h . FILTER NOT EXISTS { ?h a haorg:HumanActor } }",
    "delegation_chain_mismatch": "SELECT (COUNT(?p) AS ?n) WHERE { ?p haorg:delegatedBy ?h . FILTER NOT EXISTS { ?p haorg:hasDelegation ?d . ?d prov:wasAssociatedWith ?h } }",
    "decision_without_verdict": "SELECT (COUNT(?d) AS ?n) WHERE { { ?d a haorg:GovernanceDecision } UNION { ?d a haorg:IntegrationDecision } FILTER NOT EXISTS { ?d haorg:hasVerdict ?v } }",
}

def isa(v, cls, tag=None):
    t = f"?t_{tag or v}"
    return f"?{v} rdf:type {t} . FILTER({t} = haorg:{cls})"

HUMAN_REVIEW = lambda pr="pr", r="r", h="h": f"?{r} haorg:reviewsArtifact ?{pr} ; haorg:reviewedBy ?{h} . {isa(h, 'HumanActor', r)}"
AI_REVIEW = lambda pr="pr", r="ra", a="a": f"?{r} haorg:reviewsArtifact ?{pr} ; haorg:reviewedBy ?{a} . {isa(a, 'ReviewAgent', r)}"
def verdict(d, v, tag):
    return f"?{d} haorg:hasVerdict ?v_{tag} . FILTER(?v_{tag} = haorg:{v})"
HUMAN_APPROVAL = f"?r1 haorg:reviewsArtifact ?pr ; haorg:reviewedBy ?h1 ; prov:generated ?d1 . {isa('h1', 'HumanActor')} {verdict('d1', 'APPROVED', 'd1')}"
MERGED = "?pr haorg:hasIntegrationOutcome haorg:MERGED ; haorg:hasAgentFamily ?family ."

CQS = {
 "CQ1": {"title": "Provenance & accountability",
  "question": "Which merged agentic artifacts bypassed an explicit human APPROVED review act, and which were governed only by AI review agents?",
  "summary": f"""SELECT ?family (COUNT(?pr) AS ?merged) (SUM(IF(?hApp,0,1)) AS ?noHumanApproval)
  (SUM(IF(?hRev,0,1)) AS ?noHumanReview) (SUM(IF(?aiRev,1,0)) AS ?aiReviewed)
  (SUM(IF(!?hRev && ?aiRev,1,0)) AS ?aiOnlyGovernance) WHERE {{
  {MERGED}
  BIND(EXISTS {{ {HUMAN_APPROVAL} }} AS ?hApp)
  BIND(EXISTS {{ {HUMAN_REVIEW('pr', 'r2', 'h2')} }} AS ?hRev)
  BIND(EXISTS {{ {AI_REVIEW('pr', 'r3', 'a3')} }} AS ?aiRev)
}} GROUP BY ?family ORDER BY ?family""",
  "detail": f"""SELECT ?pr ?family ?org WHERE {{
  {MERGED} ?pr haorg:belongsToOrg ?org .
  FILTER NOT EXISTS {{ {HUMAN_APPROVAL} }}
}} ORDER BY ?pr"""},
 "CQ2": {"title": "Delegation concentration",
  "question": "Which human delegators trigger a majority (>50%) of the agentic contributions in an organization?",
  "summary": "SELECT ?org (COUNT(?pr) AS ?total) (COUNT(DISTINCT ?h) AS ?nDelegators) WHERE { ?pr haorg:belongsToOrg ?org ; haorg:delegatedBy ?h } GROUP BY ?org ORDER BY ?org",
  "detail": """SELECT ?org ?human ?n ?total ((?n / ?total) AS ?share) WHERE {
  { SELECT DISTINCT ?org ?human (COUNT(?pr) AS ?n) WHERE { ?pr haorg:belongsToOrg ?org ; haorg:delegatedBy ?human } GROUP BY ?org ?human }
  { SELECT DISTINCT ?org (COUNT(?pr2) AS ?total) WHERE { ?pr2 haorg:belongsToOrg ?org ; haorg:delegatedBy ?h2 } GROUP BY ?org }
  FILTER(?n * 2 > ?total)
} ORDER BY DESC(?share) ?org"""},
 "CQ3": {"title": "Review bottleneck audit",
  "question": "Which human reviewers carry >50% of the human review load on autonomous-agent artifacts within a repository, and how large is the AI review layer there?",
  "detail": f"""SELECT ?org ?reviewer ?n ?tot ((?n / ?tot) AS ?share) WHERE {{
  {{ SELECT DISTINCT ?org ?reviewer (COUNT(?r) AS ?n) WHERE {{ {HUMAN_REVIEW('pr', 'r', 'reviewer')} ?pr haorg:belongsToOrg ?org }} GROUP BY ?org ?reviewer }}
  {{ SELECT DISTINCT ?org (COUNT(?r2) AS ?tot) WHERE {{ {HUMAN_REVIEW('pr2', 'r2', 'x')} ?pr2 haorg:belongsToOrg ?org }} GROUP BY ?org }}
  FILTER(?n * 2 > ?tot)
}} ORDER BY DESC(?share) ?org""",
  "summary": """SELECT ?org ?layer (COUNT(?r) AS ?n) WHERE {
  ?r haorg:reviewsArtifact ?pr ; haorg:reviewedBy ?x . ?pr haorg:belongsToOrg ?org . ?x rdf:type ?cls .
  FILTER(?cls IN (haorg:HumanActor, haorg:ReviewAgent))
  BIND(IF(?cls = haorg:HumanActor, "human", "ai") AS ?layer)
} GROUP BY ?org ?layer ORDER BY ?org ?layer"""},
 "CQ4": {"title": "Cross-agent rework chains",
  "question": "Which agent families generate the highest ratio of CHANGES_REQUESTED review cycles per merged artifact (human vs AI reviewers)?",
  "summary": """SELECT ?family ?layer (COUNT(?r) AS ?changesRequested) (COUNT(DISTINCT ?pr) AS ?artifacts) WHERE {
  ?r haorg:reviewsArtifact ?pr ; haorg:reviewedBy ?x ; prov:generated ?d . ?d haorg:hasVerdict ?v . ?x rdf:type ?cls .
  ?pr haorg:hasAgentFamily ?family .
  FILTER(?v = haorg:CHANGES_REQUESTED && ?cls IN (haorg:HumanActor, haorg:ReviewAgent))
  BIND(IF(?cls = haorg:HumanActor, "human", "ai") AS ?layer)
} GROUP BY ?family ?layer ORDER BY ?family ?layer""",
  "detail": f"""SELECT ?family ?metric ?n WHERE {{
  {{ SELECT DISTINCT ?family ?metric (COUNT(?pr) AS ?n) WHERE {{ {MERGED} BIND("merged" AS ?metric) }} GROUP BY ?family ?metric }}
  UNION
  {{ SELECT DISTINCT ?family ?metric (COUNT(?pr) AS ?n) WHERE {{
      {{ SELECT DISTINCT ?pr (COUNT(?r) AS ?c) WHERE {{ ?r haorg:reviewsArtifact ?pr ; haorg:reviewedBy ?h ; prov:generated ?d .
          ?d haorg:hasVerdict ?v . ?h rdf:type ?t . FILTER(?v = haorg:CHANGES_REQUESTED && ?t = haorg:HumanActor) }} GROUP BY ?pr }}
      ?pr haorg:hasAgentFamily ?family . FILTER(?c >= 2) BIND("artifacts2plusHumanCR" AS ?metric) }} GROUP BY ?family ?metric }}
}} ORDER BY ?family ?metric"""},
 "CQ5": {"title": "Semantic gap attribution",
  "question": "Which organizational knowledge types in human feedback most frequently precede rejected (closed-unmerged) agentic artifacts, relative to merged ones?",
  "summary": """SELECT ?kt ?outcome (COUNT(DISTINCT ?pr) AS ?nPR) WHERE {
  ?f haorg:feedbackBy ?h ; haorg:feedbackOn ?pr ; haorg:groundedInKnowledgeType ?kt ; haorg:hasTimestamp ?tf . ?h rdf:type ?t .
  ?pr haorg:hasIntegrationOutcome ?outcome . ?dec haorg:decidesOn ?pr ; haorg:hasTimestamp ?td .
  FILTER(?t = haorg:HumanActor && ?outcome IN (haorg:MERGED, haorg:CLOSED_UNMERGED) && ?tf <= ?td)
} GROUP BY ?kt ?outcome ORDER BY ?kt ?outcome""",
  "detail": """SELECT ?outcome (COUNT(DISTINCT ?pr) AS ?nPRWithHumanFeedback) WHERE {
  ?f haorg:feedbackBy ?h ; haorg:feedbackOn ?pr ; haorg:hasTimestamp ?tf . ?h rdf:type ?t .
  ?pr haorg:hasIntegrationOutcome ?outcome . ?dec haorg:decidesOn ?pr ; haorg:hasTimestamp ?td .
  FILTER(?t = haorg:HumanActor && ?outcome IN (haorg:MERGED, haorg:CLOSED_UNMERGED) && ?tf <= ?td)
} GROUP BY ?outcome ORDER BY ?outcome"""},
 "CQ6": {"title": "Unilateral vs collaborative integration (separation of duties)",
  "question": "How often does the delegating human differ from the governing reviewer / merger, and for how many artifacts is the delegator resolvable?",
  "summary": f"""SELECT ?family (COUNT(?pr) AS ?delegatedHumanReviewed) (SUM(IF(?indep,1,0)) AS ?independentHumanReviewer) WHERE {{
  {{ SELECT DISTINCT ?pr ?family ?dg WHERE {{ ?pr haorg:delegatedBy ?dg ; haorg:hasAgentFamily ?family . {HUMAN_REVIEW('pr', 'r', 'h')} }} }}
  BIND(EXISTS {{ {HUMAN_REVIEW('pr', 'r2', 'h2')} FILTER(?h2 != ?dg) }} AS ?indep)
}} GROUP BY ?family ORDER BY ?family""",
  "detail": """SELECT ?family (COUNT(?pr) AS ?mergedDelegatedKnownMerger) (SUM(IF(?m = ?dg,1,0)) AS ?selfMerged) WHERE {
  ?pr haorg:hasIntegrationOutcome haorg:MERGED ; haorg:delegatedBy ?dg ; haorg:hasAgentFamily ?family .
  ?dec haorg:decidesOn ?pr ; haorg:decidedBy ?m .
} GROUP BY ?family ORDER BY ?family""",
  "coverage": """SELECT ?family (COUNT(?pr) AS ?artifacts) (SUM(IF(?hasD,1,0)) AS ?delegatorResolved) WHERE {
  ?pr haorg:authoredByAgent ?ag ; haorg:hasAgentFamily ?family . BIND(EXISTS { ?pr haorg:delegatedBy ?x } AS ?hasD)
} GROUP BY ?family ORDER BY ?family"""},
}
EXAMPLE = """SELECT DISTINCT ?pr WHERE {
  { SELECT DISTINCT ?pr ?hr WHERE { ?f haorg:triggersRevisionTurn ?rev ; haorg:feedbackOn ?pr ; haorg:feedbackBy ?hr ; haorg:groundedInKnowledgeType ?kt . } }
  { SELECT DISTINCT ?pr ?hr WHERE { ?rh haorg:reviewedBy ?hr ; haorg:reviewsArtifact ?pr ; prov:generated ?dh . ?dh haorg:hasVerdict ?vh .
      ?hr rdf:type ?th . FILTER(?vh = haorg:CHANGES_REQUESTED && ?th = haorg:HumanActor) } }
  { SELECT DISTINCT ?pr WHERE { ?ra haorg:reviewedBy ?ai ; haorg:reviewsArtifact ?pr . ?ai rdf:type ?ta . FILTER(?ta = haorg:ReviewAgent) } }
  { SELECT DISTINCT ?pr ?dg WHERE { ?pr haorg:hasIntegrationOutcome haorg:MERGED ; haorg:delegatedBy ?dg . } }
  FILTER(?hr != ?dg)
}"""


# hidden self-approval: merged, delegator is an APPROVED reviewer and the merger, and no other human reviewed
SELF_APPROVAL = """SELECT DISTINCT ?pr WHERE {
  { SELECT DISTINCT ?pr ?dg WHERE { ?pr haorg:hasIntegrationOutcome haorg:MERGED ; haorg:delegatedBy ?dg . } }
  { SELECT DISTINCT ?pr ?dg WHERE { ?r haorg:reviewedBy ?dg ; haorg:reviewsArtifact ?pr ; prov:generated ?d . ?d haorg:hasVerdict ?v .
      FILTER(?v = haorg:APPROVED) } }
  { SELECT DISTINCT ?pr ?dg WHERE { ?m haorg:decidesOn ?pr ; haorg:decidedBy ?dg ; haorg:hasVerdict ?mv . FILTER(?mv = haorg:MERGED) } }
  FILTER NOT EXISTS { ?r2 haorg:reviewsArtifact ?pr ; haorg:reviewedBy ?h2 . ?h2 rdf:type haorg:HumanActor . FILTER(?h2 != ?dg) }
}"""


def run_query(g: Graph, q: str) -> tuple[list[dict], float]:
    t0 = time.time()
    res = g.query(PREFIXES + q)
    rows = []
    for row in res:
        d = {}
        for var in res.vars:
            v = row[var]
            if v is None:
                d[str(var)] = None
            elif isinstance(v, Literal):
                py = v.toPython()
                d[str(var)] = float(py) if hasattr(py, "as_integer_ratio") and not isinstance(py, (int, bool)) else py
            else:
                d[str(var)] = shorten(v)
        rows.append(d)
    return rows, round(time.time() - t0, 3)


def shorten(u) -> str:
    s = str(u)
    for pre, ns in [("haorg:", str(HA)), ("d:", str(D))]:
        if s.startswith(ns):
            return pre + s[len(ns):]
    return s


def example_path(g: Graph, query: str = EXAMPLE) -> dict:
    """One real artifact matching `query` (default: delegation, human CHANGES_REQUESTED, AI review, typed feedback that
    triggered a revision, merge), with its provenance neighbourhood. Deterministic: first candidate in IRI order."""
    t0 = time.time()
    cands = sorted(str(r[0]) for r in g.query(PREFIXES + query))
    q_s = round(time.time() - t0, 3)
    if not cands:
        return {}
    pr = URIRef(cands[0])
    nodes = {pr}
    for p_ in (HA.reviewsArtifact, HA.feedbackOn, HA.decidesOn, HA.revises):
        nodes |= set(g.subjects(p_, pr))
    nodes |= set(g.objects(pr, HA.hasDelegation))
    nodes |= {o for n in list(nodes) for o in g.objects(n, PROV.generated)}
    triples = sorted([shorten(s_), shorten(p_), shorten(o) if not isinstance(o, Literal) else str(o)]
                     for n in nodes for s_, p_, o in g.triples((n, None, None)) if p_ != HA.hasTimestamp)
    ai = sorted({str(next(iter(g.objects(a_, RDFS.label)))) for r_ in g.subjects(HA.reviewsArtifact, pr)
                 for a_ in g.objects(r_, HA.reviewedBy) if (a_, RDF.type, HA.ReviewAgent) in g})
    org = next(iter(g.objects(pr, HA.belongsToOrg)))
    agents = sorted({shorten(o) for o in g.objects(pr, HA.authoredByAgent)})
    return {"artifact": shorten(pr), "n_candidates": len(cands), "query_seconds": q_s, "coding_agent": agents, "org": str(next(iter(g.objects(org, RDFS.label)))),
            "agent_family": str(next(iter(g.objects(pr, HA.hasAgentFamily)))), "ai_reviewers": ai,
            "n_nodes": len(nodes), "triples": triples}


def main() -> int:
    t0 = time.time()
    lines = []

    def log(s=""):
        print(s); lines.append(str(s))

    onto = Graph().parse(C.ROOT / "ontology" / "ha_org.ttl", format="turtle")
    ov = validate_ontology(onto)
    d = C.build_derived()
    t, rv, rc, cm = d["pr_table"], d["acts_reviews"], d["acts_inline"], d["acts_conv"]
    s, sel = select_slice(t)
    t1 = time.time()
    g, fb_stats = build_graph(s, rv, rc, cm)
    build_s = round(time.time() - t1, 1)

    by_class = Counter(shorten(o) for o in g.objects(None, RDF.type))
    by_pred = Counter(shorten(p) for p in g.predicates())
    kg_stats = {"triples": len(g), "distinct_subjects": len(set(g.subjects())), "nodes_by_class": dict(by_class.most_common()),
                "edges_by_predicate": dict(by_pred.most_common()), "build_seconds": build_s, "feedback": fb_stats}
    conf = conformance(g, onto)
    full = g + onto
    integ = {k: int(run_query(full, q)[0][0]["n"]) for k, q in INTEGRITY.items()}

    (C.OUT / "sparql").mkdir(parents=True, exist_ok=True)
    cq_out, q_total = {}, 0.0
    for cq, spec in CQS.items():
        res = {"title": spec["title"], "question": spec["question"]}
        for part in ("summary", "detail", "coverage"):
            if part in spec:
                rows, sec = run_query(g, spec[part])
                q_total += sec
                (C.OUT / "sparql" / f"{cq.lower()}_{part}.rq").write_text(PREFIXES + spec[part] + "\n")
                res[part] = {"runtime_s": sec, "n_rows": len(rows), "rows": rows if len(rows) <= 60 else rows[:60],
                             "truncated": len(rows) > 60}
        cq_out[cq] = res

    # compact derived answers (arithmetic on the SPARQL result rows above only)
    rows = lambda cq, part: cq_out[cq][part]["rows"]
    a = {}
    c1 = rows("CQ1", "summary")
    a["CQ1"] = {k: sum(r[k] for r in c1) for k in ("merged", "noHumanApproval", "noHumanReview", "aiReviewed", "aiOnlyGovernance")}
    a["CQ1"]["by_family"] = {r["family"]: {k: r[k] for k in r if k != "family"} for r in c1}
    a["CQ2"] = {"orgs": cq_out["CQ2"]["summary"]["n_rows"], "majority_delegators": cq_out["CQ2"]["detail"]["n_rows"],
                "orgs_with_majority_delegator": len({r["org"] for r in rows("CQ2", "detail")})}
    c3 = defaultdict(dict)
    for r in rows("CQ3", "summary"):
        c3[r["org"]][r["layer"]] = r["n"]
    hum, ai = sum(v.get("human", 0) for v in c3.values()), sum(v.get("ai", 0) for v in c3.values())
    a["CQ3"] = {"orgs_with_majority_human_reviewer": len({r["org"] for r in rows("CQ3", "detail")}),
                "orgs_with_human_reviews": sum(1 for v in c3.values() if v.get("human", 0) > 0),
                "human_review_acts": hum, "ai_review_acts": ai, "ai_share_of_review_acts": round(ai / max(1, hum + ai), 4),
                "orgs_where_ai_acts_exceed_human": sum(1 for v in c3.values() if v.get("ai", 0) > v.get("human", 0))}
    merged = {r["family"]: r["n"] for r in rows("CQ4", "detail") if r["metric"] == "merged"}
    multi = {r["family"]: r["n"] for r in rows("CQ4", "detail") if r["metric"] == "artifacts2plusHumanCR"}
    cr = defaultdict(dict)
    for r in rows("CQ4", "summary"):
        cr[r["family"]][r["layer"]] = r["changesRequested"]
    a["CQ4"] = {f: {"merged": merged[f], "cr_human": cr[f].get("human", 0), "cr_ai": cr[f].get("ai", 0),
                    "cr_human_per_merged": round(cr[f].get("human", 0) / merged[f], 4),
                    "cr_ai_per_merged": round(cr[f].get("ai", 0) / merged[f], 4),
                    "artifacts_2plus_human_cr": multi.get(f, 0)} for f in sorted(merged)}
    c5 = rows("CQ5", "summary")
    den = {r["outcome"]: r["nPRWithHumanFeedback"] for r in rows("CQ5", "detail")}
    a["CQ5"] = {"denominators": den}
    for kt in sorted({r["kt"] for r in c5}):
        rej = next((r["nPR"] for r in c5 if r["kt"] == kt and r["outcome"] == "haorg:CLOSED_UNMERGED"), 0)
        mer = next((r["nPR"] for r in c5 if r["kt"] == kt and r["outcome"] == "haorg:MERGED"), 0)
        pr_rej, pr_mer = rej / max(1, den.get("haorg:CLOSED_UNMERGED", 0)), mer / max(1, den.get("haorg:MERGED", 0))
        a["CQ5"][kt] = {"rejected_prs": rej, "merged_prs": mer, "rate_rejected": round(pr_rej, 4),
                        "rate_merged": round(pr_mer, 4), "rate_ratio": round(pr_rej / pr_mer, 3) if pr_mer else None}
    c6 = {r["family"]: r for r in rows("CQ6", "summary")}
    c6m = {r["family"]: r for r in rows("CQ6", "detail")}
    c6c = {r["family"]: r for r in rows("CQ6", "coverage")}
    a["CQ6"] = {f: {"artifacts": c6c[f]["artifacts"], "delegator_coverage": round(c6c[f]["delegatorResolved"] / c6c[f]["artifacts"], 4),
                    "sod_review_rate": round(c6[f]["independentHumanReviewer"] / c6[f]["delegatedHumanReviewed"], 4) if f in c6 else None,
                    "sod_review_n": c6[f]["delegatedHumanReviewed"] if f in c6 else 0,
                    "self_merge_rate": round(c6m[f]["selfMerged"] / c6m[f]["mergedDelegatedKnownMerger"], 4) if f in c6m else None,
                    "self_merge_n": c6m[f]["mergedDelegatedKnownMerger"] if f in c6m else 0}
                for f in sorted(c6c)}

    ex = example_path(g)
    ex_self = example_path(g, SELF_APPROVAL)
    (C.OUT / "sparql").mkdir(parents=True, exist_ok=True)
    (C.OUT / "sparql" / "example_hidden_self_approval.rq").write_text(PREFIXES + SELF_APPROVAL + "\n", encoding="utf-8")
    with gzip.open(C.OUT / "ha_org_kg_slice.nt.gz", "wb") as fh:
        fh.write(g.serialize(format="nt", encoding="utf-8"))
    total_s = round(time.time() - t0, 1)
    out = {"generated_by": "scripts/01_build_kg_sparql.py", "slice": sel, "ontology_validation": ov,
           "kg_stats": kg_stats, "conformance": conf, "integrity_checks_violations": integ,
           "competency_questions": cq_out, "cq_answers_compact": a, "example_path": ex, "example_hidden_self_approval": ex_self,
           "timing": {"kg_build_s": build_s, "sparql_total_s": round(q_total, 2), "script_total_s": total_s}}
    C.dump_json(out, C.OUT / "phase1_kg_sparql.json")

    log(f"slice: {sel['prs']} PRs / {len(sel['repos'])} repos; by agent {sel['prs_by_agent']}; forced {list(sel['forced_in'])}")
    log(f"ontology: {ov['triples']} triples, {len(ov['classes'])} classes, {len(ov['object_properties'])} obj / "
        f"{len(ov['datatype_properties'])} data props, ungrounded={ov['classes_not_grounded_in_prov_sioc_skos']}")
    log(f"KG: {kg_stats['triples']:,} triples, {kg_stats['distinct_subjects']:,} subjects, built in {build_s}s; "
        f"feedback labelled {fb_stats['labelled_frac']:.1%}")
    log(f"conformance: {conf['haorg_triples_checked']:,} checked, {conf['domain_range_violations']} violations, "
        f"undeclared preds={len(conf['undeclared_predicates'])} classes={len(conf['undeclared_classes'])}")
    log(f"integrity violations: {sum(integ.values())} {'(all zero)' if not any(integ.values()) else integ}")
    log(f"CQ1 merged={a['CQ1']['merged']} noHumanApproval={a['CQ1']['noHumanApproval']} "
        f"noHumanReview={a['CQ1']['noHumanReview']} aiOnlyGovernance={a['CQ1']['aiOnlyGovernance']}")
    log(f"CQ2 orgs with a majority (>50%) delegator: {a['CQ2']['orgs_with_majority_delegator']} of {a['CQ2']['orgs']}")
    log(f"CQ3 orgs with a >50% human reviewer: {a['CQ3']['orgs_with_majority_human_reviewer']}/{a['CQ3']['orgs_with_human_reviews']}; "
        f"AI share of review acts {a['CQ3']['ai_share_of_review_acts']:.1%}; AI>human in {a['CQ3']['orgs_where_ai_acts_exceed_human']} orgs")
    log("CQ4 CR per merged (human/AI): " + ", ".join(f"{f}={v['cr_human_per_merged']}/{v['cr_ai_per_merged']}" for f, v in a["CQ4"].items()))
    log("CQ5 rate ratio rejected/merged: " + ", ".join(f"{k.split(':')[1]}={v['rate_ratio']}" for k, v in a["CQ5"].items() if k != "denominators"))
    log("CQ6 coverage / SoD-review / self-merge: " + "; ".join(
        f"{f}={v['delegator_coverage']:.2f}/{v['sod_review_rate']}/{v['self_merge_rate']}" for f, v in a["CQ6"].items()))
    log(f"SPARQL total {q_total:.1f}s | script {total_s}s | example path: {ex.get('artifact')} ({len(ex.get('triples', []))} triples)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
