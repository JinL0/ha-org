"""Check cutoff, compare Listing 2 by PR identifier and measure participation through merge."""
import gzip
import pandas as pd
from rdflib import Graph, Namespace, RDF
import haorg_common as C

p = pd.read_parquet(C._cache("pr_table")).set_index("id")
t = p[p.groupby("repo_url").repo_url.transform("size")>=5]
end = pd.Timestamp("2026-04-01",tz="UTC")
for field in ["merged_at","closed_at","created_at"]:
    assert C.to_ts(p[field].dropna()).lt(end).all()
m = t[t.outcome.eq("merged")].copy()
m["other"] = (m.merger_role.eq("human") & m.merger.ne(m.delegator)) | (~m.is_bot_author & m.user.ne(m.delegator))
m["human_review_before_merge"] = False
cut = {}
for name,raw,clock in [("acts_reviews","pr_reviews","submitted_at"),("acts_conv","pr_comments","created_at"),("acts_inline","pr_review_comments","created_at")]:
    cols = ["pr_id","user","role",clock] + (["state"] if name=="acts_reviews" else [])
    a = pd.read_parquet(C._cache(name), columns=cols)
    assert C.to_ts(a[clock]).lt(end).all()
    dates=C.to_ts(pd.read_parquet(C.RAW/(raw+".parquet"),columns=[clock])[clock])
    cut[raw] = {"time_field":clock, "raw_rows":len(dates),"excluded_late":int(dates.ge(end).sum()),"missing":int(dates.isna().sum()),"derived_rows":len(a)}
    h = a[a.role.eq("human")]
    if name=="acts_reviews":
        approvals=h[h.state.eq("APPROVED")]
        ids=approvals.loc[approvals.user.eq(approvals.pr_id.map(p.delegator)),"pr_id"]
        listing=p.index[p.outcome.eq("merged") & p.delegator.notna() & p.merger.eq(p.delegator) & ~p.has_indep_human_review & p.index.isin(ids)]
    h=h[h[clock]<=h.pr_id.map(m.merged_at).fillna("")]
    if name=="acts_reviews":
        m["human_review_before_merge"]=m.index.isin(h.pr_id)
    m["other"] |= m.index.isin(h.loc[h.user.ne(h.pr_id.map(m.delegator)),"pr_id"])
res=m[m.delegator.notna() & m.merger.notna()]
stats=res.groupby("agent").other.agg(eligible="size",without_other=lambda s:(~s).sum(),rate=lambda s:(~s).mean())
stats["all_merged"]=m.groupby("agent").size()
stats["unknown_merger_or_delegator"]=stats.all_merged-stats.eligible
stats["min_rate"]=stats.without_other/stats.all_merged
stats["max_rate"]=(stats.without_other+stats.unknown_merger_or_delegator)/stats.all_merged
dev=m[m.agent=="Devin"].copy()
dev["unreviewed"]=dev.n_rev_human.eq(0)
dev["none_by_merge"]=~dev.human_review_before_merge
dv=dev.groupby(dev.delegator.notna()).agg(merged=("agent","size"),unreviewed=("unreviewed","sum"),rate=("unreviewed","mean"),none_by_merge=("none_by_merge","sum"))
print(stats.to_string(),dv,sep="\n")
C.OUT.mkdir(exist_ok=True)
stats.to_csv(C.OUT/"participation.csv")
dv.to_csv(C.OUT/"devin.csv")
C.dump_json(cut,C.OUT/"cutoff.json")
g=Graph()
with gzip.open(C.OUT/"ha_org_kg_slice.nt.gz","rb") as f:
    g.parse(file=f,format="nt")
ha=Namespace("http://example.org/ha-org#")
def ident(uri): return int(str(uri).split("/")[-1])
scope={ident(u) for u in g.subjects(RDF.type,ha.AgenticArtifact)}
q={ident(r[0]) for r in g.query((C.OUT/"sparql/example_hidden_self_approval.rq").read_text())}
match=scope.intersection(listing)
assert q==match and len(q)>0, q^match
result={"slice":len(scope),"matching_ids":len(q),"disagreements":len(q^match),"full_cohort_matches":len(t.index.intersection(listing))}
print(result)
C.dump_json(result,C.OUT/"crosscheck.json")
tex=[]
def macro(name,value):
    tex.append(chr(92)+"newcommand{"+chr(92)+name+"}{"+value+"}")
def percent(x):
    return f"{100*x:.1f}"+r"\%"
macro("ListingFull",format(result["full_cohort_matches"],","))
for agent,r in stats.iterrows():
    macro("Solo"+C.AGENT_LABEL[agent].replace(" ",""),percent(r.rate))
for known,term in [(True,"Known"),(False,"Missing")]:
    r=dv.loc[known]
    macro("Dev"+term,percent(r.rate))
    macro("Dev"+term+"N",f"{int(r.merged):,}")
    macro("Dev"+term+"Count",f"{int(r.unreviewed):,}")
macro("DevLower",percent(stats.loc["Devin","min_rate"]))
macro("DevUpper",percent(stats.loc["Devin","max_rate"]))
(C.ROOT/"paper").mkdir(exist_ok=True)
(C.ROOT/"paper"/"scope.tex").write_text("\n".join(tex)+"\n")
