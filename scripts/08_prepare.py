"""Generate self-contained, blinded audit forms. The scoring keys stay separate."""
import json, hashlib
from pathlib import Path
import pandas as pd
import haorg_common as C

out=C.ROOT/"validation"
keys=C.OUT/"audit"
out.mkdir(exist_ok=True)
keys.mkdir(exist_ok=True,parents=True)
def form(kind,rows,key):
    assert len(rows)==len(key)==100
    data=json.dumps(rows,ensure_ascii=False)
    version=hashlib.sha256(data.encode()).hexdigest()[:12]
    (keys/(kind+"_key.json")).write_text(json.dumps(dict(version=version,key=key),indent=1))
    html=(Path(__file__).parent/"form.html").read_text()
    html=html.replace("KIND_VALUE",kind).replace("VERSION_VALUE",version).replace("ROWS_VALUE",data.replace("<","\\u003c"))
    (out/(kind+".html")).write_text(html)

p=pd.read_parquet(C._cache("pr_table"))
p=p[p.groupby("repo_url").repo_url.transform("size")>=5]
p=p[p.delegator.notna() & p.agent.isin(["Copilot","Google_Jules","Devin"])]
samples=[]
for name,g in p.groupby("delegator_method"):
    samples.append(g.sort_values("id").sample(25,random_state=20270101).assign(weight=len(g)/25))
a=pd.concat(samples).sample(frac=1,random_state=20270101)
raw=pd.read_parquet(C.RAW/"pull_request.parquet",columns=["id","title","body"],filters=[("id","in",list(a.id))]).set_index("id")
tl=C.read("pr_timeline",["pr_id","actor","event","created_at"],filters=[("pr_id","in",list(a.id))])
rows=[]
key={}
for i,r in enumerate(a.itertuples(),1):
    code=f"D{i:03d}"
    t=tl[(tl.pr_id==r.id) & tl.created_at.notna()].sort_values("created_at")
    t=pd.concat([t.head(10),t[t.event=="copilot_work_started"].head(4)]).drop_duplicates().sort_values("created_at")
    trace="\n".join(f"{x.created_at}  {x.event}  {x.actor or 'unknown'}" for x in t.itertuples())
    text=str(raw.at[r.id,"title"])+"\n\n"+str(raw.at[r.id,"body"] or "")+"\n\nEarly timeline and work starts (UTC)\n"+trace
    rows.append(dict(id=code,text=text,url=r.html_url))
    key[code]=dict(expected=r.delegator,method=r.delegator_method,weight=r.weight,pr_id=r.id)
form("delegator",rows,key)

lex=pd.read_csv(keys/"semantic_gap_audit_100.csv",keep_default_na=False)
rows=[]
key={}
for r in lex.itertuples():
    rows.append(dict(id=r.audit_id,text=r.text_clean or "[No text remains after cleaning]"))
    key[r.audit_id]=dict(expected=r.lexicon_labels.split("|"),weight=r.weight,stratum=r.stratum,comment_id=r.comment_id)
form("lexicon",rows,key)
print("Two blinded forms created in",out)
