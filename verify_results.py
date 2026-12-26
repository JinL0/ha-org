from pathlib import Path
import json,math
def read(path):
    return json.loads(Path(path).read_text())
for stem in ["crosscheck","cutoff"]:
    assert read("expected/"+stem+".json")==read("outputs/"+stem+".json")
for file in ["devin.csv","participation.csv"]:
    assert Path("expected",file).read_text()==Path("outputs",file).read_text()
s=read("outputs/phase2_semantic_gap.json")
s.update(primary=s["rejection_models"]["non_delegator_feedback_only"],pooled=s["rejection_models"]["main"])
def verify(old,new):
    for k,x in old.items():
        if isinstance(x,dict):verify(x,new[k])
        elif isinstance(x,float):assert math.isclose(x,new[k],rel_tol=1e-5,abs_tol=1e-7),k
        else:assert x==new[k],k
verify(read("expected/models.json"),s)
for kind in ["delegator","lexicon"]:
    assert len(read(f"outputs/audit/{kind}_key.json")["key"])==100
a=read("outputs/figure_data.json")["fig3a"]
for agent in a["Neither"]:
    assert math.isclose(sum(g[agent] for g in a.values()),1)
print("Verified audit samples, models, participation, cutoff, Figure 3a and Listing 2")
