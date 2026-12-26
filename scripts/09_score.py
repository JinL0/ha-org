"""Run with one exported JSON per command. Reject incomplete or mismatched answers."""
import json, sys, re
from pathlib import Path
root=Path(__file__).resolve().parents[1]/"outputs"/"audit"
def ratio(a,b):
    return round(a/b,5) if b else None
def score(form,secret):
    kind=form["kind"]
    answers=form["answers"]
    key=secret["key"]
    if form["version"]!=secret["version"] or answers.keys()!=key.keys():
        raise ValueError("Incomplete or different sample")
    cats="ARCH CONV CORR SEC TEST OTHER".split()
    for id,a in answers.items():
        labels=set(a["labels"])
        if kind=="lexicon":
            valid=labels and labels<=set(cats) and ("OTHER" not in labels or len(labels)==1)
        else:
            valid=a["notes"].strip() and (labels=={"unknown"} or
                (labels=={"identified"} and re.fullmatch("[a-zA-Z0-9-]{1,39}",a["login"])))
        if not valid:
            raise ValueError(f"Check {id}")
    report={}
    if kind=="lexicon":
        for cat in cats:
            data=[(cat in x["expected"], cat in answers[i]["labels"], x["weight"]) for i,x in key.items()]
            result={}
            for mode in ("sample","population_weighted"):
                tp,fp,fn=[sum(w if mode!="sample" else 1 for p,h,w in data if (p,h)==pair)
                          for pair in [(True,True),(True,False),(False,True)]]
                result[mode]=dict(tp=tp,fp=fp,fn=fn,precision=ratio(tp,tp+fp),recall=ratio(tp,tp+fn),f1=ratio(2*tp,2*tp+fp+fn))
            report[cat]=result
    else:
        for method in sorted({r["method"] for r in key.values()})+["population_weighted"]:
            ids=[i for i,r in key.items() if method in (r["method"],"population_weighted")]
            def count(test):
                return sum((key[i]["weight"] if method=="population_weighted" else 1) for i in ids if test(i))
            total=count(lambda i:True)
            known=count(lambda i:"identified" in answers[i]["labels"])
            match=count(lambda i:"identified" in answers[i]["labels"] and answers[i]["login"].lower()==key[i]["expected"].lower())
            report[method]=dict(sample_n=len(ids),total=total,match=match,mismatch=known-match,unknown=total-known,
                                precision_verifiable=ratio(match,known),lower=ratio(match,total),upper=ratio(match+total-known,total))
    return report
if __name__=="__main__":
    f=json.loads(Path(sys.argv[1]).read_text())
    if f["kind"] not in ("lexicon","delegator"): raise ValueError("Unknown audit")
    print(json.dumps(score(f,json.loads((root/(f["kind"]+"_key.json")).read_text())),indent=2))
