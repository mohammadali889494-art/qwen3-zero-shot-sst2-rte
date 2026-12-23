import json, re, numpy as np, pandas as pd
from collections import Counter
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.proportion import proportions_ztest
from statsmodels.stats.multitest import multipletests
A=json.load(open("results/all_raw_results.json"))
S=["0.6B","1.7B"]
def corr(x): return np.array([p==g for p,g in zip(x["pred"],x["gold"])])
def boot(c,n=2000,seed=42):
    rng=np.random.default_rng(seed); n_=len(c)
    v=[c[rng.integers(0,n_,n_)].mean() for _ in range(n)]
    return np.percentile(v,2.5),np.percentile(v,97.5)
maj={"sst2":None,"rte":None}
for t in ["sst2","rte"]:
    g=np.array(A["0.6B"][f"{t}_canonical"]["gold"]); maj[t]=max(g.mean(),1-g.mean())
print("majority",maj)
out={}
print("\n== accuracy table, raw vs chat")
for t in ["sst2","rte"]:
    for s in S:
        for cond in ["canonical","chat"]:
            x=A[s][f"{t}_{cond}"]; c=corr(x); n=len(c)
            fail=np.mean([p is None for p in x["pred"]]); nf=sum(p is None for p in x["pred"])
            parse=[p is not None for p in x["pred"]]
            accp=c[np.array(parse)].mean() if sum(parse) else np.nan
            best=(c.sum()+nf)/n
            lo,hi=boot(c)
            z,p=proportions_ztest(c.sum(),n,maj[t],alternative="larger")
            predpos=np.mean([p==1 for p in x["pred"] if p is not None]) if sum(parse) else np.nan
            print(f"{t} {s} {cond}: n={n} acc={c.mean():.4f} CI[{lo:.3f},{hi:.3f}] fail={nf} ({fail:.4f}) accParse={accp:.4f} best={best:.4f} z={z:.2f} p={p:.4g} share_pred1_among_parsed={predpos:.4f}")
print("\n== McNemar chat 0.6B vs 1.7B")
rows=[]
for t in ["sst2","rte"]:
    for cond in ["canonical","chat"]:
        a=corr(A["0.6B"][f"{t}_{cond}"]); b=corr(A["1.7B"][f"{t}_{cond}"])
        both=(a&b).sum(); ao=(a&~b).sum(); bo=(~a&b).sum(); neither=(~a&~b).sum()
        r=mcnemar([[both,ao],[bo,neither]],exact=False,correction=True)
        rows.append((t,cond,ao,bo,r.statistic,r.pvalue)); print(t,cond,"0.6B-only",ao,"1.7B-only",bo,"chi2",round(r.statistic,2),"p",r.pvalue)
print("\n== raw vs chat within model (McNemar)")
for t in ["sst2","rte"]:
    for s in S:
        a=corr(A[s][f"{t}_canonical"]); b=corr(A[s][f"{t}_chat"])
        ao=(a&~b).sum(); bo=(~a&b).sum()
        r=mcnemar([[(a&b).sum(),ao],[bo,(~a&~b).sum()]],exact=False,correction=True)
        print(t,s,"raw-only",ao,"chat-only",bo,"chi2",round(r.statistic,2),"p",r.pvalue)
print("\n== typology of parse failures (canonical raw and chat)")
def typ(raw):
    t=raw.strip().lower()
    if t=="": return "empty"
    if "<think" in t or "</think" in t: return "think_tag"
    if "positive" in t and "negative" in t: return "both_labels"
    if "not_entailment" in t or "not entailment" in t: return "label"
    if "entailment" in t or "positive" in t or "negative" in t: return "label"
    if re.match(r"^[\W_]*$",t): return "punct"
    return "other_text"
for t in ["sst2","rte"]:
    for s in S:
        for cond in ["canonical","chat"]:
            x=A[s][f"{t}_{cond}"]
            fails=[r for r,p in zip(x["raw"],x["pred"]) if p is None]
            print(t,s,cond,len(fails),Counter(typ(r) for r in fails).most_common())
            print("   examples:",[r[:50] for r in fails[:4]])
print("\n== predictions distribution (all items, None as 'fail')")
for t,names in [("sst2",{0:"neg",1:"pos"}),("rte",{0:"ent",1:"not_ent"})]:
    for s in S:
        for cond in ["canonical","chat"]:
            x=A[s][f"{t}_{cond}"]; c=Counter(("fail" if p is None else names[p]) for p in x["pred"]); print(t,s,cond,dict(c))
print("\n== first token of 1.7B sst2 canonical raw outputs")
x=A["1.7B"]["sst2_canonical"]; print(Counter(r.strip().split()[0].lower().strip('.,:"') if r.strip() else "" for r in x["raw"]).most_common(8))
print([r for r in x["raw"][:6]])
print("1.7B chat sst2 fails sample:",[r for r,p in zip(A["1.7B"]["sst2_chat"]["raw"],A["1.7B"]["sst2_chat"]["pred"]) if p is None][:6])
print("1.7B chat rte sample", Counter(A["1.7B"]["rte_chat"]["raw"]).most_common(4))
