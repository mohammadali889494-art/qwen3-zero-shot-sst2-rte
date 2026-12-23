import json, numpy as np, pandas as pd
from collections import Counter
A=json.load(open("results/all_raw_results.json"))
S=["0.6B","1.7B"]
NAMES={"sst2":{0:"neg",1:"pos"},"rte":{0:"ent",1:"not_ent"}}
print("== per prompt: acc, fail rate, acc on parseable, predicted label distribution")
rows=[]
for t in ["sst2","rte"]:
    for s in S:
        blk=A[s][f"{t}_robustness"]; gold=np.array(blk["gold"])
        for k,v in blk.items():
            if not k.endswith("_pred"): continue
            ok=np.array([p is not None for p in v]); c=np.array([p==g for p,g in zip(v,gold)])
            cnt=Counter(("fail" if p is None else NAMES[t][p]) for p in v)
            rows.append(dict(task=t,size=s,prompt=k[:-5],acc=c.mean(),fail=1-ok.mean(),acc_parse=(c[ok].mean() if ok.sum() else np.nan),n_parse=int(ok.sum()),**{f"n_{x}":cnt.get(x,0) for x in ["pos","neg","ent","not_ent","fail"]}))
df=pd.DataFrame(rows); pd.set_option("display.width",250); print(df.round(3).to_string(index=False))
df.to_csv("per_prompt_detail.csv",index=False)
print("\nmean across prompts of acc_parse (excluding NaN)")
print(df.groupby(["task","size"])[["acc","fail","acc_parse"]].agg(["mean","std","min","max"]).round(3))
maj={"sst2":0.5091743,"rte":0.5270758}
print("\nprompts above majority:")
for (t,s),g in df.groupby(["task","size"]): print(t,s,int((g.acc>maj[t]).sum()),"of",len(g))
print("\n== 1.7B chat sst2 failures typology")
x=A["1.7B"]["sst2_chat"]; f=[r for r,p in zip(x["raw"],x["pred"]) if p is None]
c=Counter("neutral" if r.strip().lower().startswith("neutral") else ("sentiment-of" if r.lower().startswith("the sentiment") else "echo/other") for r in f); print(c, len(f))
print(Counter(r[:30] for r in f).most_common(6))
print("\n== length diag: same-items parse failure at 5 tokens")
for s in S:
    for t in ["sst2","rte"]:
        L=A[s][f"{t}_len"]; can=A[s][f"{t}_canonical"]; m=dict(zip(can["idx"],can["pred"])); g=dict(zip(can["idx"],can["gold"]))
        idxs=L["idx"]
        f5=np.mean([m[i] is None for i in idxs]); a5=np.mean([m[i]==g[i] for i in idxs])
        f64=np.mean([p is None for p in L["pred"]]); a64=np.mean([p==g_ for p,g_ in zip(L["pred"],L["gold"])])
        pc=np.array([p is not None for p in L["pred"]]); ap64=np.mean([p==g_ for p,g_,o in zip(L["pred"],L["gold"],pc) if o]) if pc.any() else np.nan
        lat=np.array(L["latency_ms"]); 
        print(s,t,"n",len(idxs),"fail@5",round(f5,3),"acc@5",round(a5,3),"fail@64",round(f64,3),"acc@64",round(a64,3),"accparse@64",round(ap64,3),"lat mean",round(lat.mean()),"sd",round(lat.std(ddof=1)),"ms/token",round(lat.mean()/64,1),"gen",np.mean(L["gen_tokens"]),"prompt",np.mean(L["prompt_tokens"]))
print("\n== efficiency ratios")
e={s:A[s]["efficiency"] for s in S}
nom={"0.6B":0.6e9,"1.7B":1.7e9}
for s in S:
    tot=e[s]["avg_prompt_tokens"]+e[s]["avg_generated_tokens"]; print(s,"flops nominal",2*nom[s]*tot,"counted",e[s]["flops_per_example_estimate"])
print("lat ratio mean",e["1.7B"]["latency_ms_mean"]/e["0.6B"]["latency_ms_mean"],"median",e["1.7B"]["latency_ms_median"]/e["0.6B"]["latency_ms_median"])
print("thr ratio",e["0.6B"]["throughput_examples_per_sec"]/e["1.7B"]["throughput_examples_per_sec"],"vram ratio",e["1.7B"]["peak_vram_gb"]/e["0.6B"]["peak_vram_gb"])
for s,acc in [("0.6B",0.5091743),("1.7B",0.0493119)]:
    print(s,"correct SST-2 answers per second (raw)",e[s]["throughput_examples_per_sec"]*acc)
for s,acc in [("0.6B",0.5080275),("1.7B",0.5768349)]:
    print(s,"correct SST-2 answers per second (chat)",e[s]["throughput_examples_per_sec"]*acc)
# first-trial effect for 0.6B latency (sd large): not available per trial
