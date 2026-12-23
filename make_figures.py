import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"serif","font.size":8,"axes.spines.top":False,"axes.spines.right":False})
A=json.load(open("results/all_raw_results.json"))
B,O="#257de0","#f47230"; col={"0.6B":B,"1.7B":O}
maj={"sst2":0.5092,"rte":0.5271}
def corr(x): return np.array([p==g for p,g in zip(x["pred"],x["gold"])])
def ci(c,seed=42):
    r=np.random.default_rng(seed); v=[c[r.integers(0,len(c),len(c))].mean() for _ in range(2000)]; return np.percentile(v,[2.5,97.5])
# Fig A: raw vs chat
fig,ax=plt.subplots(1,2,figsize=(3.4,2.3),sharey=True)
for a_,(t,ti) in zip(ax,[("sst2","SST-2"),("rte","RTE")]):
    for j,s_ in enumerate(["0.6B","1.7B"]):
        for i,cond in enumerate(["canonical","chat"]):
            c=corr(A[s_][f"{t}_{cond}"]); m=c.mean(); lo,hi=ci(c); x=i+(j-0.5)*0.38
            a_.bar(x,m,0.34,color=col[s_],label=f"Qwen3-{s_}" if (t=="sst2" and i==0) else None)
            a_.errorbar(x,m,yerr=[[m-lo],[hi-m]],color="#191919",lw=0.8,capsize=1.5)
            a_.text(x,hi+0.02,f"{m:.2f}",ha="center",fontsize=6)
    a_.axhline(maj[t],color="#666",ls="--",lw=0.8); a_.set_xticks([0,1]); a_.set_xticklabels(["Raw","Chat"]); a_.set_title(ti,fontsize=8); a_.set_ylim(0,1)
ax[0].set_ylabel("Accuracy")
h,l=ax[0].get_legend_handles_labels(); fig.legend(h,l,frameon=False,fontsize=6.5,loc="lower center",ncol=2)
plt.tight_layout(rect=(0,0.07,1,1)); plt.savefig("fig_raw_chat.png",dpi=300); plt.close()
# Fig B: prompt sensitivity
fig,ax=plt.subplots(1,2,figsize=(3.4,2.3))
for a,(t,ti) in zip(ax,[("sst2","SST-2"),("rte","RTE")]):
    names=[k[:-5] for k in A["0.6B"][f"{t}_robustness"] if k.endswith("_pred")]
    lab=[n.replace("paraphrase_","P-").replace("canonical","Canon.").replace("label_swapped","Swap") for n in names]
    y=np.arange(len(names))[::-1]
    for s,off in [("0.6B",0.12),("1.7B",-0.12)]:
        blk=A[s][f"{t}_robustness"]; g=np.array(blk["gold"])
        acc=[np.mean([p==q for p,q in zip(blk[n+"_pred"],g)]) for n in names]
        a.scatter(acc,y+off,s=14,color=col[s],label=s,zorder=3,edgecolor="white",lw=0.5)
    a.axvline(maj[t],color="#666",ls="--",lw=0.8); a.set_yticks(y); a.set_yticklabels(lab); a.set_xlim(0,1); a.set_title(ti,fontsize=8); a.set_xlabel("Accuracy"); a.grid(axis="x",color="#e5e5e5",lw=0.5,zorder=0)
ax[1].legend(frameon=False,fontsize=6.5,loc="lower right")
plt.tight_layout(); plt.savefig("fig_prompts.png",dpi=300); plt.close()
