import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"DejaVu Serif","font.size":7.5,"axes.spines.top":False,"axes.spines.right":False})
r=json.load(open("results_simple.json")); S=r["summary"]
ms=[("accuracy","Accuracy"),("precision","Precision"),("recall","Recall"),("f1","F1"),("mcc","MCC")]
fig,ax=plt.subplots(figsize=(3.4,2.3)); w=0.26; cols={"Majority":"#9a9a9a","OneR":"#c0782b","Expert":"#1f4e79"}
for i,k in enumerate(["Majority","OneR","Expert"]):
    ax.bar(np.arange(5)+(i-1)*w,[S[k][m][0] for m,_ in ms],w,yerr=[S[k][m][1] for m,_ in ms],capsize=1.2,color=cols[k],label={"Majority":"Majority baseline","OneR":"Algorithm 1: OneR","Expert":"Algorithm 2: Expert"}[k],error_kw={"lw":.6})
ax.set_xticks(range(5)); ax.set_xticklabels([n for _,n in ms]); ax.set_ylim(0,1.25); ax.set_yticks([0,.2,.4,.6,.8,1]); ax.set_ylabel("Mean over 10 splits"); ax.legend(frameon=False,fontsize=6.2,ncol=1,loc="upper left")
fig.tight_layout(); fig.savefig("s_fig1.png",dpi=300)
fig,ax=plt.subplots(figsize=(3.4,2.0)); ab=r["ablation"]; ks=list(ab)
v=[ab[k][0] for k in ks]; ax.bar(ks,v,yerr=[ab[k][1] for k in ks],capsize=1.5,color=["#1f4e79" if x>0 else "#b5483a" for x in v],error_kw={"lw":.6})
ax.axhline(0,color="k",lw=.6); ax.set_ylabel("F1 lost when rule removed")
for i,x in enumerate(v): ax.text(i,x+(0.003 if x>0 else -0.009),f"{x:+.3f}",ha="center",fontsize=6.3)
ax.set_ylim(-0.03,0.045); fig.tight_layout(); fig.savefig("s_fig2.png",dpi=300)
