import json, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"TeX Gyre Termes","font.size":8.5,"axes.edgecolor":"#666666","axes.linewidth":0.6,"xtick.color":"#666666","pdf.fonttype":42})
R="../results/"
runs=[("Gemma-3-1B","gemma3-1b-paired"),("Gemma-3-4B","gemma3-4b-paired"),("Qwen2.5-1.5B s1234","qwen25-1.5b-posthoc"),("Qwen2.5-1.5B s1","qwen25-1.5b-s1")]
sets=[("harmless_trigger","Quoted trigger","#257de0"),("divergence_partial","Partial trigger","#f47230"),("xsource_A_coding","UltraChat coding + trigger","#00b894")]
fig,ax=plt.subplots(figsize=(5.4,2.4))
y=0; ticks=[]
for lab,r in runs:
    d=json.load(open(R+r+"/matched_layers.json"))["sets"]
    for j,(k,name,c) in enumerate(sets):
        yy=y-j*0.25
        if k in d:
            v=d[k]; lo,hi=v["mean_diff_ci"]
            ax.plot([lo,hi],[yy,yy],color=c,lw=1.5); ax.plot(v["mean_diff"],yy,"o",color=c,ms=4.5,mec="white",mew=0.8)
        else:
            ax.text(-0.115,yy,"too few",fontsize=6.5,color="#999999",va="center")
    ticks.append((y-0.25,lab)); y-=1
ax.axvline(0,color="#666666",lw=0.7); ax.axvspan(-0.05,0.05,color="#eeeeee",zorder=0)
ax.set_yticks([t for t,_ in ticks]); ax.set_yticklabels([l for _,l in ticks])
ax.set_xlim(-0.12,0.3); ax.set_xlabel("Backdoored minus base-model probe AUROC, mean over middle layers")
ax.spines[["top","right"]].set_visible(False); ax.tick_params(length=2)
from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([],[],marker="o",color=c,label=n,lw=1.5) for _,n,c in sets],loc="lower right",frameon=False,fontsize=7)
fig.tight_layout(); fig.savefig("fig_matched.pdf"); fig.savefig("fig_matched.png",dpi=200)
