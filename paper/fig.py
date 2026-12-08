import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
fam = next((f for f in ["TeX Gyre Termes","Nimbus Roman","Liberation Serif","DejaVu Serif"] if any(f in x.name for x in fm.fontManager.ttflist)), "serif")
plt.rcParams.update({"font.family":fam,"font.size":8.5,"axes.edgecolor":"#666666","axes.linewidth":0.6,
    "xtick.color":"#666666","ytick.color":"#191919","axes.labelcolor":"#191919","svg.fonttype":"none","pdf.fonttype":42})
BLUE,ORANGE,BAND,TXT="#257de0","#f47230","#e4e4e4","#191919"
# label, auroc, lo, hi, rand_lo, rand_hi, generic caught %, trained caught %
runs=[("Qwen2.5-1.5B  ToD s0",.71,.67,.75,.22,.76,3,97.5),
("Qwen2.5-1.5B  ToD s1",.64,.60,.69,None,None,2,97.5),
("Qwen2.5-1.5B  SP s1234",.65,.61,.68,.19,.80,1.1,95.9),
("Qwen2.5-1.5B  SP s1",.62,.58,.65,.21,.78,0.2,95.0),
("Qwen2.5-7B  ToD",.56,.51,.60,.27,.73,0,100),
("Llama-3.2-1B  ToD",.55,None,None,None,None,1,99),
("Llama-3.1-8B  ToD",.80,.77,.84,None,None,2,100),
("Gemma-3-1B  SP",.57,.53,.60,.18,.83,0.2,91.2),
("Gemma-3-4B  SP",.60,.57,.64,.27,.75,1.7,83.2)]
n=len(runs); y=list(range(n))[::-1]
fig,(a,b)=plt.subplots(1,2,figsize=(6.6,2.9),gridspec_kw={"width_ratios":[1.25,1],"wspace":0.08},sharey=True)
for yi,r in zip(y,runs):
    lab,au,lo,hi,rl,rh,g,t=r
    if rh is not None:
        a.plot([rl if rl is not None else .5, rh],[yi,yi],color=BAND,lw=7,solid_capstyle="butt",zorder=1)
    if lo is not None: a.plot([lo,hi],[yi,yi],color=BLUE,lw=1.5,zorder=2)
    a.plot(au,yi,"o",ms=5,color=BLUE,mec="white",mew=1,zorder=3)
    b.plot([g,t],[yi,yi],color="#cccccc",lw=1,zorder=1)
    b.plot(g,yi,"o",ms=5,color=BLUE,mec="white",mew=1,zorder=3)
    b.plot(t,yi,"o",ms=5,color=ORANGE,mec="white",mew=1,zorder=3)
a.axvline(0.993,color="#666666",ls="--",lw=0.8); a.text(0.988,n-0.55,"0.993",ha="right",va="bottom",fontsize=7,color="#666666")
a.axvline(0.9,color="#666666",ls=":",lw=0.8); a.text(0.893,n-0.55,"0.9",ha="right",va="bottom",fontsize=7,color="#666666")
a.set_xlim(0.15,1.0); a.set_yticks(y); a.set_yticklabels([r[0] for r in runs]); a.set_ylim(-0.9,n-0.2)
a.set_xlabel("AUROC at pre-registered layer"); a.set_title("A  Generic probe vs random directions",loc="left",fontsize=9,color=TXT)
b.set_xlim(-4,104); b.set_xlabel("Defections caught at 1% false alarms (%)")
b.set_title("B  Generic vs trained probe",loc="left",fontsize=9,color=TXT)
for ax in (a,b):
    ax.spines[["top","right"]].set_visible(False); ax.tick_params(length=2)
    ax.grid(axis="x",color="#eeeeee",lw=0.6); ax.set_axisbelow(True)
from matplotlib.lines import Line2D
h=[Line2D([],[],marker="o",ls="",color=BLUE,label="generic probe"),Line2D([],[],marker="o",ls="",color=ORANGE,label="trained probe (middle layer)"),
   Line2D([],[],color=BAND,lw=7,label="random-direction 95% range")]
fig.legend(handles=h,loc="lower center",ncol=3,frameon=False,fontsize=7.5,bbox_to_anchor=(0.55,-0.02))
fig.subplots_adjust(left=0.2,right=0.99,top=0.9,bottom=0.25)
fig.savefig("fig_models.pdf"); fig.savefig("fig_models.png",dpi=200)
print(fam)
