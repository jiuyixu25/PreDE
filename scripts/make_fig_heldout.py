#!/usr/bin/env python3
"""Fig. 2: held-out predictions and closed-loop outcomes, drawn from the tables in data/.

Usage:  python scripts/make_fig_heldout.py [--out figures/fig_heldout]

Configurations are ordered by offline deviation within each panel; marker shape
is the recorded decision, shading marks the decision regions, bars are marginal
95% Wilson intervals, and labels are the observed success rates in percent.
Rows with a pre-specified seed-196 replicate are plotted with pooled counts.
"""
import argparse, csv, math, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from prede import label  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=os.path.join(ROOT, "figures", "fig_heldout"))
args = ap.parse_args()
os.makedirs(os.path.dirname(args.out), exist_ok=True)

plt.rcParams.update({"font.size":6.5,"font.family":"serif","font.serif":["Times New Roman","Nimbus Roman","DejaVu Serif"],
 "mathtext.fontset":"stix","pdf.fonttype":42,"ps.fonttype":42,"axes.linewidth":0.5,"xtick.major.width":0.5,"ytick.major.width":0.5})
K="#1a1a1a"
TAG={"acceptable":"A","degraded":"D","unresolved":"U"}

def read(name):
    with open(os.path.join(ROOT, "data", name), newline="") as f:
        return list(csv.DictReader(f))

ref = {int(r["seed"]): (int(r["successes"]), int(r["episodes"])) for r in read("cosmos_heldout_reference.csv")}
COS = []
for r in read("cosmos_heldout.csv"):
    k, n = int(r["seed195_successes"]), int(r["seed195_episodes"]); rk, rn = ref[195]
    if r["seed196_successes"]:
        k += int(r["seed196_successes"]); n += int(r["seed196_episodes"]); rk += ref[196][0]; rn += ref[196][1]
    COS.append((r["config"], float(r["deviation"]), r["decision_recorded"], k, n, TAG[label(rk, rn, k, n)]))
COS.sort(key=lambda d: d[1])
u = read("uva_heldout_reference.csv")[0]
urk, urn = int(u["batch0_successes"]) + int(u["batch1_successes"]), 2 * int(u["episodes_per_batch"])
UVA = []
for r in read("uva_heldout.csv"):
    k = int(r["batch0_successes"]) + int(r["batch1_successes"]); n = 2 * int(r["episodes_per_batch"])
    UVA.append((r["config"], float(r["deviation"]), r["decision_recorded"], k, n, TAG[label(urk, urn, k, n)]))
UVA.sort(key=lambda d: d[1])
PANELS=[("(a) Cosmos Policy, 20 held-out candidates",COS,"#3b5b92",[(97.0,"bf16  97")]),
        ("(b) UVA, 8 held-out candidates",UVA,"#b5651d",[(100*urk/urn,f"bf16  {round(100*urk/urn)}")])]
MK={"accept":"o","reject":"*","defer":"s"}; MS={"accept":3.8,"reject":6.5,"defer":3.6}
BG={"accept":"white","defer":"0.90","reject":"0.78"}
def wilson(k,n,z=1.96):
    p=k/n; d=1+z*z/n; c=p+z*z/(2*n); h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n)); return (c-h)/d,(c+h)/d

fig=plt.figure(figsize=(7.05,2.5))
widths=[len(p[1]) for p in PANELS]; tot=sum(widths); left=0.055; right=0.995; gap=0.035; span=right-left-2*gap; x=left
axes=[]
for (title,data,col,refs),w in zip(PANELS,widths):
    ax=fig.add_axes([x,0.27,span*w/tot,0.62]); x+=span*w/tot+gap; axes.append(ax)
    n=len(data); ax.set_xlim(-0.6,n-0.4); ax.set_ylim(-6,110)
    # decision bands (contiguous because x is ordered by deviation)
    i=0
    while i<n:
        j=i
        while j+1<n and data[j+1][2]==data[i][2]: j+=1
        ax.axvspan(i-0.5,j+0.5,color=BG[data[i][2]],lw=0,zorder=0); i=j+1
    for y,lab in refs:
        ax.axhline(y,color=K,lw=0.6,ls=(0,(3,2)),zorder=1)
    if len(refs)==1: ax.text(n-0.45,refs[0][0]+2.5,refs[0][1],fontsize=5.4,ha="right",va="bottom",color=K)
    else: ax.text(n-0.45,refs[0][0]-26,"bf16 97/100 (n=100 rows)\npooled bf16 196/200 (n=200 rows)",fontsize=4.8,ha="right",va="top",color=K,linespacing=1.2)
    for k,(name,dev,decn,s,nn,lab) in enumerate(data):
        y=100*s/nn; lo,hi=wilson(s,nn)
        ax.errorbar(k,y,yerr=[[y-100*lo],[100*hi-y]],fmt="none",ecolor="0.3",elinewidth=0.9,capsize=2.2,capthick=0.9,zorder=2)
        ax.plot(k,y,marker=MK[decn],ms=MS[decn],mfc=col,mec=K,mew=0.5,ls="none",zorder=4)
        off=[-9,-16][k%2] if y>50 else 9
        ax.annotate(f"{y:.1f}".removesuffix(".0"),(k,y),xytext=(0,off),textcoords="offset points",ha="center",va="top" if y>50 else "bottom",fontsize=5.4,color=K,zorder=5)
    ax.set_xticks(range(n)); ax.set_xticklabels([d[0] for d in data],rotation=50,ha="right",fontsize=5.6,rotation_mode="anchor")
    ax.set_yticks([0,25,50,75,100]); ax.tick_params(length=2,pad=1.5)
    for sp in ("top","right"): ax.spines[sp].set_visible(False)
    ax.set_title(title,fontsize=6.8,loc="left",pad=3)
axes[0].set_ylabel("closed-loop success (%)",fontsize=6.2,labelpad=2)
for ax in axes[1:]: ax.set_yticklabels([])
# shared legends: decisions (shapes) and background bands
h=[Line2D([],[],marker="o",ms=4.2,mfc="0.5",mec=K,mew=0.5,ls="none",label="accept"),
   Line2D([],[],marker="s",ms=4.0,mfc="0.5",mec=K,mew=0.5,ls="none",label="defer"),
   Line2D([],[],marker="*",ms=7.0,mfc="0.5",mec=K,mew=0.5,ls="none",label="reject"),
   Line2D([],[],color="0.3",lw=0.9,marker="_",ms=5,mew=0.9,label="95% Wilson interval"),
   Line2D([],[],color=K,lw=0.6,ls=(0,(3,2)),label="bf16 reference")]
fig.legend(handles=h,loc="lower center",ncol=5,frameon=False,fontsize=6.0,bbox_to_anchor=(0.5,-0.005),handletextpad=0.5,columnspacing=1.4)
for ext in ("pdf","png"): fig.savefig(f"{args.out}.{ext}",bbox_inches="tight",pad_inches=0.02,dpi=230 if ext=="png" else None)
print(f"saved {args.out}.pdf/.png")
