"""Plot the independent comparisons. Run python -m benchmarks.plot_scatter."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np


def main():
    base = Path(__file__).resolve().parent
    report = json.loads((base/"linear_reference.json").read_text(encoding="utf8"))
    values = report["held_out"]
    specs = [
        ("legacy", "v1.0 lognormal", "#465368", "o"),
        ("half_cauchy_0.4", "Half-Cauchy", "#007774", "D"),
        ("lognormal_0.4_wide", "Wider lognormal", "#b14a16", "s"),
    ]
    fig, axes = plt.subplots(1,2,figsize=(11,5.1))
    fig.subplots_adjust(left=.085, right=.97, bottom=.235, top=.685, wspace=.26)
    fig.text(.055,.909,"Scatter recovery improves near zero, with a cost at 0.10",
             weight="bold",size=18,color="#192d41")
    fig.text(.055,.846,"1,000 matched simulations per level   /   40 observations   /   measurement SD 0.10   /   prior median 0.40",
             color="#425469",size=10.5)
    x = np.arange(len(values))
    for j, (ax, metric, title) in enumerate(zip(
        axes, ("rmse", "coverage"), ("Scatter RMSE   ·   lower is better","Local interval coverage   ·   target 95%")
    )):
        ax.set_title(title,loc="left",color="#192d41",weight="bold",pad=13,fontsize=11)
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#dbe3e9",lw=.75)
        ax.spines[:].set_visible(False)
        ax.tick_params(axis="both",colors="#425469",length=0,pad=7,labelsize=9)
        ax.set_xlabel("True intrinsic scatter",labelpad=9,fontsize=10,color="#425469")
        ax.set_xticks(x,[f"{float(s):.2f}" for s in values])
        ax.set_xlim(-.5,len(x)-.5)
        if j:
            ax.set_ylim(-.04,1.05)
            ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
            ax.axhline(.95, color="#172e41",lw=1,ls=(0,(4,3)),zorder=1)
        else:
            ax.set_ylim(0,.056)
        for i,(key,label,color,marker) in enumerate(specs):
            y = np.array([row[key]["log_map"][metric] for row in values.values()])
            ax.scatter(x+(i-1)*.18,y,s=39,marker=marker,color=color,linewidths=0,zorder=3)
    handles = [Line2D([],[],color=c,marker=mark,ms=7,lw=0,label=name) for _,name,c,mark in specs]
    fig.legend(handles=handles,loc="upper left",bbox_to_anchor=(.048,.829),ncol=3,
               frameon=False,handletextpad=.3,columnspacing=2,fontsize=10)
    fig.text(.055,.042,"At zero, a local interval covers the truth only when it reaches a nonphysical lower endpoint.",
             color="#425469",fontsize=10)
    out=base.parent/"docs/assets/scatter-priors.svg"
    with plt.rc_context({"svg.hashsalt":"astrafit-scatter"}):
        fig.savefig(out,metadata={"Date":None})
    # Keep the generated paths stable across platform line endings.
    lines = out.read_text(encoding="utf-8").splitlines()
    out.write_text("".join(line.rstrip() + "\n" for line in lines),
                   encoding="utf-8", newline="\n")
    plt.close(fig)


if __name__=="__main__":
    main()
