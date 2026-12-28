"""Plot held-out scatter recovery from a linear_reference report."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np


def plot(report, out):
    settings = report["settings"]
    values = report["held_out"]
    first, last = settings["held_out_seeds"]
    level = settings["level"]
    specs = [
        ("legacy", "Lognormal (0.4, 1)", "#465368", "o"),
        ("half_cauchy_0.4", "Half-Cauchy", "#007774", "D"),
        ("lognormal_0.4_wide", "Wider lognormal", "#b14a16", "s"),
    ]
    fig, axes = plt.subplots(1,2,figsize=(11,5.1))
    fig.subplots_adjust(left=.085, right=.97, bottom=.235, top=.685, wspace=.26)
    fig.text(.055,.909,"How the scatter prior affects error and interval coverage",
             weight="bold",size=18,color="#192d41")
    fig.text(.055,.846,f"{last-first+1:,} matched simulations per level   /   "
             f"{settings['n']} observations   /   measurement SD {settings['measurement_sd']:.2f}   /   prior median 0.40",
             color="#425469",size=10.5)
    x = np.arange(len(values))
    for j, (ax, metric, title) in enumerate(zip(
        axes, ("rmse", "coverage"), ("Scatter RMSE   ·   lower is better",f"Local interval coverage   ·   target {level:.0%}")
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
            ax.axhline(level, color="#172e41",lw=1,ls=(0,(4,3)),zorder=1)
        for i,(key,label,color,marker) in enumerate(specs):
            y = np.array([row[key]["log_map"][metric] for row in values.values()])
            ax.scatter(x+(i-1)*.18,y,s=39,marker=marker,color=color,linewidths=0,zorder=3)
        if not j:
            ax.set_ylim(bottom=0)
    handles = [Line2D([],[],color=c,marker=mark,ms=7,lw=0,label=name) for _,name,c,mark in specs]
    fig.legend(handles=handles,loc="upper left",bbox_to_anchor=(.048,.829),ncol=3,
               frameon=False,handletextpad=.3,columnspacing=2,fontsize=10)
    fig.text(.055,.042,"At zero, a local interval covers the truth only when it reaches a nonphysical lower endpoint.",
             color="#425469",fontsize=10)
    with plt.rc_context({"svg.hashsalt":"astrafit-scatter"}):
        fig.savefig(out,metadata={"Date":None})
    # Keep the generated paths stable across platform line endings.
    lines = out.read_text(encoding="utf-8").splitlines()
    out.write_text("".join(line.rstrip() + "\n" for line in lines),
                   encoding="utf-8", newline="\n")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="JSON from benchmarks.linear_reference")
    parser.add_argument("--output", required=True, type=Path, help="New SVG file")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".svg" or args.output.exists():
        parser.error("Choose an unused .svg output path")
    plot(json.loads(args.input.read_text(encoding="utf8")), args.output)


if __name__ == "__main__":
    main()
