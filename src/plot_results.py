"""Plot the benchmark CSV: one figure per experiment (mean +/- std of total time over repeats).
Usage: python plot_results.py results/scaling_123.csv [out_dir]"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

df = pd.read_csv(sys.argv[1])
out = Path(sys.argv[2] if len(sys.argv) > 2 else "figures")
out.mkdir(exist_ok=True)
x_col = {"cores": "cores", "shuffle_partitions": "shuffle_partitions", "repartition": "repartition",
         "data_size": "rows", "format": "format"}
for name, col in x_col.items():
    d = df[df.label == name]
    if d.empty:
        continue
    g = d.groupby(col)[["read_s", "fit_s", "total_s"]].agg(["mean", "std"]).sort_index()
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    if name == "format":
        ax.bar(g.index.astype(str), g[("total_s", "mean")], yerr=g[("total_s", "std")].fillna(0))
    else:
        ax.errorbar(g.index, g[("total_s", "mean")], yerr=g[("total_s", "std")].fillna(0), marker="o", label="total")
        ax.plot(g.index, g[("fit_s", "mean")], marker="s", ls="--", label="model fit")
        ax.legend()
        if name in ("cores", "data_size"):
            ax.set_xscale("log", base=2 if name == "cores" else 10)
    ax.set_xlabel(col)
    ax.set_ylabel("seconds")
    ax.set_title(f"Run time vs {col}")
    fig.tight_layout()
    fig.savefig(out / f"{name}.png", dpi=200)
    if name == "cores":
        base = g[("total_s", "mean")].iloc[0]
        print("speedup vs 1 core:", (base / g[("total_s", "mean")]).round(2).to_dict())
print("figures in", out)
