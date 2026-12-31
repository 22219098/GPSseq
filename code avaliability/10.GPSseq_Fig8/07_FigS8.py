import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def panels(data, out, fitd):
    x = data.threshold
    reference = data.reference.unique().item()
    xlabel = "Top ROI–ROI pairs retained (%)" if fitd else "Top-ranked drugs retained per ROI"
    ref_label = f"{reference}%" if fitd else f"Top {reference}"
    tags = ("b", "c") if fitd else ("f", "g")
    for tag in tags:
        fig, ax = plt.subplots(figsize=(5.1, 3.8))
        ax.axvline(reference, color="0.65", linestyle="--", linewidth=1, zorder=0)
        ax.set_xticks(x)
        if fitd:
            ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.set_xlabel(xlabel)
        ax.margins(x=0.07)
        if tag == tags[0]:
            ax.plot(x, data.rho, "o-", color="#D55E00", lw=1.3, ms=5)
            for threshold, rho in zip(x, data.rho):
                if pd.notna(rho):
                    ax.annotate(f"{rho:.3f}", (threshold, rho), xytext=(0, 7),
                                textcoords="offset points", ha="center", fontsize=9)
            ax.set_ylabel(f"Spearman ρ vs. {ref_label}")
            lower = 0.4 if fitd else 0.5
            if data.rho.notna().any():
                lower = min(lower, data.rho.min() - 0.02)
            ax.set_ylim(lower, 1.08)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
        else:
            for n, color in zip([10, 25, 50], ["#C5BF68", "#B65318", "#851527"]):
                ax.plot(x, data[f"top{n}"], "o-", color=color, ms=5, label=f"Top {n}")
            ax.set_ylim(-0.05, 1.05)
            ax.set_ylabel("Top-k drug retention")
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1, 0.5))
        fig.tight_layout()
        fig.savefig(out / f"FigS8{tag}.pdf")
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("sensitivity", type=Path)
    path = parser.parse_args().sensitivity
    plt.rcParams["pdf.fonttype"] = 42
    for network, table in pd.read_csv(path).groupby("network"):
        panels(table.sort_values("threshold"), path.parent, network == "Positive")
