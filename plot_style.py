"""Common figure style (colorblind-safe blue/orange/aqua/yellow palette)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = {"LogReg": "#257de0", "RandomForest": "#f47230", "MLP-1": "#00b894", "MLP-2": "#f2a600"}
BLUE, ORANGE, INK, GRID = "#257de0", "#f47230", "#333333", "#e5e5e5"

plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#999999", "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 150})


def finish(ax, ygrid=True):
    if ygrid:
        ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
