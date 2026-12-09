"""
Connettogrammi circolari delle tre SC (SC-3T, SC-ULF, SC-AVG).

Genera tre figure, tutte con lo stesso stile grafico e la stessa disposizione
dei nodi, che differiscono solo per il criterio di selezione degli edge:

  1. network_circular.png        top-K edge piu forti per matrice (K fisso)
                                 -> confronta l'organizzazione delle connessioni
                                    forti; NON mostra la density (stesso numero
                                    di archi in tutti i pannelli)
  2. network_circular_all.png    tutti gli edge non-zero
                                 -> il numero di archi riflette la density
  3. network_circular_thr02.png  edge con peso normalizzato >= soglia assoluta
                                 -> il numero di archi riflette quante
                                    connessioni forti contiene ciascuna SC

Le matrici sono dirette (non simmetriche): ogni coppia (i,j) e (j,i) e un edge
distinto. Ogni matrice e normalizzata sul proprio massimo, quindi la soglia
assoluta e relativa alla connessione piu forte di quella matrice.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path
from matplotlib.patches import PathPatch
from matplotlib.collections import PatchCollection

# ------------------------------------------------------------------
# Configurazione
# ------------------------------------------------------------------
BASE = "./LOWFIELD_TVB/HC01/Connectome/"
FILES = {
    "SC-3T":  BASE + "Conn_dirCRBL_3T/weights_3T.txt",
    "SC-ULF": BASE + "SC_dir_hyper/weights_ULF.txt",
    "SC-AVG": BASE + "SC_AVG/weights_AVG.txt",
}
OUTDIR = "."

COLORS = {"SC-3T": "#E69F00", "SC-ULF": "#2CA02C", "SC-AVG": "#56B4E9"}
LABELS_ORDER = ["SC-3T", "SC-ULF", "SC-AVG"]

TOP_EDGES = 300        # figura 1
THRESHOLD = 0.2        # figura 3

FIGSIZE = (9.0, 3.4)
DPI = 300

plt.rcParams.update({"font.size": 8, "axes.titlesize": 9})


# ------------------------------------------------------------------
# Caricamento e preprocessing
# ------------------------------------------------------------------
def load_matrices():
    mats = {}
    for label, path in FILES.items():
        m = np.loadtxt(path)
        np.fill_diagonal(m, 0.0)
        mats[label] = m / m.max()
    return mats


def node_positions(n):
    theta = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.column_stack([np.cos(theta), np.sin(theta)])


# ------------------------------------------------------------------
# Criteri di selezione degli edge
# ------------------------------------------------------------------
def edges_topk(m, k):
    idx = np.argsort(m, axis=None)[::-1][:k]
    i, j = np.unravel_index(idx, m.shape)
    return i, j, m[i, j]


def edges_all(m):
    i, j = np.nonzero(m)
    return i, j, m[i, j]


def edges_threshold(m, thr):
    i, j = np.nonzero(m >= thr)
    return i, j, m[i, j]


# ------------------------------------------------------------------
# Disegno
# ------------------------------------------------------------------
def draw_panel(ax, m, i, j, w, color, xy, bulk=False):
    """
    bulk=False: un PathPatch per edge (poche migliaia di archi, resa migliore).
    bulk=True : PatchCollection unica, necessaria con ~10^4 archi.
    """
    order = np.argsort(w)                 # deboli sotto, forti sopra
    i, j, w = i[order], j[order], w[order]

    verts_list = [[tuple(xy[a]), (0.0, 0.0), tuple(xy[b])] for a, b in zip(i, j)]
    codes = [Path.MOVETO, Path.CURVE3, Path.CURVE3]

    if bulk:
        patches = [PathPatch(Path(v, codes)) for v in verts_list]
        ax.add_collection(PatchCollection(
            patches, match_original=False, facecolor="none",
            edgecolor=color, linewidths=0.12 + 1.0 * w, alpha=0.06))
    else:
        for v, ww in zip(verts_list, w):
            ax.add_patch(PathPatch(
                Path(v, codes), fc="none", ec=color,
                lw=0.3 + 1.4 * ww, alpha=0.15 + 0.55 * ww))

    s = m.sum(0) + m.sum(1)               # strength nodale (in + out)
    ax.scatter(xy[:, 0], xy[:, 1], s=3 + 40 * s / s.max(),
               color="0.25", zorder=3, linewidths=0)

    ax.set_xlim(-1.15, 1.15)
    ax.set_ylim(-1.15, 1.15)
    ax.set_aspect("equal")
    ax.axis("off")


def make_figure(mats, xy, selector, suptitle, filename,
                show_count=True, bulk=False, node_scale=40):
    fig, axes = plt.subplots(1, 3, figsize=FIGSIZE)
    for ax, label in zip(axes, LABELS_ORDER):
        m = mats[label]
        i, j, w = selector(m)
        draw_panel(ax, m, i, j, w, COLORS[label], xy, bulk=bulk)
        ax.set_title(f"{label}\n{len(i)} edges" if show_count else label)
    fig.suptitle(suptitle, y=1.02)
    plt.tight_layout()
    out = OUTDIR + filename
    plt.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print("saved:", out)


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------
if __name__ == "__main__":
    mats = load_matrices()
    N = next(iter(mats.values())).shape[0]
    xy = node_positions(N)

    for label, m in mats.items():
        nz = int((m > 0).sum())
        print(f"{label}: N={N}, non-zero edges={nz}, "
              f"density={nz / (N * (N - 1)) * 100:.1f}%, "
              f"edges >= {THRESHOLD}: {int((m >= THRESHOLD).sum())}")

    # 1. top-K
    make_figure(
        mats, xy,
        selector=lambda m: edges_topk(m, TOP_EDGES),
        suptitle=f"Circular connectogram — {TOP_EDGES} strongest connections",
        filename="network_circular.png",
        show_count=False)

    # 2. tutti gli edge
    make_figure(
        mats, xy,
        selector=edges_all,
        suptitle="Circular connectogram — all non-zero connections",
        filename="network_circular_all.png",
        bulk=True)

    # 3. soglia assoluta
    make_figure(
        mats, xy,
        selector=lambda m: edges_threshold(m, THRESHOLD),
        suptitle=f"Circular connectogram — connections with normalized weight "
                 f"$\\geq$ {THRESHOLD}",
        filename="network_circular_thr02.png")
