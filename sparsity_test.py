"""
Sparsity analysis for structural connectomes (BDT/3T, BDTLR/ULF, BDTnoMRI/AVG)

D1  - Network density (donut charts) — descriptive
D2  - Proportion of edges in [0.2-0.4) range (bar plot) — DESCRIPTIVE ONLY, no test
D3  - Kruskal-Wallis omnibus test, restricted to [0.2-0.4) weight range
D2.1- Violin plot of edge-weight distribution within [0.2-0.4), with Dunn's
      post-hoc (Bonferroni-corrected) — the pairwise counterpart of D3
Diagnostic - Pairwise Kruskal-Wallis (uncorrected), for comparison with Dunn
             only — NOT for publication

Matrices are directed (SC not symmetric) — all off-diagonal entries are used.
"""

import zipfile
import io
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import kruskal, mannwhitneyu
from itertools import combinations

try:
    import scikit_posthocs as sp
    HAS_POSTHOC = True
except ImportError:
    HAS_POSTHOC = False
    print("scikit-posthocs not installed — run `pip install scikit-posthocs --break-system-packages` "
          "for Dunn's post-hoc. Falling back to pairwise Mann-Whitney U with Bonferroni correction.")

# ------------------------------------------------------------------
# 1. Paths
# ------------------------------------------------------------------
BASE_DIR = "./LOWFIELD_TVB/HC01/Connectome/"

FILES = {
    "3T (BDT)":       BASE_DIR + "Conn_dirCRBL_3T.zip",
    "ULF (BDTLR)":    BASE_DIR + "SC_dir_hyper.zip",
    "AVG (BDTnoMRI)": BASE_DIR + "SC_AVG.zip",
}

REGION_LABELS_PATH = "../regions_labels.txt"  # optional, not required below

COLORS = {
    "3T (BDT)":       "#E69F00",  # orange
    "ULF (BDTLR)":    "#2CA02C",  # green
    "AVG (BDTnoMRI)": "#56B4E9",  # light blue / azzurro
}
LABELS_ORDER = ["3T (BDT)", "ULF (BDTLR)", "AVG (BDTnoMRI)"]

# ------------------------------------------------------------------
# 2. Loading helpers
# ------------------------------------------------------------------
def load_weights_from_zip(zip_path, weights_filename="weigths.txt"):
    """Extract and load the SC weight matrix from a zip archive."""
    with zipfile.ZipFile(zip_path, "r") as z:
        names = z.namelist()
        target = None
        for n in names:
            if n.lower().endswith(weights_filename.lower()) or n.lower().endswith("weights.txt"):
                target = n
                break
        if target is None:
            raise FileNotFoundError(f"No weights file found in {zip_path}. Contents: {names}")
        with z.open(target) as f:
            data = np.loadtxt(io.TextIOWrapper(f))
    return data

def get_offdiagonal(mat):
    """All off-diagonal entries — correct for directed (non-symmetric) matrices."""
    n = mat.shape[0]
    mask = ~np.eye(n, dtype=bool)
    return mat[mask]

# ------------------------------------------------------------------
# 3. Load and preprocess
# ------------------------------------------------------------------
matrices = {label: load_weights_from_zip(path) for label, path in FILES.items()}

for label, mat in matrices.items():
    print(f"{label}: shape = {mat.shape}, max = {mat.max():.4f}, "
          f"symmetric = {np.allclose(mat, mat.T)}")

edges = {}
edges_norm = {}
for label, mat in matrices.items():
    e = get_offdiagonal(mat)
    edges[label] = e
    edges_norm[label] = e / e.max() if e.max() > 0 else e

nonzero_dists = {label: e[e > 0] for label, e in edges_norm.items()}

pairs = list(combinations(LABELS_ORDER, 2))

# ------------------------------------------------------------------
# 4. Bracket function — stars only, no numeric value annotation
# ------------------------------------------------------------------
def add_sig_brackets(ax, pvals, x_positions, y_data_max):
    """
    pvals: dict {(labelA, labelB): p_value}
    x_positions: dict {label: x_coordinate}
    y_data_max: max bar/violin height, same units as the axis
    """
    sig_pairs = [(pair, p) for pair, p in pvals.items() if p < 0.05]
    sig_pairs.sort(key=lambda item: abs(x_positions[item[0][0]] - x_positions[item[0][1]]))

    y_range = y_data_max if y_data_max > 0 else 1
    step = y_range * 0.12
    base = y_data_max * 1.08
    tick_h = y_range * 0.03

    for level, ((a, b), p) in enumerate(sig_pairs):
        x1, x2 = x_positions[a], x_positions[b]
        y = base + level * step
        stars = "***" if p < 0.001 else "**" if p < 0.01 else "*"
        ax.plot([x1, x1, x2, x2], [y, y + tick_h, y + tick_h, y], lw=1.2, c="k")
        ax.text((x1 + x2) / 2, y + tick_h * 1.3, stars, ha="center", va="bottom", fontsize=11)

    top = base + len(sig_pairs) * step + step
    ax.set_ylim(top=max(ax.get_ylim()[1], top))

# ------------------------------------------------------------------
# 5. PANEL D1 — Network density (donut charts)
#    Question: how dense is each matrix overall?
# ------------------------------------------------------------------
density = {label: np.mean(e > 0) for label, e in edges.items()}

print("\n--- Network density (D1), directed ---")
for label, d in density.items():
    print(f"{label}: {d*100:.2f}%")

fig_d1, axes_d1 = plt.subplots(1, 3, figsize=(9, 3.2))
for ax, label in zip(axes_d1, LABELS_ORDER):
    d = density[label]
    ax.pie(
        [d, 1 - d],
        colors=[COLORS[label], "#EAEAEA"],
        startangle=90,
        counterclock=False,
        wedgeprops=dict(width=0.35, edgecolor="white")
    )
    ax.set_title(f"{label}\n{d*100:.1f}%", fontsize=10)
fig_d1.suptitle("D1 — Network density", y=1.05)
plt.tight_layout()
plt.savefig("panelD1_density_donut.png", dpi=300, bbox_inches="tight")

# ------------------------------------------------------------------
# 6. PANEL D2 — Proportion of edges in [0.2-0.4), bar plot
#    Question: what % of each matrix's edges fall in this range?
#    DESCRIPTIVE ONLY — a single scalar per matrix cannot be tested with
#    a distributional test (KW/Dunn). No significance brackets here.
# ------------------------------------------------------------------
RANGE_LOW, RANGE_HIGH = 0.0, 1

prop_intermediate = {
    label: np.sum((d >= RANGE_LOW) & (d < RANGE_HIGH)) / len(d)
    for label, d in nonzero_dists.items()
}

print(f"\n--- Proportion of edges in [{RANGE_LOW}-{RANGE_HIGH}) range (D2, descriptive only) ---")
for label, p in prop_intermediate.items():
    print(f"{label}: {p*100:.2f}%")

fig_d2, ax2 = plt.subplots(figsize=(5, 5))
vals = [prop_intermediate[l] * 100 for l in LABELS_ORDER]
ax2.bar(LABELS_ORDER, vals, color=[COLORS[l] for l in LABELS_ORDER])
ax2.set_ylabel(f"Edges in [{RANGE_LOW}-{RANGE_HIGH}) range (%)")
ax2.set_title("D2 — Intermediate-weight edge proportion")
plt.xticks(rotation=20, ha="right")
plt.tight_layout()
plt.savefig("panelD2_intermediate_weights.png", dpi=300)

# ------------------------------------------------------------------
# 7. Restrict to the [0.2-0.4) range — shared by D3 and D2.1
# ------------------------------------------------------------------
intermediate_dists = {
    label: d[(d >= RANGE_LOW) & (d < RANGE_HIGH)]
    for label, d in nonzero_dists.items()
}

print(f"\n--- N edges within [{RANGE_LOW}-{RANGE_HIGH}) range ---")
for label, d in intermediate_dists.items():
    print(f"{label}: n = {len(d)}")

box_data_intermediate = [intermediate_dists[l] for l in LABELS_ORDER]
positions = np.arange(1, len(LABELS_ORDER) + 1)

# ------------------------------------------------------------------
# 8. PANEL D3 — Kruskal-Wallis omnibus test, restricted to [0.2-0.4)
#    Question: is there a difference SOMEWHERE among the three
#    distributions within this range? (no info on which pair)
# ------------------------------------------------------------------
kw_stat, kw_p = kruskal(*box_data_intermediate)
print(f"\n--- Kruskal-Wallis omnibus test on [{RANGE_LOW}-{RANGE_HIGH}) range (D3) ---")
print(f"H = {kw_stat:.3f}, p = {kw_p:.4g}")

# ------------------------------------------------------------------
# 9. Post-hoc pairwise test (Dunn, Bonferroni) on the SAME [0.2-0.4) subset
#    Question: WHICH pairs differ, given D3 found a difference somewhere?
# ------------------------------------------------------------------
if HAS_POSTHOC:
    dunn_intermediate = sp.posthoc_dunn(box_data_intermediate, p_adjust="holm")
    dunn_intermediate.index = LABELS_ORDER
    dunn_intermediate.columns = LABELS_ORDER
    pvals_intermediate = {(a, b): dunn_intermediate.loc[a, b] for a, b in pairs}
else:
    raw_p = {}
    for a, b in pairs:
        _, p = mannwhitneyu(intermediate_dists[a], intermediate_dists[b], alternative="two-sided")
        raw_p[(a, b)] = p
    n_comparisons = len(pairs)
    pvals_intermediate = {k: min(p * n_comparisons, 1.0) for k, p in raw_p.items()}

print(f"\n--- Post-hoc pairwise p-values within [{RANGE_LOW}-{RANGE_HIGH}), Dunn/Bonferroni (D2.1) ---")
for (a, b), p in pvals_intermediate.items():
    print(f"{a} vs {b}: p = {p:.4g}")

# ------------------------------------------------------------------
# 10. PANEL D2.1 — Violin plot, weight distribution within [0.2-0.4)
#     Question: among edges in this range, does their actual weight
#     value differ by matrix? (the pairwise counterpart of D3)
# ------------------------------------------------------------------
fig_d21, ax21 = plt.subplots(figsize=(5, 5))
vp21 = ax21.violinplot(box_data_intermediate, positions=positions,
                        showmedians=True, showextrema=True)

for body, label in zip(vp21["bodies"], LABELS_ORDER):
    body.set_facecolor(COLORS[label])
    body.set_edgecolor("black")
    body.set_alpha(0.8)
for key in ("cmedians", "cmins", "cmaxes", "cbars"):
    if key in vp21:
        vp21[key].set_color("black")
        vp21[key].set_linewidth(1.2)

ax21.set_xticks(positions)
ax21.set_xticklabels(LABELS_ORDER, rotation=20, ha="right")
ax21.set_ylabel(f"Edge weight within [{RANGE_LOW}-{RANGE_HIGH}) range")
ax21.set_title(f"D2.1 — Weight distribution in [{RANGE_LOW}-{RANGE_HIGH})")

x_positions_violin = {l: positions[i] for i, l in enumerate(LABELS_ORDER)}
add_sig_brackets(ax21, pvals_intermediate, x_positions_violin,
                  max(np.concatenate(box_data_intermediate)))

plt.tight_layout()
plt.savefig("panelD2_1_intermediate_violin.png", dpi=300)

# ------------------------------------------------------------------
# 11. DIAGNOSTIC — Pairwise Kruskal-Wallis, UNCORRECTED
#     (mathematically equivalent to repeated Mann-Whitney U on 2 groups)
#     For internal comparison with Dunn only — NOT for publication.
# ------------------------------------------------------------------
pvals_kw_pairwise_raw = {}
for a, b in pairs:
    stat, p = kruskal(intermediate_dists[a], intermediate_dists[b])
    pvals_kw_pairwise_raw[(a, b)] = p

print(f"\n--- Pairwise Kruskal-Wallis, UNCORRECTED, within [{RANGE_LOW}-{RANGE_HIGH}) ---")
for (a, b), p in pvals_kw_pairwise_raw.items():
    print(f"{a} vs {b}: H-test p = {p:.4g}")

print(f"\n--- Comparison: uncorrected pairwise KW vs Dunn (Bonferroni-corrected) ---")
for (a, b) in pairs:
    p_raw = pvals_kw_pairwise_raw[(a, b)]
    p_dunn = pvals_intermediate[(a, b)]
    flip = "(flips at α=0.05!)" if (p_raw < 0.05) != (p_dunn < 0.05) else ""
    print(f"{a} vs {b}: raw = {p_raw:.4g}  |  Dunn-corrected = {p_dunn:.4g}  {flip}")

fig_diag, ax_diag = plt.subplots(figsize=(5, 5))
vp_diag = ax_diag.violinplot(box_data_intermediate, positions=positions,
                              showmedians=True, showextrema=True)
for body, label in zip(vp_diag["bodies"], LABELS_ORDER):
    body.set_facecolor(COLORS[label])
    body.set_edgecolor("black")
    body.set_alpha(0.8)
for key in ("cmedians", "cmins", "cmaxes", "cbars"):
    if key in vp_diag:
        vp_diag[key].set_color("black")
        vp_diag[key].set_linewidth(1.2)

ax_diag.set_xticks(positions)
ax_diag.set_xticklabels(LABELS_ORDER, rotation=20, ha="right")
ax_diag.set_ylabel(f"Edge weight within [{RANGE_LOW}-{RANGE_HIGH}) range")
ax_diag.set_title("Diagnostic — uncorrected pairwise KW (not for publication)")

x_pos_diag = {l: positions[i] for i, l in enumerate(LABELS_ORDER)}
add_sig_brackets(ax_diag, pvals_kw_pairwise_raw, x_pos_diag,
                  max(np.concatenate(box_data_intermediate)))

plt.tight_layout()
plt.savefig("panel_diagnostic_kw_pairwise_uncorrected.png", dpi=300)

plt.show()
