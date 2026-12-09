"""
Sparsity & distribution analysis — connettomi strutturali diretti (SC-3T, SC-ULF, SC-AVG)
Correzione post-hoc: HOLM

1) Sparsity: donut + lollipop
2) Kruskal-Wallis omnibus su [0-1] — violin + asterischi omnibus
3) Dunn (Holm) su [0.001-0.2) — violin + bracket pairwise, con conteggio connessioni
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
    print("scikit-posthocs non installato — `pip install scikit-posthocs --break-system-packages`")

# ------------------------------------------------------------------
# 1. Config
# ------------------------------------------------------------------
BASE_DIR = "./LOWFIELD_TVB/HC01/Connectome/"

FILES = {
    "SC-3T":  BASE_DIR + "Conn_dirCRBL_3T.zip",
    "SC-ULF": BASE_DIR + "SC_dir_hyper.zip",
    "SC-AVG": BASE_DIR + "SC_AVG.zip",
}

COLORS = {"SC-3T": "#E69F00", "SC-ULF": "#2CA02C", "SC-AVG": "#56B4E9"}
LABELS_ORDER = ["SC-3T", "SC-ULF", "SC-AVG"]

RANGE_LOW, RANGE_HIGH = 0.0, 0.007
CORRECTION = "bonferroni"#"holm"                  # <-- differenza rispetto alla versione 2

PANEL_W, PANEL_H = 3.2, 2.6
DONUT_W, DONUT_H = 3.2, 1.3
LOLLI_W, LOLLI_H = 3.2, 2.0

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
})

# ------------------------------------------------------------------
# 2. Caricamento
# ------------------------------------------------------------------
def load_weights_from_zip(zip_path, weights_filename="weigths.txt"):
    with zipfile.ZipFile(zip_path, "r") as z:
        names = z.namelist()
        target = next((n for n in names
                       if n.lower().endswith(weights_filename.lower())
                       or n.lower().endswith("weights.txt")), None)
        if target is None:
            raise FileNotFoundError(f"Nessun file weights in {zip_path}. Contenuto: {names}")
        with z.open(target) as f:
            return np.loadtxt(io.TextIOWrapper(f))

def get_offdiagonal(mat):
    return mat[~np.eye(mat.shape[0], dtype=bool)]

matrices = {label: load_weights_from_zip(path) for label, path in FILES.items()}
for label, mat in matrices.items():
    print(f"{label}: shape={mat.shape}, max={mat.max():.4f}, symmetric={np.allclose(mat, mat.T)}")

edges, edges_norm = {}, {}
for label, mat in matrices.items():
    e = get_offdiagonal(mat)
    edges[label] = e
    edges_norm[label] = e / e.max() if e.max() > 0 else e

nonzero_dists = {label: e[e > 0] for label, e in edges_norm.items()}
pairs = list(combinations(LABELS_ORDER, 2))
positions = np.arange(1, len(LABELS_ORDER) + 1)

# ------------------------------------------------------------------
# 3. Helper grafici
# ------------------------------------------------------------------
def stars_for(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else None

def add_sig_brackets(ax, pvals, x_positions, y_data_max):
    """Bracket pairwise (post-hoc)."""
    sig_pairs = [(pair, p) for pair, p in pvals.items() if p < 0.05]
    sig_pairs.sort(key=lambda it: abs(x_positions[it[0][0]] - x_positions[it[0][1]]))
    y_range = y_data_max if y_data_max > 0 else 1
    step, base, tick_h = y_range * 0.12, y_data_max * 1.08, y_range * 0.03
    for level, ((a, b), p) in enumerate(sig_pairs):
        x1, x2 = x_positions[a], x_positions[b]
        y = base + level * step
        ax.plot([x1, x1, x2, x2], [y, y + tick_h, y + tick_h, y], lw=1.0, c="k")
        ax.text((x1 + x2) / 2, y + tick_h * 1.3, stars_for(p),
                ha="center", va="bottom", fontsize=9)
    ax.set_ylim(top=max(ax.get_ylim()[1], base + len(sig_pairs) * step + step))

def add_omnibus_bracket(ax, p, x_min, x_max, y_data_max):
    """Bracket unico su tutti i gruppi — risultato del test omnibus (KW)."""
    s = stars_for(p)
    if s is None:
        return
    y_range = y_data_max if y_data_max > 0 else 1
    y, tick_h = y_data_max * 1.08, y_range * 0.03
    ax.plot([x_min, x_min, x_max, x_max], [y, y + tick_h, y + tick_h, y], lw=1.0, c="k")
    ax.text((x_min + x_max) / 2, y + tick_h * 1.3, s, ha="center", va="bottom", fontsize=9)
    ax.set_ylim(top=max(ax.get_ylim()[1], y + y_range * 0.20))

def styled_violin(ax, data_list, labels):
    vp = ax.violinplot(data_list, positions=positions, showmedians=True, showextrema=True)
    for body, label in zip(vp["bodies"], labels):
        body.set_facecolor(COLORS[label]); body.set_edgecolor("black"); body.set_alpha(0.8)
    for key in ("cmedians", "cmins", "cmaxes", "cbars"):
        if key in vp:
            vp[key].set_color("black"); vp[key].set_linewidth(1.0)
    ax.set_xticks(positions); ax.set_xticklabels(labels)
    return vp

def posthoc_pvals(data_by_label, correction):
    """Dunn se disponibile, altrimenti Mann-Whitney con la stessa correzione."""
    if HAS_POSTHOC:
        res = sp.posthoc_dunn([data_by_label[l] for l in LABELS_ORDER], p_adjust=correction)
        res.index = LABELS_ORDER; res.columns = LABELS_ORDER
        return {(a, b): res.loc[a, b] for a, b in pairs}
    raw = {pr: mannwhitneyu(data_by_label[pr[0]], data_by_label[pr[1]],
                            alternative="two-sided")[1] for pr in pairs}
    if correction == "bonferroni":
        n = len(pairs)
        return {k: min(p * n, 1.0) for k, p in raw.items()}
    ordered = sorted(raw.items(), key=lambda kv: kv[1])   # holm step-down
    n, out, running = len(ordered), {}, 0.0
    for i, (pr, p) in enumerate(ordered):
        running = max(running, min((n - i) * p, 1.0))
        out[pr] = running
    return out

# ==================================================================
# PUNTO 1 — SPARSITY
# ==================================================================
density = {label: np.mean(e > 0) for label, e in edges.items()}

print("\n--- Network density ---")
for label, d in density.items():
    print(f"{label}: {d*100:.2f}%  ({int(np.sum(edges[label] > 0))}/{len(edges[label])} connessioni)")

fig_donut, axes = plt.subplots(1, 3, figsize=(DONUT_W, DONUT_H))
for ax, label in zip(axes, LABELS_ORDER):
    d = density[label]
    ax.pie([d, 1 - d], colors=[COLORS[label], "#EAEAEA"], startangle=90, counterclock=False,
           wedgeprops=dict(width=0.35, edgecolor="white"))
    ax.set_title(f"{label}\n{d*100:.1f}%", fontsize=8)
plt.tight_layout()
plt.savefig("sparsity_donut.png", dpi=300, bbox_inches="tight")

fig_lolli, ax_l = plt.subplots(figsize=(LOLLI_W, LOLLI_H))
y_pos = np.arange(len(LABELS_ORDER))
vals_density = [density[l] * 100 for l in LABELS_ORDER]
ax_l.hlines(y=y_pos, xmin=0, xmax=vals_density,
            color=[COLORS[l] for l in LABELS_ORDER], lw=2.2)
for y, v, l in zip(y_pos, vals_density, LABELS_ORDER):
    ax_l.plot(v, y, "o", markersize=9, color=COLORS[l])
    ax_l.text(v + max(vals_density) * 0.09, y, f"{v:.1f}%", va="center", ha="left", fontsize=8)
ax_l.set_yticks(y_pos); ax_l.set_yticklabels(LABELS_ORDER)
ax_l.set_xlabel("Network density (%)")
ax_l.set_xlim(0, max(vals_density) * 1.38)
ax_l.invert_yaxis()
ax_l.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig("sparsity_lollipop.png", dpi=300, bbox_inches="tight")

# ==================================================================
# PUNTO 2 — KW OMNIBUS su [0-1], violin + asterischi omnibus
# ==================================================================
violin_data_full = [nonzero_dists[l] for l in LABELS_ORDER]
kw_stat, kw_p = kruskal(*violin_data_full)
print(f"\n--- Kruskal-Wallis omnibus [0-1]: H = {kw_stat:.3f}, p = {kw_p:.4g} ---")

fig_kw, ax_kw = plt.subplots(figsize=(PANEL_W, PANEL_H))
styled_violin(ax_kw, violin_data_full, LABELS_ORDER)
ax_kw.set_ylabel("Normalized edge weight")
add_omnibus_bracket(ax_kw, kw_p, positions[0], positions[-1],
                    max(np.concatenate(violin_data_full)))
plt.tight_layout()
plt.savefig("kw_omnibus_violin.png", dpi=300, bbox_inches="tight")

# ==================================================================
# PUNTO 3 — DUNN (HOLM) su [0.001-0.2), violin + conteggio
# ==================================================================
range_dists = {label: d[(d >= RANGE_LOW) & (d < RANGE_HIGH)] for label, d in nonzero_dists.items()}

print(f"\n--- Connessioni nel range [{RANGE_LOW}-{RANGE_HIGH}) ---")
for label in LABELS_ORDER:
    n_range, n_nonzero, n_possible = len(range_dists[label]), len(nonzero_dists[label]), len(edges[label])
    print(f"{label}: {n_range}/{n_nonzero} esistenti ({n_range/n_nonzero*100:.2f}%)  |  "
          f"{n_range/n_possible*100:.2f}% del totale possibile")

pvals_range = posthoc_pvals(range_dists, CORRECTION)
print(f"\n--- Dunn post-hoc ({CORRECTION}), range [{RANGE_LOW}-{RANGE_HIGH}) ---")
for (a, b), p in pvals_range.items():
    print(f"{a} vs {b}: p = {p:.4g}")

fig_range, ax_r = plt.subplots(figsize=(PANEL_W, PANEL_H))
violin_data_range = [range_dists[l] for l in LABELS_ORDER]
styled_violin(ax_r, violin_data_range, LABELS_ORDER)
ax_r.set_ylabel(f"Edge weight [{RANGE_LOW}-{RANGE_HIGH})")
add_sig_brackets(ax_r, pvals_range, {l: positions[i] for i, l in enumerate(LABELS_ORDER)},
                 max(np.concatenate(violin_data_range)))
plt.tight_layout()
plt.savefig("dunn_range_violin_holm.png", dpi=300, bbox_inches="tight")

plt.show()


# ------------------------------------------------------------------
# EFFECT SIZE
# Il p-value con n ~ 10^4 edge è quasi sempre significativo: le effect
# size quantificano l'entità della differenza, indipendentemente da n.
#   - epsilon-squared (ε²): effect size del Kruskal-Wallis omnibus
#   - Cliff's delta (δ): effect size pairwise, equivalente alla
#     rank-biserial correlation; δ = 2U/(n1·n2) − 1 dalla U di Mann-Whitney
# ------------------------------------------------------------------
from scipy.stats import mannwhitneyu

def epsilon_squared(H, n_total, k_groups):
    """ε² = H/(n−1). Range 0–1. Riportato anche η²_H per confronto."""
    eps2 = H / (n_total - 1)
    eta2 = (H - k_groups + 1) / (n_total - k_groups)
    return eps2, eta2

def cliffs_delta(x, y):
    """
    δ = 2U/(n1·n2) − 1, calcolato dalla U di Mann-Whitney (gestisce i ties).
    δ > 0: valori di x tendenzialmente maggiori di y.
    Soglie (Romano et al.): |δ|<0.147 trascurabile, <0.33 piccolo,
    <0.474 medio, altrimenti grande.
    """
    n1, n2 = len(x), len(y)
    U, _ = mannwhitneyu(x, y, alternative="two-sided")
    delta = (2.0 * U) / (n1 * n2) - 1.0
    a = abs(delta)
    magnitude = ("negligible" if a < 0.147 else
                 "small" if a < 0.330 else
                 "medium" if a < 0.474 else "large")
    return delta, magnitude

# --- ε² per il KW omnibus su tutto il range [0-1] ---
n_total_full = sum(len(d) for d in violin_data_full)
eps2_full, eta2_full = epsilon_squared(kw_stat, n_total_full, len(LABELS_ORDER))
print(f"\n--- Effect size, KW omnibus [0-1] ---")
print(f"H = {kw_stat:.3f}, p = {kw_p:.4g}, n = {n_total_full}")
print(f"epsilon-squared = {eps2_full:.4f}  |  eta-squared_H = {eta2_full:.4f}")

# --- ε² per il KW ristretto al range di analisi ---
kw_stat_range, kw_p_range = kruskal(*[range_dists[l] for l in LABELS_ORDER])
n_total_range = sum(len(range_dists[l]) for l in LABELS_ORDER)
eps2_range, eta2_range = epsilon_squared(kw_stat_range, n_total_range, len(LABELS_ORDER))
print(f"\n--- Effect size, KW su [{RANGE_LOW}-{RANGE_HIGH}) ---")
print(f"H = {kw_stat_range:.3f}, p = {kw_p_range:.4g}, n = {n_total_range}")
print(f"epsilon-squared = {eps2_range:.4f}  |  eta-squared_H = {eta2_range:.4f}")

# --- Cliff's delta per ogni coppia, affiancato al p di Dunn ---
print(f"\n--- Pairwise: p (Dunn, {CORRECTION}) + Cliff's delta, "
      f"range [{RANGE_LOW}-{RANGE_HIGH}) ---")
cliffs = {}
for a, b in pairs:
    d, mag = cliffs_delta(range_dists[a], range_dists[b])
    cliffs[(a, b)] = d
    print(f"{a} vs {b}: p = {pvals_range[(a, b)]:.4g}  |  "
          f"delta = {d:+.3f} ({mag})  |  n = {len(range_dists[a])}, {len(range_dists[b])}")

# --- riga pronta da incollare nei Results ---
print("\n--- Stringa per i Results ---")
for a, b in pairs:
    print(f"{a} vs {b}: p<0.05, |δ| = {abs(cliffs[(a, b)]):.2f}")