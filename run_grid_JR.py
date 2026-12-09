#!/usr/bin/env python3
"""
run_grid_JR.py -- Jansen-Rit whole-brain (TVB) grid search over global coupling G and lp.

Modes
  bench : 1 simulation at G=5, lp=0.102, prints wall time
  pilot : noise calibration, 6 noise levels on y4 at G=5, lp=0.102
  grid  : G x lp grid at a fixed noise level (resumable: finished points are skipped)

Coupling: SigmoidalJansenRit (linear Scaling diverges with 0-1 normalised weights for G >= 0.01).
Signal compared with EEG: y1 - y2 (mean pyramidal membrane potential).
Cost computed on the 78 AAL cortical regions (indices 0-38 and 54-92).
Connectivity: TVB-style zip (weights.txt, tract_lengths.txt, centres.txt), e.g. Conn_dirCRBL_3T.zip
(124 regions: 78 AAL cortex + 15 subcortical/brainstem + 31 cerebellum, directed cerebellar loops).
"""
import os, sys, io, json, time, argparse, itertools, zipfile
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
import numpy as np
np.seterr(over="ignore")   # sigmoid exp overflow at start-up history is harmless (sigmoid -> 0)
from scipy.signal import welch, butter, sosfiltfilt, hilbert

# ------------------------------------------------------------------ settings
FS = 250.0                  # Hz, monitor TemporalAverage period 4 ms
DT = 2 ** -4                # ms, integration step (as in notebook)
SPEED = 3.0                 # mm/ms (as in notebook)
MU = 0.22                   # TVB default mean input (ms^-1) = 220 Hz, mid of JR p range 120-320 Hz
V0 = 6.0                    # as in notebook
SIM_S = 95.0                # s simulated: 5 s transient + 90 s used (from convergence analysis)
TRANS_S = 5.0               # s discarded as transient
EDGE_S = 2.0                # s trimmed at both ends after filtering (filter edge effects)
FC_LOW = 45.0               # Hz low-pass, Butterworth order 4, filtfilt (as in notebook)
CTX = list(range(39)) + list(range(54, 93))   # 78 cortical regions
# TVB stochastic-JR example value for noise on y4: (a*A*(p_max-p_min)/2)^2/2 with TVB defaults
NSIG_REF = (0.1 * 3.25 * (0.32 - 0.12) * 0.5) ** 2 / 2.0
# split-half variability of each term on 90 s windows of HC01 (empirical, seg-vs-seg medians)
G_PILOT = 5.0               # pilot/bench coupling (SigmoidalJansenRit), stable range tested 1-50
NORM = dict(fc=0.199, fc_dmean=0.008, psd=0.121, cog=0.26, cog_reg=0.343)

def tau_from_lp(lp, tau_e_HC=10.0, tau_i_HC=20.0, tau_e_min=8.9, tau_i_max=40.0):
    """Amato et al. 2023 mapping (as in notebook): lp in [0,1] -> tau_e, tau_i (ms)."""
    return tau_e_HC + lp * (tau_e_min - tau_e_HC), tau_i_HC + lp * (tau_i_max - tau_i_HC)

# ------------------------------------------------------------------ features
def preprocess(x, fs=FS):
    """x: time x regions. Low-pass, trim edges, z-score."""
    sos = butter(4, FC_LOW, btype="low", fs=fs, output="sos")
    y = sosfiltfilt(sos, x, axis=0)
    e = int(EDGE_S * fs); y = y[e:-e]
    return (y - y.mean(0)) / y.std(0)

def spectral(x, fs=FS):
    f, P = welch(x, fs=fs, nperseg=int(2 * fs), noverlap=int(fs), axis=0)   # Hann 2 s, 50 %
    band = (f >= 2) & (f <= 40)
    lpsd = np.log10(P[band])
    fit = band & ~((f >= 6) & (f <= 15)); m = (f >= 7) & (f <= 13)
    lf = np.log10(f[fit]); n = P.shape[1]
    cog = np.full(n, np.nan); prom = np.empty(n)
    for k in range(n):
        b = np.polyfit(lf, np.log10(P[fit, k]), 1)               # aperiodic 1/f fit
        res = np.log10(P[m, k]) - np.polyval(b, np.log10(f[m]))
        w = np.clip(res, 0, None); prom[k] = res.max()
        if w.sum() > 0: cog[k] = (f[m] * w).sum() / w.sum()      # alpha centre of gravity
    return lpsd, cog, prom

def aec_orth(x, fs=FS):
    """Amplitude envelope correlation, 2-40 Hz, pairwise time-domain orthogonalisation, symmetrised."""
    sos = butter(4, [2, 40], btype="band", fs=fs, output="sos")
    y = sosfiltfilt(sos, x, axis=0); y = y - y.mean(0)
    n = y.shape[1]; A = np.zeros((n, n)); ss = (y ** 2).sum(0)
    env = np.abs(hilbert(y, axis=0)); env = (env - env.mean(0)) / env.std(0)
    for i in range(n):
        beta = (y[:, [i]] * y).sum(0) / ss[i]
        eo = np.abs(hilbert(y - y[:, [i]] * beta, axis=0))
        eo = (eo - eo.mean(0)) / (eo.std(0) + 1e-12)
        A[i] = (env[:, [i]] * eo).mean(0)
    A = (A + A.T) / 2; np.fill_diagonal(A, 0); return A

def features(x_ctx):
    lpsd, cog, prom = spectral(x_ctx); fc = aec_orth(x_ctx)
    return dict(lpsd=lpsd, cog=cog, prom=prom, fc=fc)

def empirical(eeg_path):
    X = np.loadtxt(eeg_path)[:, CTX]
    e = int(EDGE_S * FS); X = X[e:-e]                        # remove onset/offset transient
    X = (X - X.mean(0)) / X.std(0)
    return features(X)

def cost(sim, emp):
    iu = np.triu_indices(len(CTX), 1)
    r_fc = np.corrcoef(sim["fc"][iu], emp["fc"][iu])[0, 1]
    dmean = abs(sim["fc"][iu].mean() - emp["fc"][iu].mean())
    psd = np.sqrt(np.mean((sim["lpsd"] - emp["lpsd"]) ** 2))
    no_peak = np.mean(sim["prom"] < 0.1)                        # regions without alpha peak
    cog_med = abs(np.nanmedian(sim["cog"]) - np.median(emp["cog"])) if np.isfinite(sim["cog"]).any() else 4.0
    cog_reg = np.sqrt(np.nanmean((sim["cog"] - emp["cog"]) ** 2)) if np.isfinite(sim["cog"]).any() else 4.0
    obj_fc = (1 - r_fc) / NORM["fc"] + dmean / NORM["fc_dmean"]
    obj_spec = psd / NORM["psd"] + cog_med / NORM["cog"] + 0.5 * cog_reg / NORM["cog_reg"] + 10 * no_peak
    return dict(r_fc=r_fc, fc_dmean=dmean, fc_mean_sim=sim["fc"][iu].mean(), psd_rmse=psd,
                cog_med_sim=float(np.nanmedian(sim["cog"])) if np.isfinite(sim["cog"]).any() else np.nan,
                cog_dmed=cog_med, cog_reg_rmse=cog_reg, prom_med_sim=float(np.median(sim["prom"])),
                frac_no_peak=no_peak, obj_fc=obj_fc, obj_spec=obj_spec)

# ------------------------------------------------------------------ connectivity
DEFAULT_CONN = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "LOWFIELD_TVB", "HC01", "Connectome", "Conn_dirCRBL_3T.zip")

def load_conn_zip(path):
    """Read weights, tract lengths, labels and centres from a TVB connectivity zip (files may sit in a subfolder)."""
    with zipfile.ZipFile(path) as z:
        names = {os.path.basename(n): n for n in z.namelist() if not n.endswith("/")}
        def get(*cands):
            for c in cands:
                if c in names: return z.read(names[c]).decode()
            sys.exit(f"{path}: none of {cands} found in zip ({sorted(names)})")
        W = np.loadtxt(io.StringIO(get("weights.txt")))
        L = np.loadtxt(io.StringIO(get("tract_lengths.txt", "tract_lenghts.txt")))
        labels, centres = [], []
        for line in get("centres.txt").splitlines():
            f = line.split()
            if f: labels.append(f[0]); centres.append([float(v) for v in f[1:4]])
    n = W.shape[0]
    if W.shape != (n, n) or L.shape != (n, n) or len(labels) != n:
        sys.exit(f"{path}: inconsistent sizes weights {W.shape}, lengths {L.shape}, centres {len(labels)}")
    if n <= max(CTX):
        sys.exit(f"{path}: {n} regions, but cortical indices go up to {max(CTX)}")
    return W, L, np.array(labels), np.array(centres)

# ------------------------------------------------------------------ simulation
def simulate(G, lp, nsig_y4, seed, W, L, labels, centres, sim_s=SIM_S):
    from tvb.simulator.lab import models, connectivity, coupling, integrators, noise, monitors, simulator
    n = W.shape[0]
    con = connectivity.Connectivity(weights=W, tract_lengths=L, region_labels=labels,
                                    centres=centres, speed=np.array([SPEED]))
    con.configure()
    tau_e, tau_i = tau_from_lp(lp)
    mod = models.JansenRit(a=np.array([1.0 / tau_e]), b=np.array([1.0 / tau_i]), mu=np.array([MU]), v0=np.array([V0]))
    nsig = np.zeros(6); nsig[4] = nsig_y4
    integ = integrators.HeunStochastic(dt=DT, noise=noise.Additive(nsig=nsig, noise_seed=int(seed)))
    sim = simulator.Simulator(model=mod, connectivity=con, coupling=coupling.SigmoidalJansenRit(a=np.array([G])),
                              conduction_speed=SPEED, integrator=integ,
                              monitors=(monitors.TemporalAverage(period=1000.0 / FS),),
                              simulation_length=sim_s * 1000.0)
    sim.configure()
    (t, x), = sim.run()
    y = x[:, 1, :, 0] - x[:, 2, :, 0]                          # y1 - y2: pyramidal membrane potential
    y = y[int(TRANS_S * FS):]
    return y

def run_point(args):
    G, lp, nsig_y4, seed, paths, outdir = args
    key = f"G{G:.4f}_lp{lp:.4f}_n{nsig_y4:.3e}_s{seed}"
    fout = os.path.join(outdir, "points", key + ".json")
    if os.path.exists(fout):
        return json.load(open(fout))
    W, L, labels, centres = load_conn_zip(paths["conn"])
    emp = np.load(os.path.join(outdir, "empirical_features.npz"))
    t0 = time.time()
    y = simulate(G, lp, nsig_y4, seed, W, L, labels, centres)
    row = dict(G=G, lp=lp, nsig_y4=nsig_y4, seed=seed, sim_wall_s=round(time.time() - t0, 1))
    yc = y[:, CTX]
    sd = yc.std(0); row["sd_min"] = float(sd.min()); row["sd_med"] = float(np.median(sd))
    if sd.min() < 1e-9 or not np.isfinite(yc).all():
        row.update(status="flat_or_nan", obj_fc=np.nan, obj_spec=np.nan)
    else:
        sim = features(preprocess(yc))
        row.update(cost(sim, emp)); row["status"] = "ok"
        np.save(os.path.join(outdir, "points", key + "_lpsd_mean.npy"), sim["lpsd"].mean(1))
    row = {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in row.items()}
    json.dump(row, open(fout, "w"))
    return row

# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["bench", "pilot", "grid"], required=True)
    ap.add_argument("--data", default=".", help="folder with HC01_WB.txt (empirical EEG)")
    ap.add_argument("--conn", default=DEFAULT_CONN, help="TVB connectivity zip (weights.txt, tract_lengths.txt, centres.txt)")
    ap.add_argument("--out", default="jr_grid_out")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--noise", type=float, default=None, help="nsig on y4 (grid mode)")
    ap.add_argument("--G", type=float, nargs=3, default=[0.0, 30.0, 10], metavar=("MIN", "MAX", "N"))
    ap.add_argument("--lp", type=float, nargs=3, default=[0.0, 1.0, 10], metavar=("MIN", "MAX", "N"))
    ap.add_argument("--seeds", type=int, default=1)
    a = ap.parse_args()
    paths = dict(eeg=os.path.join(a.data, "HC01_WB.txt"), conn=os.path.abspath(a.conn))
    W, _, labels, _ = load_conn_zip(paths["conn"])          # validate once before launching workers
    print(f"connectivity: {paths['conn']} ({W.shape[0]} regions, max asymmetry {np.abs(W - W.T).max():.3g})")
    import re
    if not all(re.search(r"_[LR](_\d+)?$", labels[i]) for i in CTX):
        print("warning: some CTX indices do not map to AAL cortical labels in this connectivity")
    os.makedirs(os.path.join(a.out, "points"), exist_ok=True)
    fe = os.path.join(a.out, "empirical_features.npz")
    if not os.path.exists(fe):
        emp = empirical(paths["eeg"]); np.savez(fe, **emp)
        print(f"empirical: CoG median {np.median(emp['cog']):.2f} Hz, mean AEC {emp['fc'][np.triu_indices(78,1)].mean():.3f}")
    if a.mode == "bench":
        jobs = [(G_PILOT, 0.102, NSIG_REF, 1, paths, a.out)]
    elif a.mode == "pilot":
        jobs = [(G_PILOT, 0.102, NSIG_REF * k, 1, paths, a.out) for k in (0.01, 0.1, 0.3, 1.0, 3.0, 10.0)]
    else:
        if a.noise is None: sys.exit("grid mode needs --noise")
        Gs = np.linspace(a.G[0], a.G[1], int(a.G[2])); lps = np.linspace(a.lp[0], a.lp[1], int(a.lp[2]))
        jobs = [(round(float(g), 4), round(float(l), 4), a.noise, s + 1, paths, a.out)
                for g, l, s in itertools.product(Gs, lps, range(a.seeds))]
    print(f"{a.mode}: {len(jobs)} simulations, {min(a.workers, len(jobs))} workers"); sys.stdout.flush()
    t0 = time.time(); rows = []
    if a.workers > 1 and len(jobs) > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(min(a.workers, len(jobs))) as pool:
            for i, r in enumerate(pool.imap_unordered(run_point, jobs), 1):
                rows.append(r); print(f"[{i}/{len(jobs)}] {time.time()-t0:7.0f} s  G={r['G']} lp={r['lp']} "
                                      f"nsig={r['nsig_y4']:.2e} obj_fc={r.get('obj_fc')} obj_spec={r.get('obj_spec')}"); sys.stdout.flush()
    else:
        for i, j in enumerate(jobs, 1):
            r = run_point(j); rows.append(r)
            print(f"[{i}/{len(jobs)}] {time.time()-t0:7.0f} s  sim_wall={r['sim_wall_s']} s  "
                  f"obj_fc={r.get('obj_fc')} obj_spec={r.get('obj_spec')}"); sys.stdout.flush()
    import csv
    fcsv = os.path.join(a.out, f"{a.mode}_results.csv")
    keys = sorted({k for r in rows for k in r})
    with open(fcsv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print(f"done in {time.time()-t0:.0f} s -> {fcsv}")

if __name__ == "__main__":
    main()