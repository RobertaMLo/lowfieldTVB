#!/usr/bin/env python3
"""
run_jr_v2.py -- automatic diagnostic / fitting pipeline for the Jansen-Rit whole-brain model (TVB), HC01.

Reuses preprocessing, features, cost and connectivity loading from run_grid_JR.py (unchanged).

  python run_jr_v2.py --pipeline              full pipeline (steps 1-4) -> jr_out_v2/
  python run_jr_v2.py --pipeline --dry_run    6 s simulations, 2 points per step -> jr_out_v2_dry/

Step 1  diagnosis at lp=0.1 (G x noise), decision rule on FC metrics (may stop: "limite strutturale")
Step 2  isolated-node bifurcation map (mu x lp, deterministic, 2 initial conditions) + 2b dt check
Step 3  targeted grid G x lp x mu (mu around the node bifurcation mu_c(lp)), Pareto front
Step 4  confirmation at 90 s, 3 seeds, of up to 6 Pareto points; final figure and conclusions

Every point is resumable (JSON + .npy of y1-y2 on the 78 cortical regions after the transient).
"""
import os, sys, json, time, argparse, itertools, csv, traceback, datetime
import warnings
warnings.filterwarnings("ignore", message=".*Geodesic distance module.*")
import run_grid_JR as rg                      # sets the *_NUM_THREADS env vars before numpy is imported
import numpy as np
from scipy.signal import butter, sosfiltfilt, hilbert, welch

HERE = os.path.dirname(os.path.abspath(__file__))
EEG = os.path.join(HERE, "LOWFIELD_TVB", "HC01", "EEG", "HC01_WB.txt")
CONN = rg.DEFAULT_CONN
CTX = rg.CTX
FS = rg.FS
NSIG_REF = rg.NSIG_REF
R_CEILING = 0.87                              # expected empirical FC ceiling (split-half, 90 s)

# cost normalisers (split-half variability of HC01) by duration of the analysed window
NORMS = {45: dict(fc=0.299, fc_dmean=0.014, psd=0.142, cog=0.211, cog_reg=0.376),
         90: dict(fc=0.199, fc_dmean=0.008, psd=0.121, cog=0.26, cog_reg=0.343)}

def norm_key(sim_s):
    return 45 if sim_s < 67.5 else 90

FC_NAMES = ("aec_orth_bb", "aec_bb", "aec_orth_alpha", "bfc_amato", "pearson_bb")
RULE_FC = ("aec_orth_bb", "aec_bb", "aec_orth_alpha")   # metrics used by the step-1 decision rule
METRICS_VERSION = 2                                     # points evaluated with older metrics are re-evaluated from .npy
IU = np.triu_indices(len(CTX), 1)

# ------------------------------------------------------------------ logging
T_START = time.time()

def log(msg):
    el = time.time() - T_START
    print(f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} [+{fmt_t(el)}] {msg}", flush=True)

def fmt_t(s):
    if s is None or not np.isfinite(s): return "?"
    s = int(round(s)); h, r = divmod(s, 3600); m, s = divmod(r, 60)
    return f"{h:d}h{m:02d}m{s:02d}s" if h else f"{m:d}m{s:02d}s"

# ------------------------------------------------------------------ extra FC metrics
def aec_band(x, lo, hi, orth):
    """AEC on band lo-hi. orth=True: pairwise time-domain orthogonalisation (same algorithm as
    run_grid_JR.aec_orth, which is used as-is for 2-40 Hz); orth=False: plain envelope correlation."""
    if orth and (lo, hi) == (2, 40):
        return rg.aec_orth(x)
    sos = butter(4, [lo, hi], btype="band", fs=FS, output="sos")
    y = sosfiltfilt(sos, x, axis=0); y = y - y.mean(0)
    env = np.abs(hilbert(y, axis=0)); env = (env - env.mean(0)) / env.std(0)
    n = y.shape[1]
    if not orth:
        A = (env.T @ env) / env.shape[0]
    else:
        A = np.zeros((n, n)); ss = (y ** 2).sum(0)
        for i in range(n):
            beta = (y[:, [i]] * y).sum(0) / ss[i]
            eo = np.abs(hilbert(y - y[:, [i]] * beta, axis=0))
            eo = (eo - eo.mean(0)) / (eo.std(0) + 1e-12)
            A[i] = (env[:, [i]] * eo).mean(0)
    A = (A + A.T) / 2; np.fill_diagonal(A, 0); return A

def bfc_amato(x, lo=0.5, hi=45.0):
    """Envelope correlation with Hipp et al. 2012 orthogonalisation on the analytic signal, band lo-hi,
    absolute value, symmetric average of the two directions (Amato et al. 2024, doi:10.1002/dad2.12526;
    same algorithm as compute_bfc_score in LFTVB_BFC_short_120.py, without the 0.13 threshold).
      x_orth(i|j) = Im(a_i conj(a_j) / |a_j|);  C[i,j] = corr(|x_orth(i|j)|, |a_j|)
      BFC = (|C| + |C.T|) / 2"""
    sos = butter(4, [lo, hi], btype="band", fs=FS, output="sos")
    y = sosfiltfilt(sos, x, axis=0)
    a = hilbert(y, axis=0); env = np.abs(a)
    ez = (env - env.mean(0)) / env.std(0)
    ph = a / (env + 1e-12)                                   # unit phasors
    n = x.shape[1]; C = np.zeros((n, n))
    for i in range(n):
        eo = np.abs(np.imag(a[:, [i]] * np.conj(ph)))        # |x_i orthogonalised to every j|
        eo = (eo - eo.mean(0)) / (eo.std(0) + 1e-12)
        C[i] = (eo * ez).mean(0)
    B = 0.5 * (np.abs(C) + np.abs(C.T)); np.fill_diagonal(B, 0); return B

def pearson_band(x, lo=2.0, hi=40.0):
    sos = butter(4, [lo, hi], btype="band", fs=FS, output="sos")
    A = np.corrcoef(sosfiltfilt(sos, x, axis=0).T); np.fill_diagonal(A, 0); return A

def fc_all(x, aec_orth_bb=None):
    return dict(aec_orth_bb=aec_band(x, 2, 40, True) if aec_orth_bb is None else aec_orth_bb,
                aec_bb=aec_band(x, 2, 40, False), aec_orth_alpha=aec_band(x, 8, 12, True),
                bfc_amato=bfc_amato(x), pearson_bb=pearson_band(x))

def empirical_X():
    X = np.loadtxt(EEG)[:, CTX]
    e = int(rg.EDGE_S * FS); X = X[e:-e]
    return (X - X.mean(0)) / X.std(0)

def load_empirical(out):
    """Empirical features (as run_grid_JR.empirical) + all FC matrices of FC_NAMES, cached in out/.
    A cache from an older version is completed with the missing matrices only."""
    f = os.path.join(out, "empirical_features_v2.npz")
    d = {k: v for k, v in np.load(f).items()} if os.path.exists(f) else {}
    missing = [m for m in FC_NAMES if "fc_" + m not in d]
    if "lpsd" not in d or missing:
        X = empirical_X()
        if "lpsd" not in d:
            emp = rg.features(X)
            d.update(lpsd=emp["lpsd"], cog=emp["cog"], prom=emp["prom"], fc=emp["fc"], fc_aec_orth_bb=emp["fc"])
            missing = [m for m in FC_NAMES if "fc_" + m not in d]
        for m in missing:
            d["fc_" + m] = {"aec_bb": lambda: aec_band(X, 2, 40, False), "aec_orth_alpha": lambda: aec_band(X, 8, 12, True),
                            "bfc_amato": lambda: bfc_amato(X), "pearson_bb": lambda: pearson_band(X),
                            "aec_orth_bb": lambda: d["fc"]}[m]()
        np.savez(f, **d)
    return d

# ------------------------------------------------------------------ simulation
def _quiet_tvb():
    import logging
    for name in ("tvb", "tvb.simulator", "tvb.simulator.integrators", "tvb.simulator.simulator"):
        logging.getLogger(name).setLevel(logging.ERROR)

def jr_params(lp, k=1.0):
    """JansenRit rate constants and gains: lp -> tau_e, tau_i (Amato mapping), then time-scaling by k:
    a -> k a, b -> k b, A -> k A, B -> k B (A/a and B/b constant). For the isolated node this is an exact
    rescaling of time, z(t) = y(k t): frequencies x k, same fixed points and same bifurcation in mu."""
    from tvb.simulator.models import JansenRit
    tau_e, tau_i = rg.tau_from_lp(lp)
    A0, B0 = float(JansenRit.A.default[0]), float(JansenRit.B.default[0])
    return dict(a=np.array([k / tau_e]), b=np.array([k / tau_i]), A=np.array([k * A0]), B=np.array([k * B0]))

def simulate_wb(G, lp, mu, nsig_y4, seed, sim_s, dt, speed, k=1.0):
    """Same set-up as run_grid_JR.simulate, with mu, dt, speed, duration and time-scaling k as parameters."""
    from tvb.simulator.lab import models, connectivity, coupling, integrators, noise, monitors, simulator
    _quiet_tvb()
    W, L, labels, centres = rg.load_conn_zip(CONN)
    con = connectivity.Connectivity(weights=W, tract_lengths=L, region_labels=labels,
                                    centres=centres, speed=np.array([speed]))
    con.configure()
    mod = models.JansenRit(mu=np.array([mu]), v0=np.array([rg.V0]), **jr_params(lp, k))
    nsig = np.zeros(6); nsig[4] = nsig_y4
    integ = integrators.HeunStochastic(dt=dt, noise=noise.Additive(nsig=nsig, noise_seed=int(seed)))
    sim = simulator.Simulator(model=mod, connectivity=con, coupling=coupling.SigmoidalJansenRit(a=np.array([G])),
                              conduction_speed=speed, integrator=integ,
                              monitors=(monitors.TemporalAverage(period=1000.0 / FS),),
                              simulation_length=(sim_s + rg.TRANS_S) * 1000.0)
    sim.configure()
    (t, x), = sim.run()
    y = x[:, 1, :, 0] - x[:, 2, :, 0]
    return y[int(rg.TRANS_S * FS):]

def simulate_node(lp, mu, ic, dt, T_s=20.0, k=1.0):
    """Isolated node (1 region, weight 0, length 0), HeunDeterministic, no noise.
    ic=0: TVB default random initial conditions (numpy seed 42); ic=1: small perturbation (1e-3) of the zero state."""
    from tvb.simulator.lab import models, connectivity, coupling, integrators, monitors, simulator
    _quiet_tvb()
    con = connectivity.Connectivity(weights=np.zeros((1, 1)), tract_lengths=np.zeros((1, 1)),
                                    region_labels=np.array(["node"]), centres=np.zeros((1, 3)),
                                    speed=np.array([3.0]))
    con.configure()
    mod = models.JansenRit(mu=np.array([mu]), v0=np.array([rg.V0]), **jr_params(lp, k))
    np.random.seed(42)
    init = None
    if ic == 1:
        init = 1e-3 * np.random.RandomState(7).standard_normal((1, 6, 1, 1))
    sim = simulator.Simulator(model=mod, connectivity=con, coupling=coupling.SigmoidalJansenRit(a=np.array([0.0])),
                              conduction_speed=3.0, integrator=integrators.HeunDeterministic(dt=dt),
                              monitors=(monitors.TemporalAverage(period=1000.0 / FS),),
                              simulation_length=T_s * 1000.0, initial_conditions=init)
    sim.configure()
    (t, x), = sim.run()
    return x[:, 1, 0, 0] - x[:, 2, 0, 0]

# ------------------------------------------------------------------ evaluation
def evaluate_wb(yc, emp, sim_s):
    """yc: time x 78 cortical y1-y2 after transient. Returns metrics dict."""
    sd = yc.std(0)
    row = dict(sd_min=float(sd.min()), sd_med=float(np.median(sd)), sd_mean=float(sd.mean()))
    row["metrics_version"] = METRICS_VERSION
    if sd.min() < 1e-9 or not np.isfinite(yc).all():
        row.update(status="flat_or_nan", obj_fc=np.nan, obj_spec=np.nan, obj_fc_sym=np.nan, obj_fc_asym=np.nan)
        return row
    xp = rg.preprocess(yc)
    feats = rg.features(xp)                                  # lpsd, cog, prom, fc (= aec_orth_bb)
    N = NORMS[norm_key(sim_s)]
    rg.NORM = N                                              # cost() reads the module-level normalisers
    row.update(rg.cost(feats, dict(lpsd=emp["lpsd"], cog=emp["cog"], prom=emp["prom"], fc=emp["fc"])))
    row["norm_set_s"] = norm_key(sim_s)
    fcs = fc_all(xp, aec_orth_bb=feats["fc"])
    for k, A in fcs.items():
        E = emp["fc_" + k]
        row[f"{k}_mean"] = float(A[IU].mean())
        row[f"{k}_r"] = float(np.corrcoef(A[IU], E[IU])[0, 1])
        row[f"{k}_mean_emp"] = float(E[IU].mean())
    # FC objectives: sym = orth (sim) vs orth (emp) [= cost() of run_grid_JR];
    # asym = aec_bb (sim, no leakage in the model) vs aec_orth_bb (emp, LORETA leakage removed)
    row["obj_fc_sym"], row["r_fc_sym"], row["fc_dmean_sym"] = row["obj_fc"], row["r_fc"], row["fc_dmean"]
    Es = emp["fc_aec_orth_bb"][IU]; Sa = fcs["aec_bb"][IU]
    r_as = float(np.corrcoef(Sa, Es)[0, 1]); dm_as = float(abs(Sa.mean() - Es.mean()))
    row.update(r_fc_asym=r_as, fc_dmean_asym=dm_as, obj_fc_asym=(1 - r_as) / N["fc"] + dm_as / N["fc_dmean"])
    row["status"] = "ok"
    return row

def apply_mode(rows, mode):
    """Set obj_fc / r_fc / fc_dmean of each row to the selected FC objective (sym or asym)."""
    for r in rows:
        if r and r.get("kind") == "wb" and f"obj_fc_{mode}" in r:
            r["obj_fc"], r["r_fc"], r["fc_dmean"] = r[f"obj_fc_{mode}"], r.get(f"r_fc_{mode}"), r.get(f"fc_dmean_{mode}")
            r["fc_mode"] = mode
    return rows

def node_metrics(y):
    amp = float(y.max() - y.min())
    cls = "limit cycle" if amp >= 0.1 else "fixed point"
    freq = np.nan
    if cls == "limit cycle":
        z = (y - y.mean()) * np.hanning(len(y))
        P = np.abs(np.fft.rfft(z)) ** 2; f = np.fft.rfftfreq(len(y), 1.0 / FS)
        m = (f >= 0.5) & (f <= 100)
        freq = float(f[m][np.argmax(P[m])])
    return dict(amp_pp=amp, freq=freq, cls=cls)

# ------------------------------------------------------------------ jobs
def wb_key(j):
    return (f"G{j['G']:g}_lp{j['lp']:g}_mu{j['mu']:.4f}_nx{j['noise_mult']:g}_s{j['seed']}"
            f"_T{j['sim_s']:g}_dt{j['dt']:g}_v{j['speed']:g}" + _ksuf(j))

def _ksuf(j):
    """k = 1 (default) leaves the point keys unchanged, so the existing caches stay valid."""
    k = float(j.get("k", 1.0))
    return "" if k == 1.0 else f"_k{k:g}"

def node_key(j):
    return f"node_lp{j['lp']:g}_mu{j['mu']:.4f}_ic{j['ic']}_dt{j['dt']:g}" + _ksuf(j)

def job_paths(j):
    key = wb_key(j) if j["kind"] == "wb" else node_key(j)
    d = os.path.join(j["dir"], "points")
    return os.path.join(d, key + ".json"), os.path.join(d, key + ".npy")

_EMP = {}

def worker(j):
    fjson, fnpy = job_paths(j)
    if os.path.exists(fjson):
        old = json.load(open(fjson))
        if not needs_reeval(old, fnpy):
            return old
        try:                                                 # metrics of an older version: recompute from .npy
            if j["out"] not in _EMP: _EMP[j["out"]] = load_empirical(j["out"])
            t0 = time.time()
            yc = np.load(fnpy).astype(float)
            keep = {k: old[k] for k in list(j) + ["nsig_y4", "sim_wall_s"] if k in old and k not in ("dir", "out")}
            row = dict(keep); row.update(evaluate_wb(yc, _EMP[j["out"]], j["sim_s"]))
            row["reeval_wall_s"] = round(time.time() - t0, 1)
            row = {k: (float(v) if isinstance(v, (np.floating, np.integer)) and not isinstance(v, bool) else v)
                   for k, v in row.items()}
            json.dump(row, open(fjson, "w"), indent=1)
            return row
        except Exception:
            return dict(old, status="error", error=traceback.format_exc())
    try:
        os.makedirs(os.path.dirname(fjson), exist_ok=True)
        t0 = time.time()
        params = {k: v for k, v in j.items() if k not in ("dir", "out")}
        if j["kind"] == "wb":
            if j["out"] not in _EMP: _EMP[j["out"]] = load_empirical(j["out"])
            y = simulate_wb(j["G"], j["lp"], j["mu"], j["noise_mult"] * NSIG_REF, j["seed"], j["sim_s"], j["dt"], j["speed"],
                            k=float(j.get("k", 1.0)))
            yc = y[:, CTX]
            wall = time.time() - t0
            np.save(fnpy, yc.astype(np.float32))
            row = dict(params, nsig_y4=j["noise_mult"] * NSIG_REF, sim_wall_s=round(wall, 1))
            row.update(evaluate_wb(yc, _EMP[j["out"]], j["sim_s"]))
        else:
            y = simulate_node(j["lp"], j["mu"], j["ic"], j["dt"], j["T_s"], k=float(j.get("k", 1.0)))
            y = y[-int(j["T_an"] * FS):]
            np.save(fnpy, y.astype(np.float32))
            row = dict(params, sim_wall_s=round(time.time() - t0, 1), status="ok")
            row.update(node_metrics(y))
        row = {k: (float(v) if isinstance(v, (np.floating, np.integer)) and not isinstance(v, bool) else v)
               for k, v in row.items()}
        json.dump(row, open(fjson, "w"), indent=1)
        return row
    except Exception:
        return dict({k: v for k, v in j.items() if k not in ("dir", "out")}, status="error",
                    error=traceback.format_exc())

def needs_reeval(row, fnpy):
    return (row.get("kind") == "wb" and row.get("metrics_version", 1) < METRICS_VERSION
            and row.get("status") != "error" and os.path.exists(fnpy))

def run_jobs(step, jobs, workers, cache_only=False):
    """Run jobs in parallel (resumable), logging i/N, elapsed time and ETA. Returns rows in job order.
    Points saved with older metrics are re-evaluated from their .npy (no new simulation).
    cache_only=True: only points already simulated are used (missing ones are left as None)."""
    rows = [None] * len(jobs)
    todo, first, dup, n_re, n_miss = [], {}, {}, 0, 0
    for i, j in enumerate(jobs):
        fj, fn = job_paths(j)
        if fj in first: dup[i] = first[fj]; continue          # identical simulation (e.g. mu clipped to 0.05)
        first[fj] = i
        if os.path.exists(fj):
            rows[i] = json.load(open(fj))
            if needs_reeval(rows[i], fn): todo.append(i); n_re += 1
        elif cache_only: n_miss += 1
        else: todo.append(i)
    if dup: log(f"[{step}] {len(dup)} simulazioni duplicate (stessi parametri) eseguite una sola volta")
    n_unique = len(first)
    n, nt = n_unique, len(todo)
    nw = max(1, min(workers, nt))
    log(f"[{step}] {n} simulazioni: {n - nt - n_miss} già fatte (saltate), {nt - n_re} da simulare, "
        f"{n_re} da ricalcolare (metriche nuove){f', {n_miss} mancanti ignorate (solo cache)' if cache_only else ''}, "
        f"{nw} processi")
    if nt == 0: return _fill_dups(rows, dup)
    t0 = time.time(); walls = []
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(nw) as pool:
        it = pool.imap_unordered(_indexed_worker, [(i, jobs[i]) for i in todo])
        k = 0
        while k < nt:
            try:
                i, r = it.next(timeout=300)
            except mp.TimeoutError:
                log(f"[{step}] ... in corso: {k}/{nt} completate, trascorso {fmt_t(time.time() - t0)}")
                continue
            k += 1; rows[i] = r
            el = time.time() - t0
            if r.get("sim_wall_s") and "reeval_wall_s" not in r: walls.append(r["sim_wall_s"])
            if k < nw and walls:
                eta = np.mean(walls) * np.ceil((nt - k) / nw)
            else:
                eta = el / k * (nt - k)
            desc = _short(r)
            log(f"[{step}] sim {k}/{nt} (tot {n - nt + k}/{n}) | trascorso {fmt_t(el)} | restante ~{fmt_t(eta)} | {desc}")
            if r.get("status") == "error":
                log(f"[{step}] ERRORE:\n{r.get('error')}")
    return _fill_dups(rows, dup)

def _fill_dups(rows, dup):
    for i, i0 in dup.items():
        rows[i] = dict(rows[i0]) if rows[i0] is not None else None
    return rows

def _indexed_worker(arg):
    i, j = arg
    return i, worker(j)

def _short(r):
    if r.get("kind") == "node":
        return f"nodo lp={r['lp']:g} mu={r['mu']:.4f} ic={r['ic']} amp={r.get('amp_pp', np.nan):.3f} {r.get('cls')}"
    s = (f"G={r['G']:g} lp={r['lp']:g} mu={r['mu']:.4f} noise={r['noise_mult']:g}x seed={r['seed']} "
         f"dt={r['dt']:g} wall={r.get('sim_wall_s', '?')}s status={r.get('status')}")
    if r.get("status") == "ok":
        s += (f" obj_fc_asym={r.get('obj_fc_asym', np.nan):.2f} obj_fc_sym={r.get('obj_fc_sym', np.nan):.2f} "
              f"obj_spec={r['obj_spec']:.2f} r_asym={r.get('r_fc_asym', np.nan):.3f} r_sym={r.get('r_fc_sym', np.nan):.3f} "
              f"CoG={r['cog_med_sim']:.2f}")
    return s

def wb_job(out, d, G, lp, mu, noise_mult, seed, sim_s, dt, speed):
    return dict(kind="wb", out=out, dir=d, G=float(G), lp=float(lp), mu=round(float(mu), 4),
                noise_mult=float(noise_mult), seed=int(seed), sim_s=float(sim_s), dt=float(dt), speed=float(speed))

# ------------------------------------------------------------------ io helpers
def write_csv(path, rows):
    rows = [r for r in rows if r is not None]
    keys = []
    for r in rows:
        for k in r:
            if k not in keys and k != "error": keys.append(k)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore"); w.writeheader(); w.writerows(rows)

def f3(v, nd=3):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return str(v)
    return "nan" if not np.isfinite(v) else f"{v:.{nd}f}"

def md_table(rows, cols):
    head = "| " + " | ".join(c[0] for c in cols) + " |\n|" + "---|" * len(cols) + "\n"
    body = ""
    for r in rows:
        cells = []
        for name, key, nd in cols:
            v = key(r) if callable(key) else r.get(key)
            cells.append(v if isinstance(v, str) else f3(v, nd))
        body += "| " + " | ".join(cells) + " |\n"
    return head + body

class Report:
    def __init__(self, out, cfg):
        self.out = out; self.f = os.path.join(out, "report_sections.json"); self.cfg = cfg
        self.sec = json.load(open(self.f)) if os.path.exists(self.f) else {}

    def set(self, key, text):
        self.sec[key] = text
        json.dump(self.sec, open(self.f, "w"), indent=1)
        self.render()

    def render(self):
        c = self.cfg
        head = (f"# Jansen-Rit whole-brain HC01 — pipeline v2{' (DRY RUN)' if c['dry_run'] else ''}\n\n"
                f"Aggiornato: {datetime.datetime.now():%Y-%m-%d %H:%M}\n\n"
                f"Configurazione: JansenRit TVB, v0 = {rg.V0}, SigmoidalJansenRit(a=G), HeunStochastic, "
                f"rumore additivo su y4 (NSIG_REF = {NSIG_REF:.3e}), monitor TemporalAverage 4 ms, segnale y1−y2, "
                f"transiente {rg.TRANS_S:g} s, cost su 78 regioni corticali. mu (passi 1, 2b) = {c['mu']}, "
                f"dt iniziale = {c['dt']:g} ms, velocità = {c['speed']:g} mm/ms, "
                f"durata passi 1–3 = {c['sim_s']:g} s, passo 4 = {c['sim_s4']:g} s, processi = {c['workers']}.\n\n"
                f"Obiettivo FC (`--fc_mode {c['fc_mode']}`): "
                + ("**asimmetrico** — empirico `aec_orth_bb` (leakage LORETA rimosso) contro simulato `aec_bb` (nel modello non c'è leakage)"
                   if c["fc_mode"] == "asym" else "**simmetrico** — `aec_orth_bb` contro `aec_orth_bb`")
                + "; nei CSV sono salvati sempre sia `obj_fc_asym` sia `obj_fc_sym`. Metriche FC aggiuntive: `aec_bb`, "
                  "`aec_orth_alpha`, `bfc_amato` (Hipp, 0.5–45 Hz, |r| medio simmetrico, Amato et al. 2024), `pearson_bb` (2–40 Hz).\n\n")
        order = ["step1", "step2", "step3", "step4", "conclusion"]
        txt = head + "\n\n".join(self.sec[k] for k in order if k in self.sec) + "\n"
        open(os.path.join(self.out, "REPORT.md"), "w").write(txt)

# ------------------------------------------------------------------ figures helpers
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 10, "axes.labelsize": 10})
    return plt

def psd_mean_log(x):
    """Mean over regions of log10 PSD, 2-40 Hz, same Welch as the features."""
    f, P = welch(x, fs=FS, nperseg=int(2 * FS), noverlap=int(FS), axis=0)
    b = (f >= 2) & (f <= 40)
    return f[b], np.log10(P[b]).mean(1)

def load_sim_pre(r):
    _, fnpy = job_paths(dict(r, kind="wb", dir=r["_dir"]))
    return rg.preprocess(np.load(fnpy).astype(float))

# ------------------------------------------------------------------ step 1
def step1(a, rep, emp, cache_only=False):
    d = os.path.join(a.out, "step1_diag")
    pts = [(G, nx) for G in (20, 60) for nx in (1, 10)]
    if a.dry_run: pts = [(20, 1), (60, 10)]
    jobs = [wb_job(a.out, d, G, 0.1, a.mu, nx, 1, a.sim_s, a.dt, a.speed) for G, nx in pts]
    log(f"===== PASSO 1 — diagnosi: lp=0.1, mu={a.mu}, G×rumore = {pts}, {a.sim_s:g} s")
    rows = apply_mode(run_jobs("passo 1", jobs, a.workers, cache_only=cache_only), a.fc_mode)
    write_csv(os.path.join(d, "step1_results.csv"), rows)
    ok = [r for r in rows if r and r.get("status") == "ok"]

    def g(r, k):
        v = r.get(k, np.nan); return v if v is not None and np.isfinite(v) else np.nan
    # decision rule
    rule1 = any(g(r, "aec_orth_bb_mean") >= 0.047 or g(r, "aec_orth_bb_r") >= 0.2 for r in ok)
    rule2 = (len(ok) > 0 and all(g(r, "aec_orth_bb_mean") < 0.02 for r in ok)
             and any(g(r, "aec_bb_mean") >= 0.05 for r in ok))
    rule3 = all(not (g(r, f"{m}_mean") >= 0.02) and not (g(r, f"{m}_r") >= 0.1) for r in rows if r for m in RULE_FC)
    # the rule no longer stops the pipeline: step 1 only tests mu = a.mu, usually far above the node bifurcation
    if rule1: decision = "FC emerge"
    elif rule2: decision = "solo correlazioni a lag zero"
    elif rule3: decision = f"a mu={a.mu:g} la FC non emerge: nodi in ciclo limite"
    else: decision = "FC debole/intermedia (nessuna delle tre regole soddisfatta)"
    go = True
    log(f"DECISIONE passo 1: {decision} -> passo 2")

    # figure
    plt = _plt()
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    lab = [f"G={r['G']:g}\n{r['noise_mult']:g}×" for r in rows]
    xx = np.arange(len(rows)); w = 0.8 / len(FC_NAMES)
    for k, m in enumerate(FC_NAMES):
        ax[0].bar(xx + (k - (len(FC_NAMES) - 1) / 2) * w, [g(r, f"{m}_mean") for r in rows], w, label=m)
        ax[1].bar(xx + (k - (len(FC_NAMES) - 1) / 2) * w, [g(r, f"{m}_r") for r in rows], w, label=m)
        ax[0].axhline(emp[f"fc_{m}"][IU].mean(), color=f"C{k}", ls="--", lw=1)
    ax[0].axhline(0.047, color="k", ls=":", lw=1); ax[1].axhline(0.2, color="k", ls=":", lw=1)
    for i_ in (0, 1): ax[i_].set_xticks(xx); ax[i_].set_xticklabels(lab)
    ax[0].set_ylabel("FC media (tratteggio = empirico)"); ax[0].set_title("FC media simulata")
    ax[1].set_ylabel("r con FC empirica"); ax[1].set_title("Correlazione con empirico"); ax[1].legend(fontsize=8)
    for r in ok:
        fq, p = psd_mean_log(load_sim_pre(dict(r, _dir=d)))
        ax[2].plot(fq, p, label=f"G={r['G']:g}, {r['noise_mult']:g}×")
    ax[2].plot(fq if ok else np.arange(2, 40.5, 0.5), emp["lpsd"].mean(1), "k", lw=2, label="empirico")
    ax[2].set_xlabel("Frequenza (Hz)"); ax[2].set_ylabel("log10 PSD (media 78 regioni)"); ax[2].legend(fontsize=8)
    ax[2].set_title("PSD media")
    fig.suptitle(f"Passo 1 — lp=0.1, mu={a.mu}: {decision}"); fig.tight_layout()
    fig.savefig(os.path.join(d, "step1_diag.png"), dpi=130); plt.close(fig)

    cols = [("G", "G", 0), ("rumore ×", "noise_mult", 0),
            ("aec_orth_bb media", "aec_orth_bb_mean", 4), ("aec_orth_bb r", "aec_orth_bb_r", 3),
            ("aec_bb media", "aec_bb_mean", 4), ("aec_bb r", "aec_bb_r", 3),
            ("aec_orth_alpha media", "aec_orth_alpha_mean", 4), ("aec_orth_alpha r", "aec_orth_alpha_r", 3),
            ("bfc_amato media", "bfc_amato_mean", 4), ("bfc_amato r", "bfc_amato_r", 3),
            ("pearson_bb media", "pearson_bb_mean", 4), ("pearson_bb r", "pearson_bb_r", 3),
            ("CoG α (Hz)", "cog_med_sim", 2), ("prominenza", "prom_med_sim", 3), ("psd_rmse", "psd_rmse", 3),
            ("std media", "sd_mean", 3), ("obj_fc_asym", "obj_fc_asym", 2), ("obj_fc_sym", "obj_fc_sym", 2),
            ("obj_spec", "obj_spec", 2)]
    em = {m: emp[f"fc_{m}"][IU].mean() for m in FC_NAMES}
    bullets = []
    best = max(ok, key=lambda r: g(r, "aec_orth_bb_r")) if ok else None
    if best:
        bullets.append(f"Massimo r di `aec_orth_bb` = {f3(best['aec_orth_bb_r'])} (G={best['G']:g}, rumore {best['noise_mult']:g}×), "
                       f"media {f3(best['aec_orth_bb_mean'], 4)} contro {f3(em['aec_orth_bb'], 4)} empirica.")
        mb = max(ok, key=lambda r: g(r, "aec_bb_mean"))
        bullets.append(f"AEC non ortogonalizzata: media max {f3(mb['aec_bb_mean'], 4)} (r={f3(mb['aec_bb_r'])}) contro "
                       f"{f3(em['aec_bb'], 4)} empirica: misura quanto della FC simulata è a lag zero.")
        ma = max(ok, key=lambda r: g(r, "aec_orth_alpha_r"))
        bullets.append(f"AEC alfa ortogonalizzata: r max {f3(ma['aec_orth_alpha_r'])}, media {f3(ma['aec_orth_alpha_mean'], 4)} "
                       f"(empirica {f3(em['aec_orth_alpha'], 4)}). BFC Amato: media max {f3(max(g(r, 'bfc_amato_mean') for r in ok), 4)} "
                       f"(empirica {f3(em['bfc_amato'], 4)}); Pearson 2–40 Hz: media max {f3(max(g(r, 'pearson_bb_mean') for r in ok), 4)}.")
        bullets.append(f"CoG alfa simulato {f3(min(g(r, 'cog_med_sim') for r in ok), 2)}–{f3(max(g(r, 'cog_med_sim') for r in ok), 2)} Hz "
                       f"contro {f3(np.median(emp['cog']), 2)} Hz empirico; psd_rmse {f3(min(g(r, 'psd_rmse') for r in ok))}–"
                       f"{f3(max(g(r, 'psd_rmse') for r in ok))}.")
    bullets.append(f"Regola applicata: **{decision}** "
                   f"(regola 1 [media orth ≥ 0.047 o r ≥ 0.2]: {rule1}; regola 2 [orth < 0.02 ovunque e aec_bb ≥ 0.05]: {rule2}; "
                   f"regola 3 [tutte < 0.02 e r < 0.1]: {rule3}) → si prosegue al passo 2 (la regola non ferma più la pipeline: "
                   f"il passo 1 testa solo mu = {a.mu:g}, i passi 2–3 esplorano mu vicino alla biforcazione).")
    nerr = sum(1 for r in rows if r and r.get("status") != "ok")
    if nerr: bullets.append(f"{nerr} simulazioni non valide (flat/nan/errore).")
    txt = (f"## Passo 1 — Diagnosi (lp = 0.1, mu = {a.mu}, {a.sim_s:g} s, seed 1)\n\n" + md_table(rows, cols) +
           "\n" + "\n".join("- " + b for b in bullets) + "\n\nFigura: `step1_diag/step1_diag.png`\n")
    if rule3 and not rule1 and not rule2:
        txt += ("\n### FC assente a mu = " + f"{a.mu:g}" + " — alternative da tenere presenti se anche i passi 2–3 falliscono — alternative da provare\n\n"
                "- Velocità di conduzione più alta (es. 6–10 mm/ms): ritardi più brevi favoriscono sincronizzazione con fase non nulla tra regioni lontane.\n"
                "- Rumore più basso (≤ 1× NSIG_REF) con G più alto (> 60): la dinamica guidata dal coupling deve dominare sul rumore indipendente per nodo.\n"
                "- Leakage replicato: proiettare il simulato in sensori via leadfield e ricostruire con il kernel eLORETA, così la FC simulata subisce la stessa ortogonalizzazione dell'empirica.\n"
                "\nValori: " + "; ".join(f"G={r['G']:g},{r['noise_mult']:g}×: " +
                                         ", ".join(f"{m} media {f3(g(r, m + '_mean'), 4)} r {f3(g(r, m + '_r'))}" for m in RULE_FC)
                                         for r in rows if r) + "\n")
    rep.set("step1", txt)
    return go

# ------------------------------------------------------------------ step 2
def step2(a, rep, emp, cache_only=False):
    d = os.path.join(a.out, "step2_nodemap")
    mus = np.round(np.linspace(0.05, 0.40, 15), 4); lps = [0.0, 0.1, 0.2, 0.3, 0.4]
    T_s, T_an = 20.0, 10.0
    if a.dry_run: mus, lps = np.array([0.05, 0.22]), [0.0]
    node_jobs = [dict(kind="node", out=a.out, dir=d, lp=float(lp), mu=float(mu), ic=ic, dt=float(a.dt), T_s=T_s, T_an=T_an)
                 for lp in lps for mu in mus for ic in (0, 1)]
    dt_list = [a.dt, 0.1]
    dt_jobs = [wb_job(a.out, d, 20, 0.1, a.mu, 3, 1, a.sim_s, dt, a.speed) for dt in dt_list]
    log(f"===== PASSO 2 — mappa nodo isolato: {len(mus)} mu × {len(lps)} lp × 2 condizioni iniziali "
        f"+ 2b verifica dt ({dt_list})")
    rows = apply_mode(run_jobs("passo 2", node_jobs + dt_jobs, a.workers, cache_only=cache_only), a.fc_mode)
    nrows, drows = rows[:len(node_jobs)], rows[len(node_jobs):]

    # merge initial conditions
    table = []
    for lp in lps:
        for mu in mus:
            rr = [r for r in nrows if r and r.get("status") == "ok" and abs(r["lp"] - lp) < 1e-9 and abs(r["mu"] - mu) < 1e-6]
            if len(rr) < 2:
                table.append(dict(lp=lp, mu=float(mu), cls="errore", amp_ic0=np.nan, amp_ic1=np.nan, freq=np.nan)); continue
            r0, r1 = sorted(rr, key=lambda r: r["ic"])
            cls = r0["cls"] if r0["cls"] == r1["cls"] else "bistabile"
            fr = r0["freq"] if r0["cls"] == "limit cycle" else r1["freq"]
            table.append(dict(lp=lp, mu=float(mu), cls=cls, amp_ic0=r0["amp_pp"], amp_ic1=r1["amp_pp"],
                              freq_ic0=r0["freq"], freq_ic1=r1["freq"], freq=fr))
    write_csv(os.path.join(d, "node_map.csv"), table)

    # mu_c(lp): lowest mu classified "limit cycle", interpolated with the preceding grid value
    mu_c = {}
    notes = []
    for lp in lps:
        tl = [t for t in table if t["lp"] == lp]
        idx = next((i for i, t in enumerate(tl) if t["cls"] == "limit cycle"), None)
        if idx is None:
            mu_c[lp] = None; notes.append(f"lp={lp:g}: nessun limit cycle nel range 0.05–0.40"); continue
        if idx == 0:
            mu_c[lp] = None; notes.append(f"lp={lp:g}: già limit cycle a mu=0.05, biforcazione fuori range"); continue
        t0, t1 = tl[idx - 1], tl[idx]
        # the amplitude jumps (fixed point -> limit cycle of several mV): linear interpolation between the two
        # grid values that bracket the transition = midpoint
        mu_c[lp] = float(round(0.5 * (t0["mu"] + t1["mu"]), 4))
        log(f"passo 2: lp={lp:g} -> mu_c = {mu_c[lp]:.4f} (tra {t0['mu']:.4f} [{t0['cls']}] e {t1['mu']:.4f})")
    json.dump({str(k): v for k, v in mu_c.items()}, open(os.path.join(d, "mu_c.json"), "w"), indent=1)

    # figure: classification and frequency
    plt = _plt()
    from matplotlib.colors import ListedColormap
    cmap_cls = {"fixed point": 0, "limit cycle": 1, "bistabile": 2, "errore": 3}
    C = np.full((len(lps), len(mus)), np.nan); Fq = np.full_like(C, np.nan); Am = np.full_like(C, np.nan)
    for t in table:
        i = lps.index(t["lp"]); j = int(np.argmin(np.abs(mus - t["mu"])))
        C[i, j] = cmap_cls[t["cls"]]; Fq[i, j] = t["freq"]; Am[i, j] = np.nanmax([t["amp_ic0"], t["amp_ic1"]])
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.2))
    ax[0].imshow(C, aspect="auto", origin="lower", cmap=ListedColormap(["#bbbbbb", "#3a7ebf", "#e07b39", "#000000"]),
                 vmin=-0.5, vmax=3.5)
    for i in range(len(lps)):
        for j in range(len(mus)):
            if np.isfinite(Fq[i, j]): ax[0].text(j, i, f"{Fq[i, j]:.1f}", ha="center", va="center", fontsize=7, color="w")
    from matplotlib.patches import Patch
    ax[0].legend(handles=[Patch(color=c, label=l) for c, l in zip(["#bbbbbb", "#3a7ebf", "#e07b39"],
                                                                 ["fixed point", "limit cycle", "bistabile"])],
                 fontsize=7, loc="upper left", bbox_to_anchor=(0, -0.30), ncol=3)
    ax[0].set_title("Classificazione (numeri = frequenza dominante, Hz)")
    im = ax[1].imshow(Fq, aspect="auto", origin="lower", cmap="viridis"); fig.colorbar(im, ax=ax[1], label="Hz")
    ax[1].set_title("Frequenza dominante")
    im = ax[2].imshow(Am, aspect="auto", origin="lower", cmap="magma"); fig.colorbar(im, ax=ax[2], label="mV")
    ax[2].set_title("Ampiezza picco-picco y1−y2 (max tra CI)")
    for x_ in ax:
        x_.set_xticks(range(len(mus))); x_.set_xticklabels([f"{m:.3f}" for m in mus], rotation=60, fontsize=7)
        x_.set_yticks(range(len(lps))); x_.set_yticklabels([f"{l:g}" for l in lps])
        x_.set_xlabel("mu (ms⁻¹)"); x_.set_ylabel("lp")
        for lp, mc in mu_c.items():
            if mc is not None:
                jx = np.interp(mc, mus, np.arange(len(mus))); x_.plot(jx, lps.index(lp), "r|", ms=18, mew=2)
    fig.suptitle("Passo 2 — nodo isolato (HeunDeterministic, nessun rumore); | rossa = mu_c"); fig.tight_layout()
    fig.savefig(os.path.join(d, "step2_nodemap.png"), dpi=130); plt.close(fig)

    # 2b: dt check
    ok_dt = all(r and r.get("status") == "ok" for r in drows)
    if ok_dt:
        r_ref, r_new = drows
        dcog = abs(r_ref["cog_med_sim"] - r_new["cog_med_sim"])
        dpsd = abs(r_ref["psd_rmse"] - r_new["psd_rmse"]); drfc = abs(r_ref["r_fc"] - r_new["r_fc"])
        use01 = bool(dcog < 0.1 and dpsd < 0.05 and drfc < 0.05)
    else:
        dcog = dpsd = drfc = np.nan; use01 = False
    dt_use = 0.1 if use01 else a.dt
    log(f"DECISIONE passo 2b: |ΔCoG|={f3(dcog)} Hz, |Δpsd_rmse|={f3(dpsd)}, |Δr_fc|={f3(drfc)} -> dt = {dt_use:g} ms nei passi 3-4")
    json.dump(dict(dt_use=dt_use, dcog=dcog, dpsd=dpsd, drfc=drfc), open(os.path.join(d, "dt_choice.json"), "w"))

    cols = [("lp", "lp", 1)] + [(f"mu_c", lambda r: f3(r["mu_c"], 4) if r["mu_c"] is not None else "—", 4),
                                ("f al primo LC (Hz)", "f", 1), ("n bistabili", "nb", 0)]
    trows = []
    for lp in lps:
        tl = [t for t in table if t["lp"] == lp]
        lc = [t for t in tl if t["cls"] == "limit cycle"]
        trows.append(dict(lp=lp, mu_c=mu_c[lp], f=lc[0]["freq"] if lc else np.nan, nb=sum(t["cls"] == "bistabile" for t in tl)))
    nb = sum(t["cls"] == "bistabile" for t in table)
    fr = [t["freq"] for t in table if t["cls"] == "limit cycle" and np.isfinite(t["freq"])]
    bullets = [
        "mu_c(lp): " + ", ".join(f"lp={lp:g} → {f3(v, 4) if v is not None else 'nessuna biforcazione'}" for lp, v in mu_c.items()) + ".",
        f"Punti bistabili (classificazione diversa tra CI default TVB e piccola perturbazione dello stato zero): {nb} su {len(table)}.",
        (f"Frequenza dei limit cycle: {min(fr):.1f}–{max(fr):.1f} Hz (mediana {np.median(fr):.1f} Hz)." if fr else
         "Nessun limit cycle trovato nella griglia."),
    ] + (["Note: " + "; ".join(notes) + "."] if notes else [])
    dt_tab = md_table([dict(r, dt_=r["dt"]) for r in drows if r and r.get("status") == "ok"],
                      [("dt (ms)", "dt_", 4), ("CoG α", "cog_med_sim", 3), ("psd_rmse", "psd_rmse", 4), (f"r_fc ({a.fc_mode})", "r_fc", 4),
                       ("obj_fc", "obj_fc", 3), ("obj_spec", "obj_spec", 3), ("tempo sim (s)", "sim_wall_s", 0)])
    bullets.append(f"2b: |ΔCoG| = {f3(dcog)} Hz (soglia 0.1), |Δpsd_rmse| = {f3(dpsd)} (soglia 0.05), |Δr_fc| = {f3(drfc)} (soglia 0.05) → "
                   f"**dt = {dt_use:g} ms** nei passi 3–4.")
    txt = (f"## Passo 2 — Mappa di biforcazione del nodo isolato\n\n"
           f"Griglia mu {mus[0]:.3f}–{mus[-1]:.3f} ({len(mus)} valori) × lp {lps}, {T_s:g} s simulati, ultimi {T_an:g} s analizzati, "
           f"fixed point se ampiezza picco-picco < 0.1 mV. CSV: `step2_nodemap/node_map.csv`; figura `step2_nodemap/step2_nodemap.png`.\n\n"
           + md_table(trows, cols) + "\n### 2b — Verifica di dt (G = 20, lp = 0.1, rumore 3×, seed 1)\n\n" + dt_tab + "\n"
           + "\n".join("- " + b for b in bullets) + "\n")
    rep.set("step2", txt)
    return mu_c, dt_use

# ------------------------------------------------------------------ step 3
def pareto(rows):
    P = []
    for r in rows:
        dom = any((q["obj_fc"] <= r["obj_fc"] and q["obj_spec"] <= r["obj_spec"]) and
                  (q["obj_fc"] < r["obj_fc"] or q["obj_spec"] < r["obj_spec"]) for q in rows)
        if not dom: P.append(r)
    return sorted(P, key=lambda r: r["obj_fc"])

def step3(a, rep, emp, mu_c, dt_use, cache_only=False):
    d = os.path.join(a.out, "step3_grid")
    Gs = [10, 20, 30, 40, 50, 60]; lps = [0.0, 0.1, 0.2, 0.3]
    offs = [-0.06, -0.03, -0.01, 0.02]; fallback = [0.15, 0.22, 0.28, 0.34]
    mu_sets, notes = {}, []
    for lp in lps:
        mc = mu_c.get(lp)
        if mc is None:
            mu_sets[lp] = fallback
            notes.append(f"lp={lp:g}: nessuna biforcazione nel range (o lp non mappato) → mu = {fallback} (fallback)")
        else:
            mu_sets[lp] = [round(float(np.clip(mc + o, 0.05, 0.40)), 4) for o in offs]
    for n_ in notes: log("DECISIONE passo 3: " + n_)
    log("passo 3: valori di mu per lp: " + "; ".join(f"lp={lp:g}: {v}" for lp, v in mu_sets.items()))
    jobs, meta = [], []
    for k, (G, lp) in itertools.product(range(4), itertools.product(Gs, lps)):
        jobs.append(wb_job(a.out, d, G, lp, mu_sets[lp][k], 3, 1, a.sim_s, dt_use, a.speed)); meta.append(k + 1)
    if a.dry_run: jobs, meta = jobs[:2], meta[:2]
    log(f"===== PASSO 3 — griglia G×lp×mu: {len(jobs)} simulazioni, {a.sim_s:g} s, rumore 3×, dt={dt_use:g}")
    rows = apply_mode(run_jobs("passo 3", jobs, a.workers, cache_only=cache_only), a.fc_mode)
    for r, k in zip(rows, meta):
        if r: r["mu_idx"] = k
    write_csv(os.path.join(d, "step3_results.csv"), rows)
    ok = [r for r in rows if r and r.get("status") == "ok" and np.isfinite(r["obj_fc"]) and np.isfinite(r["obj_spec"])]
    P = pareto(ok)
    for r in rows:
        if r: r["pareto"] = any(r is p for p in P)
    write_csv(os.path.join(d, "step3_results.csv"), rows)
    write_csv(os.path.join(d, "step3_pareto.csv"), P)
    log(f"passo 3: {len(ok)} punti validi, fronte di Pareto con {len(P)} punti")

    # figure: per mu index, maps G x lp
    plt = _plt()
    rlab = "r aec_bb vs orth emp" if a.fc_mode == "asym" else "r aec_orth_bb"
    metrics = [("obj_fc_asym", "obj_fc_asym", "viridis_r"), ("obj_fc_sym", "obj_fc_sym", "viridis_r"),
               ("obj_spec", "obj_spec", "viridis_r"), ("r_fc", rlab, "viridis"), ("cog_med_sim", "CoG α (Hz)", "coolwarm")]
    fig, ax = plt.subplots(4, len(metrics), figsize=(4.3 * len(metrics), 14), squeeze=False)
    for k in range(1, 5):
        for c, (m, title, cm) in enumerate(metrics):
            M = np.full((len(lps), len(Gs)), np.nan); Pm = np.zeros_like(M, bool)
            for r in rows:
                if r and r.get("mu_idx") == k and r.get("status") == "ok":
                    i, j = lps.index(r["lp"]), Gs.index(int(r["G"])); M[i, j] = r[m]; Pm[i, j] = r["pareto"]
            x_ = ax[k - 1, c]
            allv = np.array([r[m] for r in rows if r and r.get("status") == "ok" and r.get(m) is not None], float)
            allv = allv[np.isfinite(allv)]
            kw = (dict(vmin=np.median(emp["cog"]) - 3, vmax=np.median(emp["cog"]) + 3) if m == "cog_med_sim" else
                  dict(vmin=allv.min(), vmax=allv.max()) if allv.size else {})       # same scale across mu rows
            im = x_.imshow(M, aspect="auto", origin="lower", cmap=cm, **kw); fig.colorbar(im, ax=x_)
            for i in range(len(lps)):
                for j in range(len(Gs)):
                    if np.isfinite(M[i, j]):
                        x_.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7,
                                color="w" if not Pm[i, j] else "r", fontweight="bold" if Pm[i, j] else None)
                    if Pm[i, j]:
                        x_.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="r", lw=2.5))
            x_.set_xticks(range(len(Gs))); x_.set_xticklabels(Gs); x_.set_yticks(range(len(lps)))
            x_.set_yticklabels([f"{l:g}\nmu={mu_sets[l][k - 1]:.3f}" for l in lps], fontsize=7)
            x_.set_xlabel("G"); x_.set_ylabel("lp")
            x_.set_title(f"{title} — mu idx {k} ({'mu_c' + f'{offs[k - 1]:+.2f}'})")
    fig.suptitle(f"Passo 3 — G × lp per indice di mu (riquadro rosso = fronte di Pareto, fc_mode={a.fc_mode}). CoG empirico {np.median(emp['cog']):.2f} Hz")
    fig.tight_layout(); fig.savefig(os.path.join(d, "step3_maps.png"), dpi=110); plt.close(fig)
    fig, x_ = plt.subplots(figsize=(6.5, 5))
    if ok:
        sc = x_.scatter([r["obj_fc"] for r in ok], [r["obj_spec"] for r in ok], c=[r["lp"] for r in ok], cmap="plasma", s=25)
        fig.colorbar(sc, ax=x_, label="lp")
        x_.plot([r["obj_fc"] for r in P], [r["obj_spec"] for r in P], "r-o", mfc="none", ms=10, label="Pareto")
        for r in P: x_.annotate(f"G{r['G']:g} lp{r['lp']:g} mu{r['mu']:.3f}", (r["obj_fc"], r["obj_spec"]), fontsize=7)
        x_.legend()
    x_.set_xlabel(f"obj_fc ({a.fc_mode})"); x_.set_ylabel("obj_spec"); x_.set_title("Passo 3 — fronte di Pareto")
    fig.tight_layout(); fig.savefig(os.path.join(d, "step3_pareto.png"), dpi=130); plt.close(fig)

    cols = [("G", "G", 0), ("lp", "lp", 1), ("mu", "mu", 4), ("obj_fc_asym", "obj_fc_asym", 2), ("obj_fc_sym", "obj_fc_sym", 2),
            ("obj_spec", "obj_spec", 2), ("r asym", "r_fc_asym", 3), ("r sym", "r_fc_sym", 3),
            ("media aec_bb", "aec_bb_mean", 4), ("media aec_orth_bb", "aec_orth_bb_mean", 4),
            ("r bfc_amato", "bfc_amato_r", 3), ("r pearson_bb", "pearson_bb_r", 3), ("CoG α", "cog_med_sim", 2),
            ("prom.", "prom_med_sim", 3), ("psd_rmse", "psd_rmse", 3), ("no peak", "frac_no_peak", 2)]
    bullets = []
    if ok:
        bf = min(ok, key=lambda r: r["obj_fc"]); bs = min(ok, key=lambda r: r["obj_spec"])
        bullets.append(f"{len(ok)}/{len(jobs)} simulazioni valide; fronte di Pareto (obj_fc_{a.fc_mode}, obj_spec) con {len(P)} punti.")
        bullets.append(f"Migliore obj_fc = {f3(bf['obj_fc'], 2)} a G={bf['G']:g}, lp={bf['lp']:g}, mu={bf['mu']:.4f} "
                       f"(r={f3(bf['r_fc'])}, CoG {f3(bf['cog_med_sim'], 2)} Hz, obj_spec {f3(bf['obj_spec'], 2)}).")
        bullets.append(f"Migliore obj_spec = {f3(bs['obj_spec'], 2)} a G={bs['G']:g}, lp={bs['lp']:g}, mu={bs['mu']:.4f} "
                       f"(CoG {f3(bs['cog_med_sim'], 2)} Hz, r={f3(bs['r_fc'])}, obj_fc {f3(bs['obj_fc'], 2)}).")
        cogE = np.median(emp["cog"])
        comp = [r for r in ok if r["r_fc"] >= 0.2 and abs(r["cog_med_sim"] - cogE) < 0.5]
        bullets.append(f"Punti con r ({a.fc_mode}) ≥ 0.2 e |ΔCoG| < 0.5 Hz (compromesso cercato): {len(comp)}"
                       + (f"; il migliore ha r={f3(max(c['r_fc'] for c in comp))}." if comp else ".")
                       + f" r massimo sym = {f3(max(r['r_fc_sym'] for r in ok))}, asym = {f3(max(r['r_fc_asym'] for r in ok))}.")
        rr = np.array([r["r_fc"] for r in ok]); mm = np.array([r["mu"] - (mu_c.get(r["lp"]) or np.nan) for r in ok])
        good = np.isfinite(mm)
        if good.sum() > 3:
            bullets.append(f"Correlazione tra distanza da mu_c (mu − mu_c) e r di FC: {f3(np.corrcoef(mm[good], rr[good])[0, 1])} "
                           f"(negativa = la FC migliora sotto la biforcazione).")
    bullets.append(f"Scelte applicate: dt = {dt_use:g} ms (da 2b); mu per lp: " + "; ".join(f"lp={lp:g} → {v}" for lp, v in mu_sets.items())
                   + (". Fallback: " + "; ".join(notes) if notes else "") + ".")
    best10 = sorted(ok, key=lambda r: r["obj_fc"] + r["obj_spec"])[:10]
    txt = (f"## Passo 3 — Griglia mirata G × lp × mu ({a.sim_s:g} s, rumore 3×, seed 1, normalizzatori {norm_key(a.sim_s)} s, "
           f"fc_mode = {a.fc_mode})\n\n"
           f"### Fronte di Pareto\n\n" + md_table(P, cols) +
           f"\n### 10 punti con obj_fc + obj_spec più basso\n\n" + md_table(best10, cols) + "\n"
           + "\n".join("- " + b for b in bullets) +
           "\n\nCSV: `step3_grid/step3_results.csv`, `step3_grid/step3_pareto.csv`. Figure: `step3_grid/step3_maps.png`, `step3_grid/step3_pareto.png`.\n")
    rep.set("step3", txt)
    return ok, P

# ------------------------------------------------------------------ step 4
def step4(a, rep, emp, ok, P, dt_use):
    simfc = "aec_bb" if a.fc_mode == "asym" else "aec_orth_bb"
    d = os.path.join(a.out, "step4_confirm")
    if not P:
        rep.set("step4", "## Passo 4 — Conferma\n\nNessun punto valido dal passo 3: conferma non eseguita.\n")
        log("passo 4: nessun punto valido dal passo 3, STOP"); return
    fcs = np.array([r["obj_fc"] for r in ok]); sps = np.array([r["obj_spec"] for r in ok])
    def nsum(r):
        return ((r["obj_fc"] - fcs.min()) / (np.ptp(fcs) or 1)) + ((r["obj_spec"] - sps.min()) / (np.ptp(sps) or 1))
    bf = min(ok, key=lambda r: r["obj_fc"]); bs = min(ok, key=lambda r: r["obj_spec"])
    nmax = 1 if a.dry_run else 6
    sel = []
    for r in [bf, bs] + sorted(P, key=nsum):
        if all((r["G"], r["lp"], r["mu"]) != (s["G"], s["lp"], s["mu"]) for s in sel): sel.append(r)
    sel = sel[:nmax]
    if len(P) > 6: log(f"DECISIONE passo 4: Pareto con {len(P)} punti > 6 → tengo migliore obj_fc, migliore obj_spec "
                       f"e i restanti con somma normalizzata più bassa")
    seeds = [1, 2] if a.dry_run else [1, 2, 3]
    log("DECISIONE passo 4: punti selezionati: " + "; ".join(f"G={r['G']:g} lp={r['lp']:g} mu={r['mu']:.4f}" for r in sel))
    jobs = [wb_job(a.out, d, r["G"], r["lp"], r["mu"], 3, s, a.sim_s4, dt_use, a.speed) for r in sel for s in seeds]
    log(f"===== PASSO 4 — conferma: {len(sel)} punti × seed {seeds}, {a.sim_s4:g} s")
    rows = apply_mode(run_jobs("passo 4", jobs, a.workers), a.fc_mode)
    write_csv(os.path.join(d, "step4_runs.csv"), rows)
    summ = []
    keys = ["obj_fc", "obj_spec", "r_fc", "obj_fc_asym", "obj_fc_sym", "r_fc_asym", "r_fc_sym", "aec_orth_bb_mean", "aec_bb_mean",
            "cog_med_sim", "prom_med_sim", "aec_bb_r", "aec_orth_alpha_r", "bfc_amato_r", "bfc_amato_mean", "pearson_bb_r",
            "psd_rmse", "frac_no_peak", "fc_dmean"]
    for r in sel:
        rr = [q for q in rows if q and q.get("status") == "ok" and q["G"] == r["G"] and q["lp"] == r["lp"] and abs(q["mu"] - r["mu"]) < 1e-9]
        s = dict(G=r["G"], lp=r["lp"], mu=r["mu"], n_seed=len(rr), obj_fc_45=r["obj_fc"], obj_spec_45=r["obj_spec"])
        for k in keys:
            v = np.array([q[k] for q in rr], float)
            s[k + "_m"] = float(np.mean(v)) if len(v) else np.nan
            s[k + "_sd"] = float(np.std(v, ddof=1)) if len(v) > 1 else np.nan
        s["sum_m"] = s["obj_fc_m"] + s["obj_spec_m"]
        summ.append(s)
    write_csv(os.path.join(d, "step4_summary.csv"), summ)
    valid = [s for s in summ if np.isfinite(s["sum_m"])]
    if not valid:
        rep.set("step4", "## Passo 4 — Conferma\n\nNessuna simulazione valida.\n"); return
    best = min(valid, key=lambda s: s["sum_m"])
    log(f"DECISIONE passo 4: punto consigliato G={best['G']:g} lp={best['lp']:g} mu={best['mu']:.4f} "
        f"(obj_fc+obj_spec medio {best['sum_m']:.2f})")

    # final figure for best point, seed 1
    rb = next(q for q in rows if q and q.get("status") == "ok" and q["G"] == best["G"] and q["lp"] == best["lp"]
              and abs(q["mu"] - best["mu"]) < 1e-9 and q["seed"] == min(seeds))
    xs = load_sim_pre(dict(rb, _dir=d))
    feats = rg.features(xs)
    Msim = feats["fc"] if simfc == "aec_orth_bb" else aec_band(xs, 2, 40, False)
    plt = _plt()
    fig, ax = plt.subplots(1, 4, figsize=(20, 4.6))
    fq, ps = psd_mean_log(xs)
    ax[0].plot(fq, ps, "C3", lw=2, label="simulata"); ax[0].plot(fq, emp["lpsd"].mean(1), "k", lw=2, label="empirica")
    ax[0].fill_between(fq, np.percentile(feats["lpsd"], 25, 1), np.percentile(feats["lpsd"], 75, 1), color="C3", alpha=0.2)
    ax[0].fill_between(fq, np.percentile(emp["lpsd"], 25, 1), np.percentile(emp["lpsd"], 75, 1), color="k", alpha=0.15)
    ax[0].set_xlabel("Frequenza (Hz)"); ax[0].set_ylabel("log10 PSD (media 78 regioni, IQR)"); ax[0].legend()
    ax[0].set_title("PSD media")
    vmax = np.percentile(np.abs(np.concatenate([Msim[IU], emp["fc"][IU]])), 99)
    tsim = "AEC orth 2–40 Hz simulata" if simfc == "aec_orth_bb" else "AEC 2–40 Hz (non orth) simulata"
    for x_, M, t in ((ax[1], Msim, tsim), (ax[2], emp["fc"], "AEC orth 2–40 Hz empirica")):
        im = x_.imshow(M, cmap="RdBu_r", vmin=-vmax, vmax=vmax); fig.colorbar(im, ax=x_, fraction=0.046)
        x_.set_title(t); x_.set_xlabel("regione corticale"); x_.set_ylabel("regione corticale")
    rr_ = np.corrcoef(Msim[IU], emp["fc"][IU])[0, 1]
    ax[3].scatter(emp["fc"][IU], Msim[IU], s=3, alpha=0.4)
    ax[3].set_xlabel("AEC orth empirica"); ax[3].set_ylabel(tsim); ax[3].set_title(f"r = {rr_:.3f}")
    fig.suptitle(f"Passo 4 — punto consigliato G={best['G']:g}, lp={best['lp']:g}, mu={best['mu']:.4f}, seed {rb['seed']}, "
                 f"{a.sim_s4:g} s, dt={dt_use:g}")
    fig.tight_layout(); fig.savefig(os.path.join(d, "step4_best.png"), dpi=130); plt.close(fig)

    pm = lambda k, nd=3: (lambda s: f"{f3(s[k + '_m'], nd)} ± {f3(s[k + '_sd'], nd)}")
    cols = [("G", "G", 0), ("lp", "lp", 1), ("mu", "mu", 4), ("n seed", "n_seed", 0),
            ("obj_fc_asym", pm("obj_fc_asym", 2), 2), ("obj_fc_sym", pm("obj_fc_sym", 2), 2),
            ("obj_spec", pm("obj_spec", 2), 2), (f"r_fc ({a.fc_mode})", pm("r_fc"), 3), (f"media FC sim ({simfc})", pm(simfc + "_mean", 4), 4),
            ("r bfc_amato", pm("bfc_amato_r"), 3),
            ("CoG α", pm("cog_med_sim", 2), 2), ("prominenza", pm("prom_med_sim"), 3)]
    cogE = np.median(emp["cog"]); mE = emp["fc"][IU].mean()
    bullets = [
        f"{len(sel)} punti confermati con seed {seeds} a {a.sim_s4:g} s (normalizzatori {norm_key(a.sim_s4)} s).",
        f"Migliore (obj_fc + obj_spec medio minimo = {f3(best['sum_m'], 2)}): G={best['G']:g}, lp={best['lp']:g}, mu={best['mu']:.4f}.",
        f"Stabilità tra seed del punto migliore: sd obj_fc {f3(best['obj_fc_sd'], 2)}, sd obj_spec {f3(best['obj_spec_sd'], 2)}, sd r_fc {f3(best['r_fc_sd'])}.",
        f"Variazione rispetto al passo 3 ({a.sim_s:g} s, seed 1): obj_fc {f3(best['obj_fc_45'], 2)} → {f3(best['obj_fc_m'], 2)}, "
        f"obj_spec {f3(best['obj_spec_45'], 2)} → {f3(best['obj_spec_m'], 2)} (normalizzatori diversi).",
    ]
    rep.set("step4", f"## Passo 4 — Conferma a {a.sim_s4:g} s\n\n" + md_table(summ, cols) + "\n" +
            "\n".join("- " + b for b in bullets) + "\n\nFigura: `step4_confirm/step4_best.png`; CSV `step4_confirm/step4_summary.csv`.\n")

    # conclusion
    lims = []
    if best["r_fc_m"] < 0.5: lims.append(f"r_fc medio {f3(best['r_fc_m'])} resta lontano dal tetto: la struttura spaziale della FC è riprodotta solo in parte.")
    if abs(best["cog_med_sim_m"] - cogE) > 0.3: lims.append(f"CoG alfa {f3(best['cog_med_sim_m'], 2)} Hz contro {f3(cogE, 2)} Hz empirico (scarto {f3(best['cog_med_sim_m'] - cogE, 2)} Hz).")
    if abs(best[simfc + "_mean_m"] - mE) > 0.01: lims.append(f"FC media simulata ({simfc}) {f3(best[simfc + '_mean_m'], 4)} contro {f3(mE, 4)} empirica.")
    if best["frac_no_peak_m"] > 0: lims.append(f"Frazione di regioni senza picco alfa: {f3(best['frac_no_peak_m'], 2)}.")
    lims.append(f"psd_rmse medio {f3(best['psd_rmse_m'])}; r di aec_bb {f3(best['aec_bb_r_m'])} e di aec_orth_alpha {f3(best['aec_orth_alpha_r_m'])}.")
    lims.append("Il fit è su un solo soggetto, un solo seed di rumore per la griglia e senza modello del leakage di sorgente.")
    concl = (f"## Conclusioni\n\n"
             f"- **Punto consigliato**: G = {best['G']:g}, lp = {best['lp']:g}, mu = {best['mu']:.4f}, rumore 3× NSIG_REF, "
             f"dt = {dt_use:g} ms, velocità {a.speed:g} mm/ms. obj_fc = {pm('obj_fc', 2)(best)}, obj_spec = {pm('obj_spec', 2)(best)}.\n"
             f"- **Distanza dal tetto**: r_fc ({a.fc_mode}) = {pm('r_fc')(best)} (sym {pm('r_fc_sym')(best)}, asym {pm('r_fc_asym')(best)}) contro r ≈ {R_CEILING} atteso a 90 s "
             f"({100 * best['r_fc_m'] / R_CEILING:.0f} % del tetto).\n"
             f"- **Limiti residui**:\n" + "".join(f"  - {l}\n" for l in lims) +
             f"- **Prossime prove**: velocità di conduzione (es. 5, 7, 10 mm/ms) al punto consigliato; leakage replicato "
             f"proiettando il simulato in sensori con il leadfield e ricostruendo con il kernel eLORETA prima di calcolare l'AEC ortogonalizzata; "
             f"più seed e regolazione fine di mu attorno a mu_c.\n")
    rep.set("conclusion", concl)

# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pipeline", action="store_true", help="run steps 1-4")
    ap.add_argument("--dry_run", action="store_true", help="6 s simulations, 2 points per step, output jr_out_v2_dry/")
    ap.add_argument("--sim_s", type=float, default=None, help="seconds used (transient excluded) in steps 1-3 (default 45; dry 6)")
    ap.add_argument("--sim_s4", type=float, default=None, help="seconds used in step 4 (default 90; dry 6)")
    ap.add_argument("--mu", type=float, default=rg.MU)
    ap.add_argument("--dt", type=float, default=rg.DT)
    ap.add_argument("--speed", type=float, default=rg.SPEED)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--out", default=None)
    ap.add_argument("--start_step", type=int, default=1, choices=[1, 2, 3, 4],
                    help="first step to simulate; earlier steps only reuse their saved points (no new simulations)")
    ap.add_argument("--fc_mode", choices=["asym", "sym"], default="asym",
                    help="FC objective for Pareto/selection: asym = aec_bb (sim) vs aec_orth_bb (emp); sym = orth vs orth")
    a = ap.parse_args()
    if not a.pipeline:
        ap.print_help(); return
    a.out = os.path.abspath(a.out or os.path.join(HERE, "jr_out_v2_dry" if a.dry_run else "jr_out_v2"))
    a.sim_s = a.sim_s or (6.0 if a.dry_run else 45.0)
    a.sim_s4 = a.sim_s4 or (6.0 if a.dry_run else 90.0)
    a.workers = max(1, min(a.workers, 10))
    os.makedirs(a.out, exist_ok=True)
    log(f"pipeline v2 {'DRY RUN ' if a.dry_run else ''}-> {a.out}")
    log(f"parametri: mu={a.mu} dt={a.dt:g} speed={a.speed:g} sim_s={a.sim_s:g} sim_s4={a.sim_s4:g} workers={a.workers} "
        f"start_step={a.start_step} fc_mode={a.fc_mode}")
    emp = load_empirical(a.out)
    log(f"empirico: CoG mediana {np.median(emp['cog']):.2f} Hz; FC media " +
        ", ".join(f"{m}={emp['fc_' + m][IU].mean():.4f}" for m in FC_NAMES))
    rep = Report(a.out, dict(dry_run=a.dry_run, mu=a.mu, dt=a.dt, speed=a.speed, sim_s=a.sim_s, sim_s4=a.sim_s4, workers=a.workers,
                             fc_mode=a.fc_mode))
    for k in ("step2", "step3", "step4", "conclusion"):         # stale sections are rebuilt below
        rep.sec.pop(k, None)
    if a.start_step > 1: log(f"start_step={a.start_step}: i passi precedenti riusano solo i punti salvati")
    step1(a, rep, emp, cache_only=a.start_step > 1)
    mu_c, dt_use = step2(a, rep, emp, cache_only=a.start_step > 2)
    ok, P = step3(a, rep, emp, mu_c, dt_use, cache_only=a.start_step > 3)
    step4(a, rep, emp, ok, P, dt_use)
    log(f"pipeline COMPLETATA in {fmt_t(time.time() - T_START)}. Report: {os.path.join(a.out, 'REPORT.md')}")

if __name__ == "__main__":
    main()
