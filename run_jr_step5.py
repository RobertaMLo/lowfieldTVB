#!/usr/bin/env python3
"""
run_jr_step5.py -- step 5 of the Jansen-Rit whole-brain pipeline (HC01): alpha-tuned node near the bifurcation.

Question: does the FC pattern found near the bifurcation (lp = 0.3, theta node) survive when the node is
tuned to alpha, and is any change due to the node frequency or to the conduction delays?

Time scaling k (run_jr_v2.jr_params): a -> k a, b -> k b, A -> k A, B -> k B. For the isolated node this is an
exact rescaling of time (z(t) = y(k t)): frequencies x k, same fixed points, same bifurcation in mu.
In the network the delays (tract length / speed) are not rescaled, and neither is the additive noise on y4.

  python run_jr_step5.py env --tag mac        versions -> results/step5/env_mac.txt
  python run_jr_step5.py muc                  mu_c(k) on the isolated node -> results/step5/mu_c_by_k.csv
  python run_jr_step5.py dtcheck              dt 0.1 vs 0.05 at k = 2 (whole brain, 45 s) -> config.json "dt"
  python run_jr_step5.py grid --speed 3       15 runs (5 k x 3 seeds, 90 s) -> step5_speed3.csv, psd_speed3_k*_seed*.npz
  python run_jr_step5.py merge                step5_speed3.csv + step5_speed8.csv -> summary, figures, REPORT.md section

Settings live in results/step5/config.json (created with the defaults below on first use).
"""
import os, sys, json, csv, argparse, platform
import run_jr_v2 as v                              # sets the *_NUM_THREADS env vars (via run_grid_JR) before numpy
import numpy as np
from scipy.signal import welch

rg = v.rg
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "step5")
CFG_F = os.path.join(OUT, "config.json")
DEFAULT_CFG = dict(
    lp=0.3, G=10.0, k_list=[1.0, 1.25, 1.5, 1.75, 2.0], noise_mult=3.0, sim_s=90.0, seeds=[1, 2, 3],
    speed=3.0, dt=0.1, workers=10, fc_mode="asym",
    node=dict(mu_min=0.10, mu_max=0.25, mu_step=0.0025, T_s=20.0, T_an=10.0, dt=rg.DT, amp_lc=0.1),
    mu_offset=0.02,
    dtcheck=dict(dt_list=[0.1, 0.05], sim_s=45.0, seed=1, k=2.0, thr_cog=0.1, thr_psd=0.05, thr_rfc=0.05),
    peak_band=[2.0, 20.0], alpha_band=[8.0, 12.0], aper_fit=[2.0, 40.0], aper_excl=[7.0, 14.0],
    hold_ratio=0.75,
)

# ------------------------------------------------------------------ config / io
def load_cfg():
    os.makedirs(OUT, exist_ok=True)
    cfg = json.load(open(CFG_F)) if os.path.exists(CFG_F) else {}
    for kk, vv in DEFAULT_CFG.items():
        cfg.setdefault(kk, vv)
    json.dump(cfg, open(CFG_F, "w"), indent=1)
    return cfg

def save_cfg(cfg):
    json.dump(cfg, open(CFG_F, "w"), indent=1)

def kstr(k):
    return f"{float(k):g}"

# ------------------------------------------------------------------ env
PKGS = [("numpy", "numpy"), ("scipy", "scipy"), ("numba", "numba"), ("tvb-library", "tvb"), ("matplotlib", "matplotlib")]

def env_versions():
    from importlib import metadata
    d = {"python": platform.python_version()}
    for dist, mod in PKGS:
        try:
            d[dist] = metadata.version(dist)
        except metadata.PackageNotFoundError:
            try:
                d[dist] = __import__(mod).__version__
            except Exception:
                d[dist] = "non installato"
    return d

def cmd_env(a, cfg):
    d = env_versions()
    f = os.path.join(OUT, f"env_{a.tag}.txt")
    with open(f, "w") as fh:
        fh.write(f"# {platform.platform()} | {platform.machine()} | {sys.executable}\n")
        for kk, vv in d.items():
            fh.write(f"{kk}={vv}\n")
    v.log(f"versioni -> {f}: " + ", ".join(f"{kk} {vv}" for kk, vv in d.items()))

def read_env(f):
    return dict(l.strip().split("=", 1) for l in open(f) if "=" in l and not l.startswith("#"))

# ------------------------------------------------------------------ new spectral metrics
def psd_regions(xp):
    """Welch as run_grid_JR.spectral (Hann 2 s, 50 %): f, P (freq x regions)."""
    return welch(xp, fs=rg.FS, nperseg=int(2 * rg.FS), noverlap=int(rg.FS), axis=0)

def peak_metrics(f, P, cfg):
    """Per region, then median over regions:
    peak_dom  = frequency of the PSD maximum in peak_band (2-20 Hz);
    alpha_prom = max over alpha_band (8-12 Hz) of log10 P minus the aperiodic fit (linear in log-log on
                 aper_fit 2-40 Hz excluding aper_excl 7-14 Hz), in log10 units;
    peak_detr = frequency of the maximum above the aperiodic fit in peak_band (extra, not requested)."""
    pb = (f >= cfg["peak_band"][0]) & (f <= cfg["peak_band"][1])
    ab = (f >= cfg["alpha_band"][0]) & (f <= cfg["alpha_band"][1])
    fit = (f >= cfg["aper_fit"][0]) & (f <= cfg["aper_fit"][1]) & ~((f >= cfg["aper_excl"][0]) & (f <= cfg["aper_excl"][1]))
    lf = np.log10(f[fit]); lP = np.log10(P)
    pk = f[pb][np.argmax(P[pb], 0)]
    prom = np.empty(P.shape[1]); pkd = np.empty(P.shape[1])
    for r in range(P.shape[1]):
        b = np.polyfit(lf, lP[fit, r], 1)
        res = lP[:, r] - np.polyval(b, np.log10(np.where(f > 0, f, np.nan)))
        prom[r] = res[ab].max(); pkd[r] = f[pb][np.argmax(res[pb])]
    return dict(peak_dom=float(np.median(pk)), alpha_prom=float(np.median(prom)), peak_detr=float(np.median(pkd)),
                frac_peak_alpha=float(np.mean((pk >= cfg["alpha_band"][0]) & (pk <= cfg["alpha_band"][1]))))

# ------------------------------------------------------------------ jobs
def node_job(d, lp, mu, ic, k, nc):
    return dict(kind="node", out=OUT, dir=d, lp=float(lp), mu=round(float(mu), 4), ic=int(ic), dt=float(nc["dt"]),
                T_s=float(nc["T_s"]), T_an=float(nc["T_an"]), k=float(k))

def wb_job_k(d, G, lp, mu, noise_mult, seed, sim_s, dt, speed, k):
    j = v.wb_job(OUT, d, G, lp, mu, noise_mult, seed, sim_s, dt, speed)
    j["k"] = float(k)
    return j

# ------------------------------------------------------------------ mu_c(k)
def cmd_muc(a, cfg):
    nc = cfg["node"]; lp = cfg["lp"]; ks = cfg["k_list"]
    d = os.path.join(OUT, "node")
    mus = np.round(np.arange(nc["mu_min"], nc["mu_max"] + nc["mu_step"] / 2, nc["mu_step"]), 4)
    jobs = [node_job(d, lp, mu, ic, k, nc) for k in ks for mu in mus for ic in (0, 1)]
    v.log(f"===== PASSO 5 — mu_c(k) nodo isolato: lp={lp:g}, k={ks}, {len(mus)} mu ({mus[0]:.4f}–{mus[-1]:.4f}, "
          f"passo {nc['mu_step']:g}) × 2 CI, {nc['T_s']:g} s (ultimi {nc['T_an']:g} s), dt={nc['dt']:g} ms")
    rows = v.run_jobs("passo 5 nodo", jobs, a.workers or cfg["workers"])
    def cls_of(k, mu, rr):
        q = [r for r in rr if r and r.get("status") == "ok" and abs(r["k"] - k) < 1e-9 and abs(r["mu"] - mu) < 1e-6]
        if len(q) < 2: return "errore", np.nan, np.nan
        r0, r1 = sorted(q, key=lambda r: r["ic"])
        c = r0["cls"] if r0["cls"] == r1["cls"] else "bistabile"
        fr = r0["freq"] if r0["cls"] == "limit cycle" else r1["freq"]
        return c, fr, max(r0["amp_pp"], r1["amp_pp"])
    table, out = [], []
    for k in ks:
        tl = []
        for mu in mus:
            c, fr, amp = cls_of(k, mu, rows)
            tl.append(dict(k=k, mu=float(mu), cls=c, freq=fr, amp_pp=amp))
        table += tl
        idx = next((i for i, t in enumerate(tl) if t["cls"] == "limit cycle"), None)
        if idx is None or idx == 0:
            out.append(dict(k=k, mu_c=np.nan, mu_below=np.nan, mu_above=np.nan, cls_below="", f_above=np.nan,
                            mu_run=np.nan, f_run=np.nan, n_bistable=sum(t["cls"] == "bistabile" for t in tl),
                            note="nessun limit cycle" if idx is None else "limit cycle già al primo mu"))
            continue
        t0, t1 = tl[idx - 1], tl[idx]
        mu_c = round(0.5 * (t0["mu"] + t1["mu"]), 5)
        out.append(dict(k=k, mu_c=mu_c, mu_below=t0["mu"], mu_above=t1["mu"], cls_below=t0["cls"], f_above=t1["freq"],
                        mu_run=round(mu_c + cfg["mu_offset"], 4), f_run=np.nan,
                        n_bistable=sum(t["cls"] == "bistabile" for t in tl), note=""))
    # frequency at mu_c + offset (one extra node point per k, both initial conditions)
    ex = [node_job(d, lp, o["mu_run"], ic, o["k"], nc) for o in out if np.isfinite(o["mu_run"]) for ic in (0, 1)]
    exr = v.run_jobs("passo 5 nodo mu_c+0.02", ex, a.workers or cfg["workers"])
    for o in out:
        if np.isfinite(o["mu_run"]):
            c, fr, amp = cls_of(o["k"], o["mu_run"], exr)
            o["f_run"] = fr; o["cls_run"] = c; o["amp_run"] = amp
    f1 = next((o for o in out if o["k"] == 1.0), out[0])
    for o in out:
        o["f_above_ratio"] = o["f_above"] / f1["f_above"] if f1["f_above"] else np.nan
        o["f_run_ratio"] = o["f_run"] / f1["f_run"] if f1["f_run"] else np.nan
        o["dmu_c_vs_k1"] = o["mu_c"] - f1["mu_c"]
    v.write_csv(os.path.join(OUT, "mu_c_by_k.csv"), out)
    v.write_csv(os.path.join(OUT, "node_map_by_k.csv"), table)
    v.log("mu_c(k): " + "; ".join(f"k={o['k']:g} mu_c={o['mu_c']} f_sopra={o['f_above']} Hz f(mu_c+0.02)={o['f_run']} Hz"
                                  for o in out))
    dmax = np.nanmax(np.abs([o["dmu_c_vs_k1"] for o in out]))
    ok = bool(np.isfinite(dmax) and dmax <= nc["mu_step"] + 1e-9 and all(np.isfinite(o["mu_c"]) for o in out))
    cfg["mu_c_check"] = dict(max_abs_dmu_c=float(dmax), step=nc["mu_step"], passed=ok)
    save_cfg(cfg)
    if not ok:
        v.log(f"STOP: mu_c cambia con k di {dmax:.4f} (> un passo di griglia {nc['mu_step']:g}). Non proseguire.")
        sys.exit(2)
    v.log(f"controllo mu_c superato: max |Δmu_c| = {dmax:.4f} ≤ {nc['mu_step']:g}")

def read_muc():
    f = os.path.join(OUT, "mu_c_by_k.csv")
    if not os.path.exists(f): sys.exit("manca results/step5/mu_c_by_k.csv: esegui prima 'muc'")
    return {float(r["k"]): float(r["mu_run"]) for r in csv.DictReader(open(f))}

# ------------------------------------------------------------------ dt check
def cmd_dtcheck(a, cfg):
    dc = cfg["dtcheck"]; mu_run = read_muc()
    k = dc["k"]; speed = a.speed if a.speed is not None else cfg["speed"]
    d = os.path.join(OUT, "dtcheck")
    jobs = [wb_job_k(d, cfg["G"], cfg["lp"], mu_run[k], cfg["noise_mult"], dc["seed"], dc["sim_s"], dt, speed, k)
            for dt in dc["dt_list"]]
    v.log(f"===== PASSO 5 — controllo dt a k={k:g}: G={cfg['G']:g} lp={cfg['lp']:g} mu={mu_run[k]:.4f} "
          f"rumore {cfg['noise_mult']:g}×, {speed:g} mm/ms, seed {dc['seed']}, {dc['sim_s']:g} s, dt {dc['dt_list']}")
    rows = v.apply_mode(v.run_jobs("passo 5 dt", jobs, a.workers or cfg["workers"]), cfg["fc_mode"])
    if not all(r and r.get("status") == "ok" for r in rows):
        sys.exit("controllo dt: simulazione non valida, vedi i JSON in results/step5/dtcheck/points")
    for r in rows:
        r.update(peak_metrics(*psd_regions(v.load_sim_pre(dict(r, _dir=d))), cfg))
    r1, r2 = rows
    dd = dict(dcog=abs(r1["cog_med_sim"] - r2["cog_med_sim"]), dpsd=abs(r1["psd_rmse"] - r2["psd_rmse"]),
              drfc=abs(r1["r_fc"] - r2["r_fc"]), dpeak=abs(r1["peak_dom"] - r2["peak_dom"]))
    passed = dd["dcog"] < dc["thr_cog"] and dd["dpsd"] < dc["thr_psd"] and dd["drfc"] < dc["thr_rfc"]
    dt_use = dc["dt_list"][0] if passed else min(dc["dt_list"])
    v.write_csv(os.path.join(OUT, "dtcheck.csv"), rows)
    cfg["dt"] = dt_use
    cfg["dtcheck_result"] = dict({kk: float(vv) for kk, vv in dd.items()}, passed=bool(passed),
                                 values={f"dt{r['dt']:g}": dict(cog=r["cog_med_sim"], psd_rmse=r["psd_rmse"], r_fc=r["r_fc"],
                                                                peak_dom=r["peak_dom"], alpha_prom=r["alpha_prom"])
                                         for r in rows})
    save_cfg(cfg)
    v.log(f"DECISIONE passo 5 dt: |ΔCoG|={dd['dcog']:.3f} Hz, |Δpsd_rmse|={dd['dpsd']:.3f}, |Δr_fc|={dd['drfc']:.3f} "
          f"-> dt = {dt_use:g} ms (scritto in config.json)")

# ------------------------------------------------------------------ grid
def cmd_grid(a, cfg):
    mu_run = read_muc()
    speed = a.speed if a.speed is not None else cfg["speed"]
    d = os.path.join(OUT, "grid")
    jobs = [wb_job_k(d, cfg["G"], cfg["lp"], mu_run[float(k)], cfg["noise_mult"], s, cfg["sim_s"], cfg["dt"], speed, k)
            for k in cfg["k_list"] for s in cfg["seeds"]]
    v.log(f"===== PASSO 5 — griglia {speed:g} mm/ms: G={cfg['G']:g} lp={cfg['lp']:g} k={cfg['k_list']} seed={cfg['seeds']} "
          f"mu=mu_c(k)+{cfg['mu_offset']:g} {mu_run} rumore {cfg['noise_mult']:g}×, {cfg['sim_s']:g} s, dt={cfg['dt']:g}")
    rows = v.apply_mode(v.run_jobs(f"passo 5 griglia v{speed:g}", jobs, a.workers or cfg["workers"]), cfg["fc_mode"])
    out = []
    for r in rows:
        if not r: continue
        if r.get("status") == "ok":
            f, P = psd_regions(v.load_sim_pre(dict(r, _dir=d)))
            r.update(peak_metrics(f, P, cfg))
            b = f <= 45
            np.savez(os.path.join(OUT, f"psd_speed{speed:g}_k{kstr(r['k'])}_seed{r['seed']}.npz"),
                     f=f[b], psd=P[b], G=r["G"], lp=r["lp"], mu=r["mu"], k=r["k"], speed=r["speed"], seed=r["seed"])
        out.append(r)
    v.write_csv(os.path.join(OUT, f"step5_speed{speed:g}.csv"), out)
    v.log(f"griglia {speed:g} mm/ms: {sum(r.get('status') == 'ok' for r in out)}/{len(jobs)} run validi -> "
          f"results/step5/step5_speed{speed:g}.csv")

# ------------------------------------------------------------------ merge
SUMM_KEYS = ["peak_dom", "alpha_prom", "r_fc", "fc_dmean", "obj_spec", "peak_detr", "cog_med_sim", "psd_rmse", "frac_no_peak"]

def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return x

def cmd_merge(a, cfg):
    fm, fl = os.path.join(OUT, "env_mac.txt"), os.path.join(OUT, "env_lab.txt")
    env_note = ""
    if os.path.exists(fm) and os.path.exists(fl):
        em, el = read_env(fm), read_env(fl)
        diff = {kk: (em.get(kk), el.get(kk)) for kk in sorted(set(em) | set(el)) if em.get(kk) != el.get(kk)}
        if diff:
            env_note = "Versioni diverse tra Mac e PC di laboratorio: " + "; ".join(f"{kk} {m} (Mac) vs {l} (lab)" for kk, (m, l) in diff.items())
            v.log("ATTENZIONE: " + env_note)
        else:
            v.log("env_mac.txt e env_lab.txt: stesse versioni")
    else:
        env_note = "env_mac.txt o env_lab.txt mancante: versioni non confrontate"
        v.log("ATTENZIONE: " + env_note)
    rows = []
    speeds = a.speeds or [3.0, 8.0]
    for sp in speeds:
        f = os.path.join(OUT, f"step5_speed{sp:g}.csv")
        if not os.path.exists(f): sys.exit(f"manca {f}")
        rows += [{kk: _num(vv) for kk, vv in r.items()} for r in csv.DictReader(open(f)) if r.get("status") == "ok"]
    summ = []
    for sp in speeds:
        for k in cfg["k_list"]:
            rr = [r for r in rows if r["speed"] == sp and abs(r["k"] - k) < 1e-9]
            s = dict(speed=sp, k=k, mu=rr[0]["mu"] if rr else np.nan, n_seed=len(rr))
            for kk in SUMM_KEYS:
                x = np.array([r[kk] for r in rr], float)
                s[kk + "_m"] = float(np.mean(x)) if len(x) else np.nan
                s[kk + "_sd"] = float(np.std(x, ddof=1)) if len(x) > 1 else np.nan
            summ.append(s)
    v.write_csv(os.path.join(OUT, "step5_summary.csv"), summ)
    emp = v.load_empirical(OUT)
    plt = v._plt()
    # r_fc vs dominant peak
    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    for i, sp in enumerate(speeds):
        S = [s for s in summ if s["speed"] == sp]
        x = [s["peak_dom_m"] for s in S]; y = [s["r_fc_m"] for s in S]
        ax.errorbar(x, y, xerr=[s["peak_dom_sd"] for s in S], yerr=[s["r_fc_sd"] for s in S], marker="o", capsize=3,
                    color=f"C{i}", label=f"{sp:g} mm/ms")
        for s in S:
            ax.annotate(f"k={s['k']:g}", (s["peak_dom_m"], s["r_fc_m"]), textcoords="offset points", xytext=(4, 4),
                        fontsize=8, color=f"C{i}")
    ax.axvspan(8, 12, color="0.9", zorder=0, label="alfa 8–12 Hz")
    ax.axvline(np.median(empirical_peak(emp, cfg)), color="k", ls="--", lw=1, label="picco empirico (mediana)")
    ax.set_xlabel("picco dominante 2–20 Hz (mediana 78 regioni, Hz)")
    ax.set_ylabel(f"r_fc ({cfg['fc_mode']})")
    ax.set_title(f"Passo 5 — G={cfg['G']:g}, lp={cfg['lp']:g}, mu=mu_c(k)+{cfg['mu_offset']:g}; media ± SD su {len(cfg['seeds'])} seed")
    ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(os.path.join(OUT, "step5_rfc_vs_peak.png"), dpi=130); plt.close(fig)
    # PSD by k
    fig, axs = plt.subplots(1, len(speeds), figsize=(6 * len(speeds), 4.6), sharey=True, squeeze=False)
    cmap = plt.get_cmap("viridis")
    fe = np.arange(2, 40.01, 0.5)
    for ax, sp in zip(axs[0], speeds):
        for i, k in enumerate(cfg["k_list"]):
            L = []
            for s in cfg["seeds"]:
                fn = os.path.join(OUT, f"psd_speed{sp:g}_k{kstr(k)}_seed{s}.npz")
                if os.path.exists(fn):
                    z = np.load(fn); b = (z["f"] >= 2) & (z["f"] <= 40)
                    L.append(np.log10(z["psd"][b]).mean(1)); fq = z["f"][b]
            if L:
                ax.plot(fq, np.mean(L, 0), color=cmap(i / max(1, len(cfg["k_list"]) - 1)), lw=1.8, label=f"k={k:g}")
        ax.plot(fe, emp["lpsd"].mean(1), "k", lw=2.2, label="empirica")
        ax.axvspan(8, 12, color="0.92", zorder=0)
        ax.set_title(f"{sp:g} mm/ms"); ax.set_xlabel("Frequenza (Hz)")
        ax.legend(fontsize=8)
    axs[0][0].set_ylabel("log10 PSD (media 78 regioni e seed)")
    fig.suptitle(f"Passo 5 — PSD media per k (G={cfg['G']:g}, lp={cfg['lp']:g}, mu=mu_c(k)+{cfg['mu_offset']:g})")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "step5_psd_by_k.png"), dpi=130); plt.close(fig)
    write_report(cfg, summ, speeds, env_note, emp)

def empirical_peak(emp, cfg):
    X = v.empirical_X()
    f, P = psd_regions(X)
    pb = (f >= cfg["peak_band"][0]) & (f <= cfg["peak_band"][1])
    return f[pb][np.argmax(P[pb], 0)]

def write_report(cfg, summ, speeds, env_note, emp):
    f3 = v.f3
    pm = lambda kk, nd=3: (lambda s: f"{f3(s[kk + '_m'], nd)} ± {f3(s[kk + '_sd'], nd)}")
    cols = [("v (mm/ms)", "speed", 0), ("k", "k", 2), ("mu", "mu", 4), ("n", "n_seed", 0),
            ("picco dom. (Hz)", pm("peak_dom", 2), 2), ("prom. alfa", pm("alpha_prom", 2), 2),
            (f"r_fc ({cfg['fc_mode']})", pm("r_fc"), 3), ("fc_dmean", pm("fc_dmean", 4), 4), ("obj_spec", pm("obj_spec", 2), 2)]
    fpe = np.median(empirical_peak(emp, cfg))
    hold, lines = {}, []
    for sp in speeds:
        S = [s for s in summ if s["speed"] == sp]
        ref = next(s for s in S if s["k"] == 1.0)
        A = [s for s in S if cfg["alpha_band"][0] <= s["peak_dom_m"] <= cfg["alpha_band"][1]]
        if not A:
            hold[sp] = None
            lines.append(f"{sp:g} mm/ms: nessun k porta il picco dominante in 8–12 Hz.")
            continue
        best = max(A, key=lambda s: s["r_fc_m"])
        hold[sp] = best["r_fc_m"] >= cfg["hold_ratio"] * ref["r_fc_m"]
        lines.append(f"{sp:g} mm/ms: r_fc a k=1 = {f3(ref['r_fc_m'])} (picco {f3(ref['peak_dom_m'], 2)} Hz); in alfa il migliore è "
                     f"k={best['k']:g} con r_fc = {f3(best['r_fc_m'])} ± {f3(best['r_fc_sd'])} (picco {f3(best['peak_dom_m'], 2)} Hz, "
                     f"{100 * best['r_fc_m'] / ref['r_fc_m']:.0f} % di k=1) → {'regge' if hold[sp] else 'crolla'}.")
    h3, h8 = hold.get(3.0), hold.get(8.0)
    if h3 is None or h8 is None:
        scen = "non determinabile (a una velocità nessun k raggiunge l'alfa)"
    elif h3 and h8:
        scen = "(a) r_fc resta alto in alfa a entrambe le velocità"
    elif h8 and not h3:
        scen = "(b) r_fc regge solo a 8 mm/ms"
    elif not h3 and not h8:
        scen = "(c) r_fc crolla a entrambe le velocità"
    else:
        scen = "fuori dai tre scenari previsti: r_fc regge solo a 3 mm/ms"
    mc = [r for r in csv.DictReader(open(os.path.join(OUT, "mu_c_by_k.csv")))]
    txt = (f"## Passo 5 — Nodo accordato in alfa vicino alla biforcazione (scala temporale k)\n\n"
           f"Nodo: a, b, A, B × k dopo la mappatura di lp (A/a e B/b costanti: per il nodo isolato è un riscalamento esatto del "
           f"tempo). G = {cfg['G']:g}, lp = {cfg['lp']:g}, mu = mu_c(k) + {cfg['mu_offset']:g}, rumore {cfg['noise_mult']:g}× NSIG_REF "
           f"(non riscalato con k), {cfg['sim_s']:g} s, seed {cfg['seeds']}, dt = {cfg['dt']:g} ms, velocità {', '.join(f'{s:g}' for s in speeds)} mm/ms. "
           f"Ritardi non riscalati.\n\n"
           f"mu_c(k) sul nodo isolato: " + "; ".join(f"k={float(r['k']):g} → {r['mu_c']} (f sopra mu_c {f3(r['f_above'], 1)} Hz, "
                                                     f"a mu_c+{cfg['mu_offset']:g} {f3(r['f_run'], 1)} Hz)" for r in mc) + ".\n\n"
           f"Metriche nuove (per regione, poi mediana sulle 78): picco dominante = massimo della PSD in 2–20 Hz; prominenza alfa = "
           f"massimo in 8–12 Hz di log10 PSD meno il fit aperiodico lineare log-log su 2–40 Hz escluso 7–14 Hz. "
           f"Picco dominante empirico (mediana): {f3(fpe, 2)} Hz.\n\n"
           + v.md_table(summ, cols) + "\n"
           + "\n".join("- " + l for l in lines) + "\n"
           f"- Criterio: r_fc \"regge\" se il miglior k con picco dominante in 8–12 Hz ha r_fc medio ≥ {cfg['hold_ratio']:g} × r_fc a k = 1 "
           f"alla stessa velocità.\n"
           f"- **Scenario osservato: {scen}.**\n"
           + (f"- {env_note}\n" if env_note else "")
           + "\nCSV: `results/step5/step5_summary.csv`, `step5_speed*.csv`, `mu_c_by_k.csv`. "
             "Figure: `results/step5/step5_rfc_vs_peak.png`, `results/step5/step5_psd_by_k.png`.\n")
    rdir = os.path.join(HERE, "jr_out_v2")
    sec_f = os.path.join(rdir, "report_sections.json")
    sec = json.load(open(sec_f)) if os.path.exists(sec_f) else {}
    sec["step5"] = txt; json.dump(sec, open(sec_f, "w"), indent=1)
    rf = os.path.join(rdir, "REPORT.md")
    R = open(rf).read()
    i = R.find("## Passo 5")
    if i >= 0:
        j = R.find("\n## ", i + 5); R = R[:i] + R[j + 1:] if j >= 0 else R[:i]
    j = R.find("## Conclusioni")
    R = (R[:j] + txt + "\n" + R[j:]) if j >= 0 else (R.rstrip("\n") + "\n\n" + txt)
    open(rf, "w").write(R)
    v.log(f"REPORT.md aggiornato (Passo 5). Scenario: {scen}")

# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["env", "muc", "dtcheck", "grid", "merge"])
    ap.add_argument("--tag", default="mac", help="env: suffix of env_<tag>.txt (mac, lab)")
    ap.add_argument("--speed", type=float, default=None, help="conduction speed (mm/ms); default from config.json")
    ap.add_argument("--speeds", type=float, nargs="+", default=None, help="merge: speeds to merge (default 3 8)")
    ap.add_argument("--workers", type=int, default=None, help="parallel processes (default from config.json, max 10)")
    a = ap.parse_args()
    cfg = load_cfg()
    if a.workers: a.workers = max(1, min(a.workers, 10))
    {"env": cmd_env, "muc": cmd_muc, "dtcheck": cmd_dtcheck, "grid": cmd_grid, "merge": cmd_merge}[a.cmd](a, cfg)

if __name__ == "__main__":
    main()
