import matplotlib
matplotlib.use('Agg')  # backend non interattivo per SLURM (no display)
import matplotlib.pyplot as plt
import numpy as np
from tvb.simulator.lab import *
import pandas as pd
from multiprocessing import Pool
import os
import time

from utils_optim import *
from utils_myoptimizer import *
from utils_mypsd import *

## ---------------------------------------------------------------------------------------------------------------------
## ------------------------------------- CONFIG PATHS ------------------------------------------------------------------
## ---------------------------------------------------------------------------------------------------------------------

root_path = '/g100_work/try26_marchett/lowfieldTVB'

out_dir      = os.path.join(root_path, 'test_output_optim')
out_dir_img  = os.path.join(out_dir, 'img')
out_dir_data = os.path.join(out_dir, 'data')

os.makedirs(out_dir, exist_ok=True)
os.makedirs(out_dir_img, exist_ok=True)
os.makedirs(out_dir_data, exist_ok=True)

pathSC       = os.path.join(root_path, 'LOWFIELD_TVB/HC01/Connectome/SC_dir_hyper.zip')
regions_name = np.loadtxt(os.path.join(root_path, 'LOWFIELD_TVB/HC01/regions_labels.txt'), dtype=str)

## ---------------------------------------------------------------------------------------------------------------------
## ------------------------------------- PARAMS SET-UP -----------------------------------------------------------------
## ---------------------------------------------------------------------------------------------------------------------

## EEG
data         = os.path.join(root_path, 'LOWFIELD_TVB/HC01/EEG/HC01_WB.txt')
EEG_exp_full = np.loadtxt(data, dtype=float, delimiter=' ')   # time x regions
exp_eeg      = EEG_exp_full[30000:50000, :]

## simulation params
dt             = 2 ** -4
period_mon_avg = 2 ** -2
fsamp          = 250
period_mon_eeg = (1 / fsamp) * 1e3
sim_len        = 20000
ttrans         = 1000

## noise sigma (scalar, safe for multiprocessing -- no mod.a dependency)
sigma_val = 0.1 * 3.25 * (.320 - .120) * 50e-7

## parallelization
N_JOBS = 8   # deve corrispondere a cpus-per-task in SLURM


## ---------------------------------------------------------------------------------------------------------------------
## ------------------------------------- STANDALONE WORKER FUNCTION ----------------------------------------------------
## ---------------------------------------------------------------------------------------------------------------------

def evaluate_single(args):
    """
    Funzione standalone (non metodo di classe) necessaria per multiprocessing.Pool.
    Riceve solo scalari e path -- nessun oggetto TVB viene pickled.
    Ogni worker costruisce i propri oggetti TVB internamente.
    """
    (G_val, lp_val,
     pathSC_w, sim_len_w, ttrans_w,
     dt_w, sigma_val_w, period_mon_eeg_w,
     fsamp_w, window_length_w, overlap_w,
     fc_w, order_w,
     bands_w, regions_name_w, threshold_ratio_w,
     ratio_exp_w) = args

    try:
        ## --- ricostruzione oggetti TVB dentro il worker ---
        con_w = connectivity.Connectivity.from_file(pathSC_w)
        con_w.configure()

        tau_e, tau_i = update_tau_from_lp(lp_val)
        a = 1.0 / tau_e
        b = 1.0 / tau_i

        mod_w = models.JansenRit(mu=np.array(0.9), v0=np.array(6.0),
                                  a=np.array([a]), b=np.array([b]))

        sigma_w = np.zeros(6)
        sigma_w[4] = sigma_val_w
        hiss_w    = noise.Additive(nsig=sigma_w)
        heunint_w = integrators.HeunStochastic(dt=dt_w, noise=hiss_w)
        mon_w     = monitors.TemporalAverage(period=period_mon_eeg_w)

        G = np.array(G_val)

        sim = simulator.Simulator(
            simulation_length=sim_len_w,
            model=mod_w,
            connectivity=con_w,
            coupling=coupling.SigmoidalJansenRit(a=G),
            conduction_speed=np.float64(con_w.speed),
            integrator=heunint_w,
            monitors=(mon_w,)
        )
        sim.configure()
        [(t, x)] = sim.run()

        ## --- calcolo errori ---
        filt_eeg = lowpass_signal(x[ttrans_w:, 0, :, :].squeeze(),
                                  fc=fc_w, fs=fsamp_w, order=order_w)
        sim_signals = filt_eeg.T

        _, _, _, _, band_psd_dict_sim = analyze_populations_with_averaged_psd_bands(
            sim_signals, fsamp_w, window_length_w, overlap_w,
            bands_w, regions_name_w, threshold_ratio_w
        )

        ratio_sim = band_psd_dict_sim["alpha"]["dominant_psd"] / (
            band_psd_dict_sim["delta"]["dominant_psd"] +
            band_psd_dict_sim["theta"]["dominant_psd"]
        )

        psd_error = abs(ratio_sim - ratio_exp_w)

        ## mean error (min/max empirico precalcolato e passato come ratio_exp_w companion)
        ## nota: norm_eeg_exp_mean e norm_eeg_exp_minmax passati separatamente
        norm_filt_eeg = (filt_eeg - np.min(filt_eeg)) / (np.max(filt_eeg) - np.min(filt_eeg))

        ## norm_eeg_exp_mean è il 17° elemento di args (vedi sotto)
        norm_eeg_exp_mean = args[17]

        mean_error = abs(np.mean(norm_filt_eeg) - norm_eeg_exp_mean)

        print(f"   G={G_val:.3f}, lp={lp_val:.3f} -> "
              f"psd_err={psd_error:.4f}, mean_err={mean_error:.4f}")

        return psd_error, mean_error

    except Exception as e:
        print(f"   Simulation failed G={G_val:.3f}, lp={lp_val:.3f}: {e}")
        return 1e6, 1e6


## ---------------------------------------------------------------------------------------------------------------------
## ------------------------------------- TVB OPTIMIZATION PROBLEM ------------------------------------------------------
## ---------------------------------------------------------------------------------------------------------------------

class TVBOptimizationProblem(Problem, ABC):
    """
    Problem con 2 variabili: [G, lp]
    Obiettivi:
      F[:,0] = errore PSD ratio (alpha / delta+theta)
      F[:,1] = errore media segnale
    """

    def __init__(self, exp_eeg, tvb_cfg, xl=None, xu=None):
        super().__init__(n_var=2, n_obj=2, xl=xl, xu=xu)

        self.sim_len = tvb_cfg["sim_len"]

        ## dati empirici
        self.exp_eeg = exp_eeg

        ## bands
        bands, _ = get_freqs_bands()
        self.bands = bands

        self.threshold_ratio = 0.0
        self.regions_name    = [f"ch{i}" for i in range(len(regions_name))]

        ## params psd
        self.fs            = fsamp
        self.window_length = fsamp * 2
        self.overlap       = 0

        ## params filtering
        self.fc    = 45
        self.order = 4

        ## ------------------------------------------------------------------
        ## PRE-CALCOLO EMPIRICO (fatto una sola volta nel __init__)
        ## evita di ricalcolarlo ad ogni chiamata di _evaluate
        ## ------------------------------------------------------------------
        exp_signals = exp_eeg.T

        _, _, _, _, band_psd_dict_exp = analyze_populations_with_averaged_psd_bands(
            exp_signals, self.fs, self.window_length, self.overlap,
            self.bands, self.regions_name, self.threshold_ratio
        )

        self.ratio_exp = band_psd_dict_exp["alpha"]["dominant_psd"] / (
            band_psd_dict_exp["delta"]["dominant_psd"] +
            band_psd_dict_exp["theta"]["dominant_psd"]
        )

        ## pre-calcolo normalizzazione empirica (min/max fissi)
        self.norm_eeg_exp_mean = np.mean(
            (exp_eeg - np.min(exp_eeg)) / (np.max(exp_eeg) - np.min(exp_eeg))
        )

        print(f"[init] ratio_exp={self.ratio_exp:.4f}, "
              f"norm_eeg_exp_mean={self.norm_eeg_exp_mean:.4f}")

    def _evaluate(self, X, out, *args, **kwargs):

        pop = X.shape[0]

        ## costruisce lista argomenti per ogni individuo
        ## tutti scalari/array numpy serializzabili via pickle
        args_list = [
            (G_val, lp_val,
             pathSC, self.sim_len, ttrans,
             dt, sigma_val, period_mon_eeg,
             self.fs, self.window_length, self.overlap,
             self.fc, self.order,
             self.bands, self.regions_name, self.threshold_ratio,
             self.ratio_exp,
             self.norm_eeg_exp_mean)       # indice 17
            for G_val, lp_val in X
        ]

        ## parallelizzazione con Pool
        with Pool(processes=N_JOBS) as pool:
            results = pool.map(evaluate_single, args_list)

        F = np.array(results)   # shape (pop, 2)
        out["F"] = F


## ---------------------------------------------------------------------------------------------------------------------
## ------------------------------------- CALLBACK PER PLOT -------------------------------------------------------------
## ---------------------------------------------------------------------------------------------------------------------

class PlotCallback(Callback):
    """
    Salva un PNG ogni PLOT_EVERY generazioni con:
      - pannello sinistra: Pareto front corrente
      - pannello destra:   curva hypervolume per generazione
    """

    PLOT_EVERY = 3

    def __init__(self):
        super().__init__()
        self.hv_history  = []   # lista scalari hypervolume per generazione
        self.gen_history = []   # lista indici generazione

        ## reference point per hypervolume: valore fisso conservativo
        ## (verrà aggiornato alla prima generazione se non si conosce la scala)
        self.ref_point = None

    def notify(self, algorithm):

        gen = algorithm.n_gen
        F   = algorithm.opt.get("F")   # Pareto front corrente, shape (n_pareto, 2)

        ## aggiorna reference point alla prima generazione
        if self.ref_point is None:
            all_F = algorithm.pop.get("F")
            self.ref_point = np.max(all_F, axis=0) * 1.1
            print(f"[callback] ref_point impostato a {self.ref_point}")

        ## calcolo hypervolume con pymoo
        from pymoo.indicators.hv import HV
        hv_indicator = HV(ref_point=self.ref_point)
        hv_val       = hv_indicator(F)

        self.hv_history.append(hv_val)
        self.gen_history.append(gen)

        print(f"[gen {gen:03d}] Pareto size={len(F)}, HV={hv_val:.6f}")

        ## plot ogni PLOT_EVERY generazioni
        if gen % self.PLOT_EVERY == 0:
            self._save_plot(gen, F)

    def _save_plot(self, gen, F):

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        ## --- pannello sinistra: Pareto front ---
        ax = axes[0]
        ax.scatter(F[:, 0], F[:, 1], c='steelblue', s=60, edgecolors='k', linewidths=0.5)
        ax.set_xlabel('PSD ratio error', fontsize=12)
        ax.set_ylabel('Mean signal error', fontsize=12)
        ax.set_title(f'Pareto front — generazione {gen}', fontsize=13)
        ax.grid(True, alpha=0.3)

        ## --- pannello destra: hypervolume ---
        ax2 = axes[1]
        ax2.plot(self.gen_history, self.hv_history,
                 marker='o', color='darkorange', linewidth=1.8, markersize=5)
        ax2.set_xlabel('Generazione', fontsize=12)
        ax2.set_ylabel('Hypervolume', fontsize=12)
        ax2.set_title('Hypervolume per generazione', fontsize=13)
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        fname = os.path.join(out_dir_img, f'pareto_gen_{gen:03d}.png')
        plt.savefig(fname, dpi=120)
        plt.close(fig)
        print(f"[callback] figura salvata: {fname}")


## ---------------------------------------------------------------------------------------------------------------------
## ------------------------------------- RUN ---------------------------------------------------------------------------
## ---------------------------------------------------------------------------------------------------------------------

if __name__ == '__main__':

    start_time = time.time()

    pop_size  = 8
    ngen      = 10
    type_acq  = "hyper_muok"
    pareto_name = f"pareto_front_tavg_noiseAmato_{pop_size}_{ngen}{type_acq}.npz"

    ## salva parametri simulazione
    params_sim = {
        'SC':              path_SC,
        'dt_integrator':   dt,
        'period_mon_avg':  period_mon_avg,
        'period_mon_eeg':  period_mon_eeg,
        'sim_len':         sim_len,
        'EEG_data':        data,
        'n_jobs':          N_JOBS,
    }
    df_params = pd.DataFrame.from_dict(params_sim, orient='index')
    df_params.to_csv(os.path.join(out_dir, f"parameters_{pop_size}_{ngen}.csv"))

    ## problema
    problem = TVBOptimizationProblem(
        exp_eeg=exp_eeg,
        tvb_cfg={"sim_len": sim_len},
        xl=np.array([0.1, 0.0]),
        xu=np.array([10,  1.0])   # G, lp
    )

    ## algoritmo + callback
    algorithm = NSGA2(pop_size=pop_size)
    callback  = PlotCallback()

    ## ottimizzazione
    res = minimize(
        problem,
        algorithm,
        ('n_gen', ngen),
        seed=1,
        verbose=True,
        callback=callback
    )

    ## salva risultati
    print(f"\nOptimization finished. Pareto front size: {res.F.shape}, {res.X.shape}")
    np.savez(os.path.join(out_dir_data, pareto_name), X=res.X, F=res.F)

    ## plot finale (indipendentemente da PLOT_EVERY)
    callback._save_plot(ngen, res.F)

    elapsed = time.time() - start_time
    print(f"\nTempo totale esecuzione: {elapsed:.1f} secondi ({elapsed/60:.1f} minuti)")
