import matplotlib
matplotlib.use('Agg')  # backend NON-interactive needed for SLURM (i.e., no display)
import matplotlib.pyplot as plt

import os
import time
import argparse
from abc import ABC
from multiprocessing import Pool

import numpy as np
import pandas as pd

from tvb.simulator.lab import *

from pymoo.core.problem import Problem
from pymoo.core.callback import Callback
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize
from pymoo.indicators.hv import HV

from pymoo.termination.default import DefaultMultiObjectiveTermination

# Custom libraries
from utils_optim import *
from utils_myoptimizer import *
from utils_mypsd import *


## ---------------------------------------------------------------------------------------------------------------------
## ------------------------------------- TAU UPDATE FROM lp -----------------------------------------------------------
## ---------------------------------------------------------------------------------------------------------------------

def update_tau_from_lp_DADD(lp_val):
    """
    Computes a=1/tau_e and b=1/tau_i from lp following DADD equation (1):
        tau_i -> tau_i_HC + lp * (tau_i_max - tau_i_HC)
        tau_e -> tau_e_HC + lp * (tau_e_min - tau_e_HC)

    Expressed directly in terms of a and b (TVB parameters):
        a -> a_HC + lp * (a_max - a_HC)   with a_HC=0.100, a_max=0.112
        b -> b_HC + lp * (b_min - b_HC)   with b_HC=0.050, b_min=0.025

    lp=0 -> healthy baseline  (a=0.100, b=0.050)
    lp=1 -> most degenerated  (a=0.112, b=0.025)

    lp is treated as a continuous variable in [0,1] — no discretization,
    compatible with NSGA2 continuous search space.

    Returns: a_val (1/tau_e), b_val (1/tau_i)
    """
    a_val = 0.100 + lp_val * (0.112 - 0.100)
    b_val = 0.050 + lp_val * (0.025 - 0.050)
    return float(a_val), float(b_val)


## ---------------------------------------------------------------------------------------------------------------------
## ------------------------------------- BFC UTILITIES ----------------------------------------------------------------
## ---------------------------------------------------------------------------------------------------------------------

def compute_bfc_score(signal_2d, threshold=0.13):
    """
    Computes the scalar BFC (Broad-band Functional Connectivity) score
    following Amato et al. 2024:
      1. Hilbert transform -> analytic signal -> envelope (amplitude)
      2. Pairwise orthogonalization to remove common phase (volume conduction)
      3. Pearson correlation between orthogonalized envelopes
      4. Threshold at absolute value 'threshold' (default 0.13, as in Amato 2024)
      5. Return mean of thresholded matrix

    Orthogonalization (Hipp et al. 2012):
      For each pair (i, j):
        x_orth = imag(x * conj(y) / |y|)  [x orthogonal to y]
        y_orth = imag(y * conj(x) / |x|)  [y orthogonal to x]
      BFC(i,j) = 0.5 * (|corr(env(x_orth), env(y))| +
                         |corr(env(y_orth), env(x))|)

    Parameters
    ----------
    signal_2d : np.ndarray, shape (time, n_regions)
    threshold : float -- absolute threshold on BFC values (Amato 2024: 0.13)

    Returns
    -------
    float : mean of thresholded BFC matrix
    """
    from scipy.signal import hilbert

    n_time, n_reg = signal_2d.shape

    # Analytic signal and envelope for each region
    analytic = hilbert(signal_2d, axis=0)   # (time, n_regions), complex
    envelope = np.abs(analytic)             # (time, n_regions), real

    bfc = np.zeros((n_reg, n_reg))

    for i in range(n_reg):
        x  = analytic[:, i]   # complex analytic signal of region i
        ex = envelope[:, i]   # envelope of region i

        for j in range(i + 1, n_reg):
            y  = analytic[:, j]
            ey = envelope[:, j]

            # Orthogonalize x w.r.t. y (remove from x the component in phase with y)
            x_orth = np.imag(x * np.conj(y) / (np.abs(y) + 1e-12))
            # Orthogonalize y w.r.t. x
            y_orth = np.imag(y * np.conj(x) / (np.abs(x) + 1e-12))

            # Envelope of orthogonalized signals
            env_x_orth = np.abs(x_orth)
            env_y_orth = np.abs(y_orth)

            # Pearson correlation (absolute value, symmetric average)
            c1 = np.corrcoef(env_x_orth, ey)[0, 1]
            c2 = np.corrcoef(env_y_orth, ex)[0, 1]
            bfc_ij = 0.5 * (abs(c1) + abs(c2))

            bfc[i, j] = bfc_ij
            bfc[j, i] = bfc_ij

    # Threshold at absolute value (Amato 2024)
    bfc_th = bfc > threshold
    return float(bfc_th.mean())


## ---------------------------------------------------------------------------------------------------------------------
## ------------------------------------- STANDALONE WORKER FUNCTION ---------------------------------------------------
## ---------------------------------------------------------------------------------------------------------------------

def evaluate_single(args):
    """
    Evaluate function for a single individual.
    args = only scalars and paths -- TVB objects are non-picklable,
    so each worker builds its own TVB objects.

    Objectives (aligned to DADD loss function):
      F[0] = |ratio_ALF_sim  - ratio_ALF_exp|    (A/LF: alpha / (delta+theta))
      F[1] = |bfc_score_sim  - bfc_score_exp|    (mean thresholded BFC)

    DADD alignment (Amato et al. 2024):
      - Model       : standard JansenRit (6 state variables)
      - Coupling    : Sigmoidal(a=10.0) fixed; G scales SC weights
      - SC norm     : weights normalized by max before scaling by G
      - Velocity    : np.inf  (no conduction delays)
      - dt          : 2**-4 ms
      - fsamp       : 250 Hz  -> period_mon = 4.0 ms
      - sim_len     : 317000 ms
      - ttrans      : 1000 samples (post-transient index)
      - noise_base  : 50e-3  (final Amato simulations)
      - Noise       : nsig shape (6,); nsig[4] = A * a_current * (0.320-0.120) * noise_base
      - Monitor     : TemporalAverage only
      - PSD ratio   : A/LF = alpha / (delta + theta)
      - FC metric   : BFC envelope correlation (Hipp et al. 2012)
    """

    (G_val, lp_val,
     pathSC_w, sim_len_w, ttrans_w,
     dt_w, noise_base_w, period_mon_w,
     fsamp_w, window_length_w, overlap_w,
     fc_w, order_w,
     bands_w, regions_name_w, threshold_ratio_w,
     ratio_alpha_exp_w, fc_score_exp_w) = args

    try:
        # Each worker builds its own connectivity (TVB not picklable)
        con_w = connectivity.Connectivity.from_file(pathSC_w)
        con_w.configure()

        con_w.weights *= G_val

        # lp -> a, b (DADD eq. 1)
        a_val, b_val = update_tau_from_lp_DADD(lp_val)

        # Standard JansenRit model (6 state variables) with fixed DADD parameters
        model_w = models.JansenRit(
            A      = np.array([3.25]),
            B      = np.array([22.0]),
            v0     = np.array([6.0]),
            a      = np.array([a_val]),
            b      = np.array([b_val]),
            r      = np.array([0.56]),
            nu_max = np.array([0.0025]),
            J      = np.array([128.0]),
            a_1    = np.array([1.0]),
            a_2    = np.array([0.8]),
            a_3    = np.array([0.25]),
            a_4    = np.array([0.25]),
            mu     = np.array([0.22]),
        )

        # Noise: shape (6,) for standard JR (6 state variables)
        # nsig[4] = A * a_current * (0.320 - 0.120) * noise_base  (DADD formula)
        nsig_w    = np.zeros(6)
        nsig_w[4] = 3.25 * a_val * (0.320 - 0.120) * noise_base_w
        hiss_w    = noise.Additive(nsig=nsig_w)
        heunint_w = integrators.HeunStochastic(dt=dt_w, noise=hiss_w)

        # Monitor: TemporalAverage (tavg = proxy for LFP, DADD grid search signal)
        mon_w = monitors.TemporalAverage(period=period_mon_w)

        sim = simulator.Simulator(
            simulation_length = sim_len_w,
            model             = model_w,
            connectivity      = con_w,
            coupling          = coupling.Sigmoidal(a=np.array([1])), #instead of 0.1
            conduction_speed  = 1.0,
            integrator        = heunint_w,
            monitors          = (mon_w,)
        )
        sim.configure()
        [(t, x)] = sim.run()

        # x shape: (time, n_vars, n_regions, 1)
        tavg = x[ttrans_w:, 0, :, 0]   # (time, n_regions)

        # F[0]: A/LF ratio error  (DADD: alpha / (delta + theta))
        sim_signals = tavg.T   # (n_regions, time) as expected by utils

        _, _, _, _, band_psd_dict_sim = analyze_populations_with_averaged_psd_bands(
            sim_signals, fsamp_w, window_length_w, overlap_w,
            bands_w, regions_name_w, threshold_ratio_w
        )

        alpha_psd = band_psd_dict_sim["alpha"]["band_power"]
        denom_psd = (band_psd_dict_sim["delta"]["band_power"] +
                     band_psd_dict_sim["theta"]["band_power"])
        ratio_alf_sim = alpha_psd / denom_psd if denom_psd > 0 else 0.0

        psd_error = abs(ratio_alf_sim - ratio_alpha_exp_w)

        # F[1]: BFC score error (envelope correlation, Amato 2024)
        bfc_score_sim = compute_bfc_score(tavg, threshold=0.13)
        fc_error      = abs(bfc_score_sim - fc_score_exp_w)

        print(f"   G={G_val:.3f}, lp={lp_val:.3f} -> "
              f"psd_err={psd_error:.4f}, fc_err={fc_error:.4f}", flush=True)

        return float(psd_error), float(fc_error)

    except Exception as e:
        print(f"   Simulation FAILED G={G_val:.3f}, lp={lp_val:.3f}: {e}", flush=True)
        return 1e6, 1e6


## ---------------------------------------------------------------------------------------------------------------------
## ------------------------------------- TVB OPTIMIZATION PROBLEM -----------------------------------------------------
## ---------------------------------------------------------------------------------------------------------------------

class TVBOptimizationProblem(Problem, ABC):
    """
    2-variable problem: [G, lp]

    Objectives (DADD-aligned):
      F[:,0] = A/LF ratio error     |ratio_ALF_sim  - ratio_ALF_exp|
      F[:,1] = BFC score error      |bfc_score_sim  - bfc_score_exp|

    Experimental data (exp_eeg) is region-based (sLORETA source space),
    same parcellation as TVB tavg -> direct comparison is valid.
    """

    def __init__(self, exp_eeg, tvb_cfg, pathSC, regions_name,
                 fsamp, n_jobs, xl=None, xu=None):

        super().__init__(n_var=2, n_obj=2, xl=xl, xu=xu)

        self.sim_len    = tvb_cfg["sim_len"]
        self.ttrans     = tvb_cfg["ttrans"]
        self.dt         = tvb_cfg["dt"]
        self.noise_base = tvb_cfg["noise_base"]
        self.period_mon = tvb_cfg["period_mon"]
        self.pathSC     = pathSC
        self.n_jobs     = n_jobs

        self.bands, _        = get_freqs_bands()
        self.threshold_ratio = 0.0
        self.regions_name    = [f"ch{i}" for i in range(len(regions_name))]

        self.fs            = fsamp
        self.window_length = fsamp * 2
        self.overlap       = 0
        self.fc_filt       = 45
        self.order         = 4

        # Pre-compute experimental biomarkers (done once at init)
        # exp_eeg shape: (time, n_regions) -- sLORETA region space

        exp_signals = exp_eeg.T   # (n_regions, time) for utils

        _, _, _, _, band_psd_dict_exp = analyze_populations_with_averaged_psd_bands(
            exp_signals, self.fs, self.window_length, self.overlap,
            self.bands, self.regions_name, self.threshold_ratio
        )

        # A/LF ratio on experimental signal (DADD: alpha / (delta + theta))
        alpha_psd_exp = band_psd_dict_exp["alpha"]["band_power"]
        denom_psd_exp = (band_psd_dict_exp["delta"]["band_power"] +
                         band_psd_dict_exp["theta"]["band_power"])
        self.ratio_alpha_exp = alpha_psd_exp / denom_psd_exp if denom_psd_exp > 0 else 0.0

        # BFC score on experimental region-space signal (Amato 2024)
        self.fc_score_exp = compute_bfc_score(exp_eeg, threshold=0.13)

        print(f"[init] ratio_ALF_exp={self.ratio_alpha_exp:.4f}, "
              f"bfc_score_exp={self.fc_score_exp:.4f}", flush=True)

    def _evaluate(self, X, out, *args, **kwargs):

        args_list = [
            (float(G_val), float(lp_val),
             self.pathSC, self.sim_len, self.ttrans,
             self.dt, self.noise_base, self.period_mon,
             self.fs, self.window_length, self.overlap,
             self.fc_filt, self.order,
             self.bands, self.regions_name, self.threshold_ratio,
             self.ratio_alpha_exp, self.fc_score_exp)
            for G_val, lp_val in X
        ]

        with Pool(processes=self.n_jobs) as pool:
            results = pool.map(evaluate_single, args_list)

        out["F"] = np.array(results)   # shape (pop_size, 2)


## ---------------------------------------------------------------------------------------------------------------------
## ------------------------------------- PLOT CALLBACK ----------------------------------------------------------------
## ---------------------------------------------------------------------------------------------------------------------

class PlotCallback(Callback):
    """
    Saves a PNG every PLOT_EVERY generations with 3 panels:
      - panel 1: current Pareto front scatter
      - panel 2: hypervolume curve across generations
      - panel 3: minimum of each objective across generations
    """

    PLOT_EVERY = 3

    def __init__(self, out_dir_img):
        super().__init__()
        self.out_dir_img = out_dir_img
        self.gen_history = []
        self.ref_point   = None

        self.hv_history      = []
        self.min_psd_history = []
        self.min_fc_history  = []

    def notify(self, algorithm):

        gen = algorithm.n_gen
        F   = algorithm.opt.get("F")

        if self.ref_point is None:
            all_F = algorithm.pop.get("F")
            self.ref_point = np.max(all_F, axis=0) * 1.1
            print(f"[callback] ref_point = {self.ref_point}", flush=True)

        hv_val = HV(ref_point=self.ref_point)(F)

        self.gen_history.append(gen)
        self.hv_history.append(hv_val)
        self.min_psd_history.append(np.min(F[:, 0]))
        self.min_fc_history.append(np.min(F[:, 1]))

        print(f"[gen {gen:03d}] Pareto size={len(F)}, HV={hv_val:.6f}, "
              f"min_psd={self.min_psd_history[-1]:.4f}, "
              f"min_fc={self.min_fc_history[-1]:.4f}", flush=True)

        if gen % self.PLOT_EVERY == 0:
            self._save_plot(gen, F)

    def _save_plot(self, gen, F):

        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        ax = axes[0]
        ax.scatter(F[:, 0], F[:, 1], c='steelblue', s=60,
                   edgecolors='k', linewidths=0.5)
        ax.set_xlabel('A/LF ratio error (alpha / delta+theta)', fontsize=12)
        ax.set_ylabel('BFC score error', fontsize=12)
        ax.set_title(f'Pareto front — generation {gen}', fontsize=13)
        ax.grid(True, alpha=0.3)

        ax2 = axes[1]
        ax2.plot(self.gen_history, self.hv_history,
                 marker='o', color='darkorange', linewidth=1.8, markersize=5)
        ax2.set_xlabel('Generation', fontsize=12)
        ax2.set_ylabel('Hypervolume', fontsize=12)
        ax2.set_title('Hypervolume per generation', fontsize=13)
        ax2.grid(True, alpha=0.3)

        ax3 = axes[2]
        ax3.plot(self.gen_history, self.min_psd_history,
                 marker='o', color='steelblue', linewidth=1.8, markersize=5,
                 label='min A/LF error')
        ax3.plot(self.gen_history, self.min_fc_history,
                 marker='s', color='tomato', linewidth=1.8, markersize=5,
                 label='min BFC error')
        ax3.set_xlabel('Generation', fontsize=12)
        ax3.set_ylabel('Minimum objective on front', fontsize=12)
        ax3.set_title('Objective minima per generation', fontsize=13)
        ax3.legend(fontsize=10)
        ax3.grid(True, alpha=0.3)

        plt.tight_layout()
        fname = os.path.join(self.out_dir_img, f'pareto_gen_{gen:03d}.png')
        plt.savefig(fname, dpi=120)
        plt.close(fig)
        print(f"[callback] figure saved: {fname}", flush=True)


## ---------------------------------------------------------------------------------------------------------------------
## ------------------------------------- MAIN -------------------------------------------------------------------------
## ---------------------------------------------------------------------------------------------------------------------

def main(pathSC, ngen, npop, ncpu, type_acquisition, data):

    root_path    = './'#'/home/neuro_img/Users/Roberta'
    out_dir      = os.path.join(root_path, 'test_output_optim', f'{type_acquisition}_{npop}_{ngen}_data_BFC_250_2e_4')
    out_dir_img  = os.path.join(out_dir, 'img')
    out_dir_data = os.path.join(out_dir, 'data')

    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(out_dir_img, exist_ok=True)
    os.makedirs(out_dir_data, exist_ok=True)

    n_jobs = ncpu

    regions_name = np.loadtxt(
        os.path.join(root_path, 'LOWFIELD_TVB/HC01/regions_labels.txt'), dtype=str
    )

    # Load experimental data (region-based, sLORETA source space)
    EEG_exp_full = np.loadtxt(data, dtype=float, delimiter=' ')
    exp_eeg      = EEG_exp_full[126:, :]   # (time, n_regions)

    # ------------------------------------------------------------------
    # Simulation parameters (DADD-aligned, Amato et al. 2024)
    # ------------------------------------------------------------------
    dt = 0.1  # as In Amato 2024; mine: 2 ** -4
    fsamp = 250 #1000  # AS Amato 2024 - Resolution = 1ms #mine: 250
    period_mon = (1 / fsamp) * 1e3  # ms
    sim_len = 120000 #10000  # As in Amato 2024 - 4000 for DADD #317000
    ttrans = int(200 / period_mon)

    # noise_base: scalar multiplier in DADD formula
    # nsig[4] = A * a_current * (0.320 - 0.120) * noise_base
    # noise_base = 50e-3 as in Amato et al. final simulations
    noise_base = 50e-6 #50e-7

    tvb_cfg = {
        'sim_len':    sim_len,
        'ttrans':     ttrans,
        'dt':         dt,
        'noise_base': noise_base,
        'period_mon': period_mon,
    }

    pareto_name = f"pareto_front_BFC_{npop}_{ngen}_{type_acquisition}.npz"
    params_sim  = {
        'SC':             pathSC,
        'dt_integrator':  dt,
        'period_mon_ms':  period_mon,
        'fsamp_Hz':       fsamp,
        'sim_len_ms':     sim_len,
        'ttrans':         ttrans,
        'noise_base':     noise_base,
        'EEG_data':       data,
        'n_jobs':         n_jobs,
        'model':          'JansenRit_standard_6eq',
        'coupling':       'Sigmoidal(a=10.0)',
        'velocity':       'np.inf',
        'SC_norm':        'weights / max(weights)',
        'psd_ratio':      'A/LF = alpha / (delta+theta)',
        'fc_method':      'BFC_envelope_correlation_Hipp2012',
    }
    pd.DataFrame.from_dict(params_sim, orient='index').to_csv(
        os.path.join(out_dir, f"parameters_{npop}_{ngen}_{type_acquisition}_BFC_250.csv")
    )

    # G in [0.1, 10], lp in [0, 1]
    problem = TVBOptimizationProblem(
        exp_eeg      = exp_eeg,
        tvb_cfg      = tvb_cfg,
        pathSC       = pathSC,
        regions_name = regions_name,
        fsamp        = fsamp,
        n_jobs       = n_jobs,
        xl           = np.array([0.1, 0.0]),
        xu           = np.array([10.0, 1.0])
    )

    algorithm = NSGA2(pop_size=npop)
    callback  = PlotCallback(out_dir_img=out_dir_img)

    start_time = time.time()

    termination = DefaultMultiObjectiveTermination(
    	xtol      = 1e-4,
    	cvtol     = 1e-6,
    	ftol      = 1e-4,
    	period    = 5,
   	n_max_gen = ngen,
    )

    res = minimize(
    	problem,
    	algorithm,
    	termination,   # sostituisce ('n_gen', ngen)
    	seed     = 1,
    	verbose  = True,
    	callback = callback,
    )

    print(f"[termination] stopped at generation {res.algorithm.n_gen}", flush=True)
    elapsed = time.time() - start_time
    print(f"\nOptimization finished. Pareto front size: {res.F.shape}, {res.X.shape}")
    print(f"Tempo totale: {elapsed:.1f} s ({elapsed/60:.1f} min)", flush=True)

    np.savez(os.path.join(out_dir_data, pareto_name), X=res.X, F=res.F)
    callback._save_plot(ngen, res.F)


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Run TVB parallelized optimization pipeline (DADD-aligned, BFC objective)."
    )

    parser.add_argument("--pathSC", type=str, required=True,
                        help="Name of SC file (e.g. connectome.zip)")
    parser.add_argument("--ngen", type=int, required=True,
                        help="Number of generations in NSGA2")
    parser.add_argument("--npop", type=int, required=True,
                        help="Population size in NSGA2")
    parser.add_argument("--ncpu", type=int, required=True,
                        help="Number of CPUs (should equal npop for max efficiency)")
    parser.add_argument("--type_acquisition", type=str, required=True,
                        choices=["hyper", "3t", "avg"],
                        help="DWI acquisition type")
    parser.add_argument("--data", type=str, required=True,
                        help="Full path of region-space EEG data (sLORETA)")

    args = parser.parse_args()
    main(args.pathSC, args.ngen, args.npop, args.ncpu, args.type_acquisition, args.data)

