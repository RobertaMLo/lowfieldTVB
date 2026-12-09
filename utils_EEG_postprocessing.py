"""
Python custom-functions to analyse pre-processed EEG signals.

author: robertalorenzi - v.t.01 -- TEST VERSION!!!!!!

Developed for:
"Ultra-low-field MRI and EEG enable the construction of low-resource brain digital twins reproducing brain rhythms" -
nder Review MRM; 2026
"""

import numpy as np

## FUNCTIONAL CONNECTIVITY (EASY PCC...) -- tutto based on Amato et al.; https://doi.org/10.1186/s13195-025-01765-z
def compute_fc_score(signal_2d, threshold_ratio=0.13):
    """
    Computes the scalar FC score:
      1. Pearson correlationclaude matrix (n_regions x n_regions)
      2. Binary threshold at threshold_ratio * max(corr)
      3. Returns mean of thresholded matrix

    Parameters
    ----------
    signal_2d : np.ndarray, shape (time, n_regions)
    threshold_ratio : float - Fixed at 0.13 based on Amato et al.; https://doi.org/10.1186/s13195-025-01765-z

    Returns
    -------
    float : mean of thresholded FC matrix
    """
    corr = np.corrcoef(signal_2d.T)                       # (n_regions, n_regions)
    corr_th = corr > threshold_ratio * np.max(corr)
    return float(corr_th.mean())


## BROAD-BAND FUNCTIONAL CONNECTIVITY
def compute_bfc_score(signal_2d, threshold=0.13):
    """
    Computes the scalar BFC (Broad-band Functional Connectivity) score
    following Amato et al. 2024:
      1. Hilbert transform -> analytic signal -> envelope (amplitude)
      2. Pairwise orthogonalization to remove common phase (volume conduction)
      3. Pearson correlation between orthogonalized envelopes
      4. Threshold at absolute value 'threshold' (default 0.13, as in Amato 2024) TO BE UNDERSTAND WHY
      5. Return mean of thresholded matrix

    Orthogonalization (Hipp et al. 2012): ----> DA CAPIRE BENE COSA SIGNIFICA SUL DATO E MI SA PURE LA GEOMETRIA DIETRO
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