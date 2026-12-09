# Jansen-Rit whole-brain HC01 — pipeline v2

Aggiornato: 2026-12-08 22:44

Configurazione: JansenRit TVB, v0 = 6.0, SigmoidalJansenRit(a=G), HeunStochastic, rumore additivo su y4 (NSIG_REF = 5.281e-04), monitor TemporalAverage 4 ms, segnale y1−y2, transiente 5 s, cost su 78 regioni corticali. mu (passi 1, 2b) = 0.22, dt iniziale = 0.0625 ms, velocità = 3 mm/ms, durata passi 1–3 = 45 s, passo 4 = 90 s, processi = 10.

Obiettivo FC (`--fc_mode asym`): **asimmetrico** — empirico `aec_orth_bb` (leakage LORETA rimosso) contro simulato `aec_bb` (nel modello non c'è leakage); nei CSV sono salvati sempre sia `obj_fc_asym` sia `obj_fc_sym`. Metriche FC aggiuntive: `aec_bb`, `aec_orth_alpha`, `bfc_amato` (Hipp, 0.5–45 Hz, |r| medio simmetrico, Amato et al. 2024), `pearson_bb` (2–40 Hz).

## Passo 1 — Diagnosi (lp = 0.1, mu = 0.22, 45 s, seed 1)

| G | rumore × | aec_orth_bb media | aec_orth_bb r | aec_bb media | aec_bb r | aec_orth_alpha media | aec_orth_alpha r | bfc_amato media | bfc_amato r | pearson_bb media | pearson_bb r | CoG α (Hz) | prominenza | psd_rmse | std media | obj_fc_asym | obj_fc_sym | obj_spec |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 20 | 1 | -0.0046 | -0.069 | 0.0027 | 0.026 | 0.0020 | -0.026 | 0.0436 | 0.063 | -0.0030 | 0.044 | 10.06 | 2.608 | 0.872 | 1.564 | 9.93 | 10.62 | 7.52 |
| 20 | 10 | -0.0003 | 0.022 | 0.0011 | 0.038 | 0.0083 | -0.023 | 0.0292 | -0.010 | -0.0004 | 0.005 | 9.78 | 1.566 | 0.584 | 2.960 | 9.88 | 10.00 | 4.84 |
| 60 | 1 | 0.0007 | 0.024 | 0.0022 | 0.071 | 0.0046 | -0.027 | 0.0242 | 0.027 | -0.0020 | -0.022 | 10.09 | 0.779 | 0.583 | 0.750 | 9.83 | 9.93 | 5.68 |
| 60 | 10 | 0.0014 | 0.019 | 0.0022 | 0.037 | 0.0066 | -0.030 | 0.0226 | 0.030 | -0.0014 | 0.018 | 9.93 | 0.726 | 0.489 | 1.997 | 9.83 | 9.90 | 4.19 |

- Massimo r di `aec_orth_bb` = 0.024 (G=60, rumore 1×), media 0.0007 contro 0.0940 empirica.
- AEC non ortogonalizzata: media max 0.0027 (r=0.026) contro 0.1520 empirica: misura quanto della FC simulata è a lag zero.
- AEC alfa ortogonalizzata: r max -0.023, media 0.0083 (empirica 0.2105). BFC Amato: media max 0.0436 (empirica 0.0454); Pearson 2–40 Hz: media max -0.0004.
- CoG alfa simulato 9.78–10.09 Hz contro 9.86 Hz empirico; psd_rmse 0.489–0.872.
- Regola applicata: **a mu=0.22 la FC non emerge: nodi in ciclo limite** (regola 1 [media orth ≥ 0.047 o r ≥ 0.2]: False; regola 2 [orth < 0.02 ovunque e aec_bb ≥ 0.05]: False; regola 3 [tutte < 0.02 e r < 0.1]: True) → si prosegue al passo 2 (la regola non ferma più la pipeline: il passo 1 testa solo mu = 0.22, i passi 2–3 esplorano mu vicino alla biforcazione).

Figura: `step1_diag/step1_diag.png`

### FC assente a mu = 0.22 — alternative da tenere presenti se anche i passi 2–3 falliscono — alternative da provare

- Velocità di conduzione più alta (es. 6–10 mm/ms): ritardi più brevi favoriscono sincronizzazione con fase non nulla tra regioni lontane.
- Rumore più basso (≤ 1× NSIG_REF) con G più alto (> 60): la dinamica guidata dal coupling deve dominare sul rumore indipendente per nodo.
- Leakage replicato: proiettare il simulato in sensori via leadfield e ricostruire con il kernel eLORETA, così la FC simulata subisce la stessa ortogonalizzazione dell'empirica.

Valori: G=20,1×: aec_orth_bb media -0.0046 r -0.069, aec_bb media 0.0027 r 0.026, aec_orth_alpha media 0.0020 r -0.026; G=20,10×: aec_orth_bb media -0.0003 r 0.022, aec_bb media 0.0011 r 0.038, aec_orth_alpha media 0.0083 r -0.023; G=60,1×: aec_orth_bb media 0.0007 r 0.024, aec_bb media 0.0022 r 0.071, aec_orth_alpha media 0.0046 r -0.027; G=60,10×: aec_orth_bb media 0.0014 r 0.019, aec_bb media 0.0022 r 0.037, aec_orth_alpha media 0.0066 r -0.030


## Passo 2 — Mappa di biforcazione del nodo isolato

Griglia mu 0.050–0.400 (15 valori) × lp [0.0, 0.1, 0.2, 0.3, 0.4], 20 s simulati, ultimi 10 s analizzati, fixed point se ampiezza picco-picco < 0.1 mV. CSV: `step2_nodemap/node_map.csv`; figura `step2_nodemap/step2_nodemap.png`.

| lp | mu_c | f al primo LC (Hz) | n bistabili |
|---|---|---|---|
| 0.0 | 0.1125 | 2.8 | 0 |
| 0.1 | 0.1375 | 3.4 | 0 |
| 0.2 | 0.1375 | 2.8 | 0 |
| 0.3 | 0.1625 | 3.3 | 0 |
| 0.4 | 0.1625 | 2.7 | 0 |

### 2b — Verifica di dt (G = 20, lp = 0.1, rumore 3×, seed 1)

| dt (ms) | CoG α | psd_rmse | r_fc (asym) | obj_fc | obj_spec | tempo sim (s) |
|---|---|---|---|---|---|---|
| 0.0625 | 9.964 | 0.6945 | 0.0061 | 9.897 | 5.724 | 288 |
| 0.1000 | 9.952 | 0.6978 | -0.0011 | 9.909 | 5.686 | 180 |

- mu_c(lp): lp=0 → 0.1125, lp=0.1 → 0.1375, lp=0.2 → 0.1375, lp=0.3 → 0.1625, lp=0.4 → 0.1625.
- Punti bistabili (classificazione diversa tra CI default TVB e piccola perturbazione dello stato zero): 0 su 75.
- Frequenza dei limit cycle: 2.7–11.1 Hz (mediana 5.1 Hz).
- 2b: |ΔCoG| = 0.012 Hz (soglia 0.1), |Δpsd_rmse| = 0.003 (soglia 0.05), |Δr_fc| = 0.007 (soglia 0.05) → **dt = 0.1 ms** nei passi 3–4.


## Passo 3 — Griglia mirata G × lp × mu (45 s, rumore 3×, seed 1, normalizzatori 45 s, fc_mode = asym)

### Fronte di Pareto

| G | lp | mu | obj_fc_asym | obj_fc_sym | obj_spec | r asym | r sym | media aec_bb | media aec_orth_bb | r bfc_amato | r pearson_bb | CoG α | prom. | psd_rmse | no peak |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 10 | 0.3 | 0.1825 | 3.07 | 2.99 | 10.81 | 0.239 | 0.193 | 0.1014 | 0.0981 | 0.202 | 0.010 | 9.50 | 1.053 | 1.179 | 0.00 |
| 20 | 0.2 | 0.0775 | 6.48 | 6.36 | 6.88 | -0.001 | 0.000 | 0.1379 | 0.1362 | 0.008 | 0.024 | 9.72 | 0.296 | 0.654 | 0.04 |
| 60 | 0.3 | 0.1325 | 9.31 | 9.68 | 6.79 | 0.112 | 0.078 | 0.0052 | 0.0017 | 0.116 | 0.058 | 9.65 | 1.478 | 0.743 | 0.00 |
| 60 | 0.3 | 0.1525 | 9.39 | 9.70 | 6.31 | 0.099 | 0.075 | 0.0047 | 0.0016 | 0.080 | 0.074 | 9.71 | 1.422 | 0.727 | 0.00 |
| 50 | 0.2 | 0.1275 | 9.47 | 9.79 | 5.78 | 0.093 | 0.059 | 0.0039 | 0.0010 | 0.085 | 0.053 | 9.78 | 1.648 | 0.709 | 0.00 |
| 50 | 0.2 | 0.1575 | 9.49 | 9.74 | 5.26 | 0.099 | 0.076 | 0.0033 | 0.0009 | 0.069 | 0.037 | 9.85 | 1.542 | 0.687 | 0.00 |
| 60 | 0.2 | 0.1075 | 9.56 | 9.77 | 5.14 | 0.063 | 0.046 | 0.0039 | 0.0019 | 0.086 | 0.071 | 9.86 | 1.248 | 0.672 | 0.00 |
| 60 | 0.2 | 0.1575 | 9.68 | 9.83 | 5.05 | 0.052 | 0.043 | 0.0029 | 0.0012 | 0.050 | 0.065 | 9.90 | 1.166 | 0.645 | 0.00 |
| 60 | 0.1 | 0.1575 | 9.78 | 9.88 | 4.90 | 0.034 | 0.031 | 0.0023 | 0.0011 | 0.056 | 0.044 | 9.98 | 1.038 | 0.559 | 0.00 |
| 10 | 0.3 | 0.1025 | 9.96 | 10.06 | 4.64 | 0.012 | 0.014 | 0.0007 | -0.0006 | -0.036 | -0.017 | 10.06 | 0.262 | 0.422 | 0.00 |
| 10 | 0.2 | 0.0775 | 10.17 | 10.22 | 4.63 | -0.028 | -0.027 | -0.0002 | -0.0010 | -0.015 | -0.017 | 10.10 | 0.350 | 0.421 | 0.00 |

### 10 punti con obj_fc + obj_spec più basso

| G | lp | mu | obj_fc_asym | obj_fc_sym | obj_spec | r asym | r sym | media aec_bb | media aec_orth_bb | r bfc_amato | r pearson_bb | CoG α | prom. | psd_rmse | no peak |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 20 | 0.2 | 0.0775 | 6.48 | 6.36 | 6.88 | -0.001 | 0.000 | 0.1379 | 0.1362 | 0.008 | 0.024 | 9.72 | 0.296 | 0.654 | 0.04 |
| 10 | 0.3 | 0.1825 | 3.07 | 2.99 | 10.81 | 0.239 | 0.193 | 0.1014 | 0.0981 | 0.202 | 0.010 | 9.50 | 1.053 | 1.179 | 0.00 |
| 10 | 0.3 | 0.1025 | 9.96 | 10.06 | 4.64 | 0.012 | 0.014 | 0.0007 | -0.0006 | -0.036 | -0.017 | 10.06 | 0.262 | 0.422 | 0.00 |
| 60 | 0.1 | 0.1575 | 9.78 | 9.88 | 4.90 | 0.034 | 0.031 | 0.0023 | 0.0011 | 0.056 | 0.044 | 9.98 | 1.038 | 0.559 | 0.00 |
| 60 | 0.2 | 0.1075 | 9.56 | 9.77 | 5.14 | 0.063 | 0.046 | 0.0039 | 0.0019 | 0.086 | 0.071 | 9.86 | 1.248 | 0.672 | 0.00 |
| 60 | 0.2 | 0.1575 | 9.68 | 9.83 | 5.05 | 0.052 | 0.043 | 0.0029 | 0.0012 | 0.050 | 0.065 | 9.90 | 1.166 | 0.645 | 0.00 |
| 50 | 0.2 | 0.1575 | 9.49 | 9.74 | 5.26 | 0.099 | 0.076 | 0.0033 | 0.0009 | 0.069 | 0.037 | 9.85 | 1.542 | 0.687 | 0.00 |
| 50 | 0.1 | 0.1575 | 9.70 | 9.83 | 5.08 | 0.055 | 0.049 | 0.0024 | 0.0010 | 0.067 | 0.039 | 9.98 | 1.260 | 0.588 | 0.00 |
| 10 | 0.2 | 0.0775 | 10.17 | 10.22 | 4.63 | -0.028 | -0.027 | -0.0002 | -0.0010 | -0.015 | -0.017 | 10.10 | 0.350 | 0.421 | 0.00 |
| 60 | 0.2 | 0.1275 | 9.61 | 9.79 | 5.22 | 0.066 | 0.055 | 0.0032 | 0.0012 | 0.055 | 0.078 | 9.90 | 1.198 | 0.666 | 0.00 |

- 96/96 simulazioni valide; fronte di Pareto (obj_fc_asym, obj_spec) con 11 punti.
- Migliore obj_fc = 3.07 a G=10, lp=0.3, mu=0.1825 (r=0.239, CoG 9.50 Hz, obj_spec 10.81).
- Migliore obj_spec = 4.63 a G=10, lp=0.2, mu=0.0775 (CoG 10.10 Hz, r=-0.028, obj_fc 10.17).
- Punti con r (asym) ≥ 0.2 e |ΔCoG| < 0.5 Hz (compromesso cercato): 3; il migliore ha r=0.267. r massimo sym = 0.234, asym = 0.267.
- Correlazione tra distanza da mu_c (mu − mu_c) e r di FC: 0.049 (negativa = la FC migliora sotto la biforcazione).
- Scelte applicate: dt = 0.1 ms (da 2b); mu per lp: lp=0 → [0.0525, 0.0825, 0.1025, 0.1325]; lp=0.1 → [0.0775, 0.1075, 0.1275, 0.1575]; lp=0.2 → [0.0775, 0.1075, 0.1275, 0.1575]; lp=0.3 → [0.1025, 0.1325, 0.1525, 0.1825].

CSV: `step3_grid/step3_results.csv`, `step3_grid/step3_pareto.csv`. Figure: `step3_grid/step3_maps.png`, `step3_grid/step3_pareto.png`.


## Passo 4 — Conferma a 90 s

| G | lp | mu | n seed | obj_fc_asym | obj_fc_sym | obj_spec | r_fc (asym) | media FC sim (aec_bb) | r bfc_amato | CoG α | prominenza |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 10 | 0.3 | 0.1825 | 3 | 6.56 ± 2.50 | 6.09 ± 1.86 | 12.00 ± 0.10 | 0.266 ± 0.016 | 0.1152 ± 0.0223 | 0.229 ± 0.005 | 9.49 ± 0.02 | 1.056 ± 0.004 |
| 10 | 0.2 | 0.0775 | 3 | 16.80 ± 0.13 | 16.85 ± 0.13 | 5.03 ± 0.05 | -0.003 ± 0.026 | -0.0001 ± 0.0003 | 0.016 ± 0.009 | 10.14 ± 0.02 | 0.312 ± 0.001 |
| 20 | 0.2 | 0.0775 | 3 | 8.57 ± 1.81 | 8.44 ± 1.80 | 8.09 ± 0.46 | 0.012 ± 0.009 | 0.1228 ± 0.0141 | 0.023 ± 0.013 | 9.63 ± 0.09 | 0.249 ± 0.006 |
| 50 | 0.2 | 0.1575 | 3 | 15.89 ± 0.24 | 16.23 ± 0.26 | 6.03 ± 0.01 | 0.094 ± 0.050 | 0.0033 ± 0.0004 | 0.097 ± 0.022 | 9.87 ± 0.01 | 1.504 ± 0.031 |
| 60 | 0.2 | 0.1075 | 3 | 15.97 ± 0.11 | 16.26 ± 0.11 | 5.98 ± 0.03 | 0.085 ± 0.018 | 0.0030 ± 0.0005 | 0.104 ± 0.025 | 9.88 ± 0.01 | 1.240 ± 0.037 |
| 60 | 0.2 | 0.1575 | 3 | 16.15 ± 0.20 | 16.36 ± 0.20 | 5.80 ± 0.03 | 0.063 ± 0.025 | 0.0024 ± 0.0011 | 0.091 ± 0.011 | 9.90 ± 0.01 | 1.143 ± 0.016 |

- 6 punti confermati con seed [1, 2, 3] a 90 s (normalizzatori 90 s).
- Migliore (obj_fc + obj_spec medio minimo = 16.66): G=20, lp=0.2, mu=0.0775.
- Stabilità tra seed del punto migliore: sd obj_fc 1.81, sd obj_spec 0.46, sd r_fc 0.009.
- Variazione rispetto al passo 3 (45 s, seed 1): obj_fc 6.48 → 8.57, obj_spec 6.88 → 8.09 (normalizzatori diversi).

Figura: `step4_confirm/step4_best.png`; CSV `step4_confirm/step4_summary.csv`.


## Conclusioni

- **Punto consigliato**: G = 20, lp = 0.2, mu = 0.0775, rumore 3× NSIG_REF, dt = 0.1 ms, velocità 3 mm/ms. obj_fc = 8.57 ± 1.81, obj_spec = 8.09 ± 0.46.
- **Distanza dal tetto**: r_fc (asym) = 0.012 ± 0.009 (sym 0.013 ± 0.010, asym 0.012 ± 0.009) contro r ≈ 0.87 atteso a 90 s (1 % del tetto).
- **Limiti residui**:
  - r_fc medio 0.012 resta lontano dal tetto: la struttura spaziale della FC è riprodotta solo in parte.
  - FC media simulata (aec_bb) 0.1228 contro 0.0940 empirica.
  - Frazione di regioni senza picco alfa: 0.02.
  - psd_rmse medio 0.680; r di aec_bb -0.030 e di aec_orth_alpha -0.035.
  - Il fit è su un solo soggetto, un solo seed di rumore per la griglia e senza modello del leakage di sorgente.
- **Prossime prove**: velocità di conduzione (es. 5, 7, 10 mm/ms) al punto consigliato; leakage replicato proiettando il simulato in sensori con il leadfield e ricostruendo con il kernel eLORETA prima di calcolare l'AEC ortogonalizzata; più seed e regolazione fine di mu attorno a mu_c.

