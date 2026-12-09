# Jansen-Rit whole-brain HC01 — pipeline v2 (DRY RUN)

Aggiornato: 2026-12-08 21:32

Configurazione: JansenRit TVB, v0 = 6.0, SigmoidalJansenRit(a=G), HeunStochastic, rumore additivo su y4 (NSIG_REF = 5.281e-04), monitor TemporalAverage 4 ms, segnale y1−y2, transiente 5 s, cost su 78 regioni corticali. mu (passi 1, 2b) = 0.22, dt iniziale = 0.0625 ms, velocità = 3 mm/ms, durata passi 1–3 = 6 s, passo 4 = 6 s, processi = 10.

Obiettivo FC (`--fc_mode asym`): **asimmetrico** — empirico `aec_orth_bb` (leakage LORETA rimosso) contro simulato `aec_bb` (nel modello non c'è leakage); nei CSV sono salvati sempre sia `obj_fc_asym` sia `obj_fc_sym`. Metriche FC aggiuntive: `aec_bb`, `aec_orth_alpha`, `bfc_amato` (Hipp, 0.5–45 Hz, |r| medio simmetrico, Amato et al. 2024), `pearson_bb` (2–40 Hz).

## Passo 1 — Diagnosi (lp = 0.1, mu = 0.22, 6 s, seed 1)

| G | rumore × | aec_orth_bb media | aec_orth_bb r | aec_bb media | aec_bb r | aec_orth_alpha media | aec_orth_alpha r | bfc_amato media | bfc_amato r | pearson_bb media | pearson_bb r | CoG α (Hz) | prominenza | psd_rmse | std media | obj_fc_asym | obj_fc_sym | obj_spec |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 20 | 1 | -0.0171 | -0.030 | 0.0435 | -0.019 | 0.1423 | -0.052 | 0.1576 | -0.007 | 0.0003 | 0.023 | 10.05 | 2.993 | 1.196 | 1.546 | 7.01 | 11.38 | 9.81 |
| 60 | 10 | -0.0071 | -0.000 | 0.0085 | -0.004 | 0.0730 | -0.022 | 0.0949 | 0.012 | -0.0047 | 0.030 | 9.95 | 1.339 | 0.750 | 1.983 | 9.46 | 10.57 | 6.37 |

- Massimo r di `aec_orth_bb` = -0.000 (G=60, rumore 10×), media -0.0071 contro 0.0940 empirica.
- AEC non ortogonalizzata: media max 0.0435 (r=-0.019) contro 0.1520 empirica: misura quanto della FC simulata è a lag zero.
- AEC alfa ortogonalizzata: r max -0.022, media 0.0730 (empirica 0.2105). BFC Amato: media max 0.1576 (empirica 0.0454); Pearson 2–40 Hz: media max 0.0003.
- CoG alfa simulato 9.95–10.05 Hz contro 9.86 Hz empirico; psd_rmse 0.750–1.196.
- Regola applicata: **FC debole/intermedia (nessuna delle tre regole soddisfatta)** (regola 1 [media orth ≥ 0.047 o r ≥ 0.2]: False; regola 2 [orth < 0.02 ovunque e aec_bb ≥ 0.05]: False; regola 3 [tutte < 0.02 e r < 0.1]: False) → si prosegue al passo 2 (la regola non ferma più la pipeline: il passo 1 testa solo mu = 0.22, i passi 2–3 esplorano mu vicino alla biforcazione).

Figura: `step1_diag/step1_diag.png`


## Passo 2 — Mappa di biforcazione del nodo isolato

Griglia mu 0.050–0.220 (2 valori) × lp [0.0], 20 s simulati, ultimi 10 s analizzati, fixed point se ampiezza picco-picco < 0.1 mV. CSV: `step2_nodemap/node_map.csv`; figura `step2_nodemap/step2_nodemap.png`.

| lp | mu_c | f al primo LC (Hz) | n bistabili |
|---|---|---|---|
| 0.0 | 0.1350 | 10.9 | 0 |

### 2b — Verifica di dt (G = 20, lp = 0.1, rumore 3×, seed 1)

| dt (ms) | CoG α | psd_rmse | r_fc (asym) | obj_fc | obj_spec | tempo sim (s) |
|---|---|---|---|---|---|---|
| 0.0625 | 9.937 | 1.0196 | 0.0060 | 8.467 | 7.986 | 66 |
| 0.1000 | 9.930 | 0.9981 | 0.0054 | 7.220 | 7.811 | 41 |

- mu_c(lp): lp=0 → 0.1350.
- Punti bistabili (classificazione diversa tra CI default TVB e piccola perturbazione dello stato zero): 0 su 2.
- Frequenza dei limit cycle: 10.9–10.9 Hz (mediana 10.9 Hz).
- 2b: |ΔCoG| = 0.006 Hz (soglia 0.1), |Δpsd_rmse| = 0.021 (soglia 0.05), |Δr_fc| = 0.001 (soglia 0.05) → **dt = 0.1 ms** nei passi 3–4.


## Passo 3 — Griglia mirata G × lp × mu (6 s, rumore 3×, seed 1, normalizzatori 45 s, fc_mode = asym)

### Fronte di Pareto

| G | lp | mu | obj_fc_asym | obj_fc_sym | obj_spec | r asym | r sym | media aec_bb | media aec_orth_bb | r bfc_amato | r pearson_bb | CoG α | prom. | psd_rmse | no peak |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 10 | 0.1 | 0.1500 | 8.41 | 10.76 | 9.17 | -0.001 | -0.004 | 0.0231 | -0.0097 | -0.025 | -0.016 | 9.88 | 1.555 | 1.208 | 0.00 |

### 10 punti con obj_fc + obj_spec più basso

| G | lp | mu | obj_fc_asym | obj_fc_sym | obj_spec | r asym | r sym | media aec_bb | media aec_orth_bb | r bfc_amato | r pearson_bb | CoG α | prom. | psd_rmse | no peak |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 10 | 0.1 | 0.1500 | 8.41 | 10.76 | 9.17 | -0.001 | -0.004 | 0.0231 | -0.0097 | -0.025 | -0.016 | 9.88 | 1.555 | 1.208 | 0.00 |
| 10 | 0.0 | 0.0750 | 9.73 | 11.31 | 9.20 | 0.027 | 0.015 | 0.0033 | -0.0183 | 0.009 | -0.008 | 10.07 | 1.254 | 1.061 | 0.00 |

- 2/2 simulazioni valide; fronte di Pareto (obj_fc_asym, obj_spec) con 1 punti.
- Migliore obj_fc = 8.41 a G=10, lp=0.1, mu=0.1500 (r=-0.001, CoG 9.88 Hz, obj_spec 9.17).
- Migliore obj_spec = 9.17 a G=10, lp=0.1, mu=0.1500 (CoG 9.88 Hz, r=-0.001, obj_fc 8.41).
- Punti con r (asym) ≥ 0.2 e |ΔCoG| < 0.5 Hz (compromesso cercato): 0. r massimo sym = 0.015, asym = 0.027.
- Scelte applicate: dt = 0.1 ms (da 2b); mu per lp: lp=0 → [0.075, 0.105, 0.125, 0.155]; lp=0.1 → [0.15, 0.22, 0.28, 0.34]; lp=0.2 → [0.15, 0.22, 0.28, 0.34]; lp=0.3 → [0.15, 0.22, 0.28, 0.34]. Fallback: lp=0.1: nessuna biforcazione nel range (o lp non mappato) → mu = [0.15, 0.22, 0.28, 0.34] (fallback); lp=0.2: nessuna biforcazione nel range (o lp non mappato) → mu = [0.15, 0.22, 0.28, 0.34] (fallback); lp=0.3: nessuna biforcazione nel range (o lp non mappato) → mu = [0.15, 0.22, 0.28, 0.34] (fallback).

CSV: `step3_grid/step3_results.csv`, `step3_grid/step3_pareto.csv`. Figure: `step3_grid/step3_maps.png`, `step3_grid/step3_pareto.png`.


## Passo 4 — Conferma a 6 s

| G | lp | mu | n seed | obj_fc_asym | obj_fc_sym | obj_spec | r_fc (asym) | media FC sim (aec_bb) | r bfc_amato | CoG α | prominenza |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 10 | 0.1 | 0.1500 | 2 | 8.87 ± 0.64 | 11.37 ± 0.86 | 9.31 ± 0.19 | -0.013 ± 0.017 | 0.0173 ± 0.0082 | -0.010 ± 0.020 | 9.89 ± 0.02 | 1.494 ± 0.086 |

- 1 punti confermati con seed [1, 2] a 6 s (normalizzatori 45 s).
- Migliore (obj_fc + obj_spec medio minimo = 18.17): G=10, lp=0.1, mu=0.1500.
- Stabilità tra seed del punto migliore: sd obj_fc 0.64, sd obj_spec 0.19, sd r_fc 0.017.
- Variazione rispetto al passo 3 (6 s, seed 1): obj_fc 8.41 → 8.87, obj_spec 9.17 → 9.31 (normalizzatori diversi).

Figura: `step4_confirm/step4_best.png`; CSV `step4_confirm/step4_summary.csv`.


## Conclusioni

- **Punto consigliato**: G = 10, lp = 0.1, mu = 0.1500, rumore 3× NSIG_REF, dt = 0.1 ms, velocità 3 mm/ms. obj_fc = 8.87 ± 0.64, obj_spec = 9.31 ± 0.19.
- **Distanza dal tetto**: r_fc (asym) = -0.013 ± 0.017 (sym -0.021 ± 0.023, asym -0.013 ± 0.017) contro r ≈ 0.87 atteso a 90 s (-2 % del tetto).
- **Limiti residui**:
  - r_fc medio -0.013 resta lontano dal tetto: la struttura spaziale della FC è riprodotta solo in parte.
  - FC media simulata (aec_bb) 0.0173 contro 0.0940 empirica.
  - psd_rmse medio 1.220; r di aec_bb -0.016 e di aec_orth_alpha 0.002.
  - Il fit è su un solo soggetto, un solo seed di rumore per la griglia e senza modello del leakage di sorgente.
- **Prossime prove**: velocità di conduzione (es. 5, 7, 10 mm/ms) al punto consigliato; leakage replicato proiettando il simulato in sensori con il leadfield e ricostruendo con il kernel eLORETA prima di calcolare l'AEC ortogonalizzata; più seed e regolazione fine di mu attorno a mu_c.

