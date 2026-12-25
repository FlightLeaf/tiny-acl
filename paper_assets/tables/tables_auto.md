# Auto-Generated Gate R56-A/B SSOT Markdown Tables

> Generated automatically by `scripts/generate_paper_assets.py` from `results_summary/`.
> **Dual-Track SRAM Transparency**: reports BOTH **Actual Code Layout** (`baselines.py` / C99 `sizeof`) and **Packed Lower-Bound** across all 4 task shapes including `KWS Zero-20 (D=192, K=20)` (`127.8 KB` Q15/Q7). All rows assume Flash-XIP `W` uniformly and `Peak = State + max(Arena, Workspace) + 8 KB Stack + 5 KB HAL`.

## 1. Dual-Track Unified SRAM Ledger (`State / Peak KB`)

| Method | Storage Layout (Actual Code) | MV2 D=179 K=100<br>(Actual / Packed LB) | DSCNN D=192 K=100<br>(Actual / Packed LB) | KWS 35w D=192 K=35<br>(Actual / Packed LB) | KWS Zero-20 D=192 K=20<br>(Actual / Packed LB) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| O-FSCIL (INT8 Proto)† | Q7 Prototypes only | 17.9 / **94.9** | 19.1 / **68.1** | 6.7 / **55.7** | 3.8 / **52.8** |
| CORE-ACL (SeedRP512, r=32) | Q15 Low-Rank + Q7 C | 85.1 / **162.1** | 85.1 / **134.1** | 52.6 / **101.6** | 45.1 / **94.1** |
| Raw Ridge (Clean Q15) | Packed Q15 + Q7 C | 49.6 / **127.7** | 55.7 / **143.3** | 43.5 / **131.1** | 40.7 / **128.3** |
| Deep SLDA (Dense FP32) | Full D×D FP32 `sigma` + `mu` | 195.9/**273.9 OOM** *(LB 134.0/212.1)* | 219.8/**307.4 OOM** *(LB 148.6/236.2)* | 170.5/**258.1 OOM** *(LB 99.0/186.7)* | 159.2/**246.8** *(LB 87.6/175.2)* |
| Deep SLDA (Dense Q15/Q7) | Full D×D Q15 `sigma` + Q7 `mu` | 81.2/**159.3** *(LB 50.1/128.2)* | 91.9/**179.6** *(LB 56.1/143.8)* | 79.0/**166.6** *(LB 43.2/130.8)* | 76.0/**163.6** *(LB 40.2/127.8)* |
| Deep SLDA (Dense Q15/Q15) | Full D×D Q15 `sigma` + Q15 `mu` | 98.7/**176.7** *(LB 67.6/145.6)* | 110.7/**198.3** *(LB 74.9/162.5)* | 85.5/**173.2** *(LB 49.7/137.4)* | 79.7/**167.4** *(LB 43.9/131.6)* |
| Deep SLDA (Dense Q7/Q7) | Full D×D Q7 `sigma` + Q7 `mu` | 49.9/**128.0** *(LB 34.4/112.4)* | 55.9/**143.6** *(LB 38.0/125.7)* | 43.0/**130.6** *(LB 25.1/112.7)* | 40.0/**127.6** *(LB 22.1/109.7)* |
| FeCAM-Shared (Dense+Prec FP32) | Full `shared_S` + `shared_prec` | 321.0/**399.1 OOM** *(LB 134.0/212.1)* | 363.8/**451.4 OOM** *(LB 148.6/236.2)* | 314.5/**402.1 OOM** *(LB 99.0/186.7)* | 303.2/**390.8 OOM** *(LB 87.6/175.2)* |
| FeCAM-Shared (Dense Q15/Q7) | Full Q15 `shared_S`, no `prec` | 81.2/**159.3** *(LB 50.1/128.2)* | 91.9/**179.6** *(LB 56.1/143.8)* | 79.0/**166.6** *(LB 43.2/130.8)* | 76.0/**163.6** *(LB 40.2/127.8)* |
| FeCAM-Shared (Dense Q15/Q15) | Full Q15 `shared_S` + Q15 `mu` | 98.7/**176.7** *(LB 67.6/145.6)* | 110.7/**198.3** *(LB 74.9/162.5)* | 85.5/**173.2** *(LB 49.7/137.4)* | 79.7/**167.4** *(LB 43.9/131.6)* |
| FeCAM (Per-Class, Dense+Prec) | 2×K full D×D FP32 (`S`+`prec`) | **24.5 MB OOM** / (6.2 MB) | **28.2 MB OOM** / (7.1 MB) | **9.9 MB OOM** / (2.5 MB) | **5.6 MB OOM** / (1.4 MB) |
| **TinyACL v3.0 (Q7/Q7, <128 KB SRAM)** | **Packed Lower-Tri Q7 + Q7 C** | 34.4 / **112.4** | 38.0 / **125.7** | 25.1 / **112.7** | 22.1 / **109.7** |
| **TinyACL v3.0 (Q15/Q7)** | **Packed Lower-Tri Q15 + Q7 C** | 50.1 / **128.2** | 56.1 / **143.8** | 43.2 / **130.8** | 40.2 / **127.8** |
| **TinyACL v3.0 (Q15/Q15)** | **Packed Lower-Tri Q15 + Q15 C** | 67.6 / **145.6** | 74.9 / **162.5** | 49.7 / **137.4** | 43.9 / **131.6** |
| TinyACL FP32 Reference | Packed Lower-Tri FP32 + FP32 C | 134.0 / **212.1** | 148.6 / **236.2** | 99.0 / **186.7** | 87.6 / **175.2** |

## 2. Gate R56-B4 Single-Environment Deterministic Stability & Condition Number (`r56_deterministic_ablation_cond.csv` — 0 Monotonicity Violations)

| Shrinkage Rule (Online Welford Cov.) | Prec. | Vision 50%-Ov. (MV2, 30t) | Vision Zero-Ov. (DSCNN, 30t) | Audio Zero-Ov. (KWS, 12t) | 10-Track Fails (/264) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Fixed-Shrinkage SLDA (10^-4**) | `Q15` | `50.49±0.01%` (0/30, κ=96) | `34.12±0.01%` (0/30, κ=323) | `72.51±0.03%` (0/12, κ=288) | `0/264` |
| OAS-only (c_q=**0, no Wigner) | `Q15` | `50.69±0.02%` (0/30, κ=298) | `35.96±0.05%` (0/30, κ=8438) | `76.46±0.09%` (0/12, κ=5611) | `0/264` |
| Wigner-only (c_q=**2.0, no OAS) | `Q15` | `50.68±0.02%` (0/30, κ=309) | `35.92±0.03%` (0/30, κ=7557) | `76.32±0.01%` (0/12, κ=4960) | `0/264` |
| QA-OAS single (c_q=**1.0) | `Q15` | `50.68±0.01%` (0/30, κ=294) | `35.94±0.06%` (0/30, κ=7344) | `76.36±0.04%` (0/12, κ=4968) | `0/264` |
| QA-OAS single (c_q=**1.5) | `Q15` | `50.68±0.01%` (0/30, κ=292) | `35.91±0.04%` (0/30, κ=6897) | `76.30±0.03%` (0/12, κ=4698) | `0/264` |
| QA-OAS single (c_q=**2.0) | `Q15` | `50.68±0.00%` (0/30, κ=290) | `35.89±0.04%` (0/30, κ=6502) | `76.25±0.01%` (0/12, κ=4457) | `0/264` |
| **QA-OAS-Cum (c_q'=**1.0, +4 B)** | `Q15` | `50.68±0.01%` (0/30, κ=292) | `35.90±0.05%` (0/30, κ=6822) | `76.31±0.01%` (0/12, κ=4831) | `0/264` |
| Fixed-Shrinkage SLDA (10^-4**) | `Q10` | `50.55±0.12%` (0/30, κ=104) | `34.10±0.06%` (0/30, κ=447) | `72.61±0.13%` (0/12, κ=425) | `0/264` |
| OAS-only (c_q=**0, no Wigner) | `Q10` | `50.53±0.18%` (0/30, κ=376) | `34.11±0.60%` (30/30, κ=∞) | `74.34±0.29%` (12/12, κ=∞) | `144/264` |
| Wigner-only (c_q=**2.0, no OAS) | `Q10` | `50.59±0.07%` (0/30, κ=125) | `34.43±0.10%` (0/30, κ=655) | `72.88±0.09%` (0/12, κ=479) | `0/264` |
| QA-OAS single (c_q=**1.0) | `Q10` | `50.66±0.04%` (0/30, κ=182) | `32.70±1.94%` (0/30, κ=2384) | `74.26±0.25%` (0/12, κ=1658) | `3/264` |
| QA-OAS single (c_q=**1.5) | `Q10` | `50.59±0.07%` (0/30, κ=145) | `34.63±0.18%` (0/30, κ=1016) | `73.57±0.29%` (0/12, κ=736) | `0/264` |
| QA-OAS single (c_q=**2.0) | `Q10` | `50.59±0.05%` (0/30, κ=120) | `34.43±0.08%` (0/30, κ=646) | `72.87±0.11%` (0/12, κ=473) | `0/264` |
| **QA-OAS-Cum (c_q'=**1.0, +4 B)** | `Q10` | `50.56±0.05%` (0/30, κ=142) | `34.47±0.12%` (0/30, κ=950) | `73.63±0.28%` (0/12, κ=1075) | `0/264` |
| Fixed-Shrinkage SLDA (10^-4**) | `Q7` | `48.21±3.46%` (6/30, κ=395) | `32.58±0.17%` (30/30, κ=∞) | `70.80±0.10%` (12/12, κ=∞) | `197/264` |
| OAS-only (c_q=**0, no Wigner) | `Q7` | `50.10±0.29%` (30/30, κ=∞) | `31.27±0.03%` (30/30, κ=∞) | `68.68±0.06%` (12/12, κ=∞) | `264/264` |
| Wigner-only (c_q=**2.0, no OAS) | `Q7` | `50.19±0.03%` (0/30, κ=59) | `32.57±0.17%` (0/30, κ=233) | `70.38±0.10%` (0/12, κ=151) | `0/264` |
| QA-OAS single (c_q=**1.0) | `Q7` | `50.04±0.26%` (0/30, κ=162) | `33.10±0.16%` (16/30, κ=1177) | `71.24±0.08%` (3/12, κ=1051) | `58/264` |
| QA-OAS single (c_q=**1.5) | `Q7` | `50.20±0.13%` (0/30, κ=86) | `33.08±0.14%` (0/30, κ=489) | `71.24±0.08%` (0/12, κ=275) | `0/264` |
| QA-OAS single (c_q=**2.0) | `Q7` | `50.19±0.04%` (0/30, κ=58) | `32.56±0.17%` (0/30, κ=231) | `70.38±0.10%` (0/12, κ=151) | `0/264` |
| **QA-OAS-Cum (c_q'=**1.0, +4 B)** | `Q7` | `50.18±0.05%` (0/30, κ=84) | `32.59±0.21%` (0/30, κ=422) | `71.30±0.06%` (0/12, κ=533) | `0/264` |

## 3. Paired Statistical Significance (`r3_paired_significance.csv` + `r56_std_b50_last_paired_significance.csv` — Seed-42 Exact McNemar + 10k Bootstrap 95% CI + Holm FWER=0.05)

| Scenario | Protocol / Endpoint | Basis | Method A vs Method B | Δ (pp) | 95% Bootstrap CI | McNemar $p$ | Raw Sig | Holm-112 | Holm-28 (Q15/Q15) |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `mv2_50ov` | `cil` | `same_prec_Q15Q7` | `TinyACL_v3_QA-OAS_Q15Q7` vs `DeepSLDA_Plastic_Q15Q7` | `+0.19` | `[-0.12, +0.50]` | `2.558e-01` | **ns** | **ns** | **—** |
| `mv2_50ov` | `cil` | `same_prec_Q15Q7` | `TinyACL_v3_QA-OAS_Q15Q7` vs `FeCAM_Shared_Q15Q7` | `+0.00` | `[-0.59, +0.59]` | `1.000e+00` | **ns** | **ns** | **—** |
| `mv2_50ov` | `cil` | `same_prec_Q15Q15` | `TinyACL_v3_QA-OAS_Q15Q15` vs `DeepSLDA_Plastic_Q15Q15` | `+0.27` | `[-0.04, +0.58]` | `1.019e-01` | **ns** | **ns** | **ns** |
| `mv2_50ov` | `cil` | `same_prec_Q15Q15` | `TinyACL_v3_QA-OAS_Q15Q15` vs `FeCAM_Shared_Q15Q15` | `-0.06` | `[-0.64, +0.52]` | `8.662e-01` | **ns** | **ns** | **ns** |
| `mv2_50ov` | `cil` | `iso_sram` | `TinyACL_v3_QA-OAS_Q15Q15` vs `DeepSLDA_Plastic_Q15Q7` | `+0.22` | `[-0.10, +0.54]` | `1.944e-01` | **ns** | **ns** | **—** |
| `mv2_50ov` | `cil` | `iso_sram` | `TinyACL_v3_QA-OAS_Q15Q15` vs `FeCAM_Shared_Q15Q7` | `+0.03` | `[-0.55, +0.61]` | `9.465e-01` | **ns** | **ns** | **—** |
| `mv2_50ov` | `si_blurry` | `same_prec_Q15Q7` | `TinyACL_v3_QA-OAS_Q15Q7` vs `DeepSLDA_Plastic_Q15Q7` | `+0.20` | `[-0.12, +0.53]` | `2.527e-01` | **ns** | **ns** | **—** |
| `mv2_50ov` | `si_blurry` | `same_prec_Q15Q7` | `TinyACL_v3_QA-OAS_Q15Q7` vs `FeCAM_Shared_Q15Q7` | `-0.10` | `[-0.69, +0.46]` | `7.603e-01` | **ns** | **ns** | **—** |
| `mv2_50ov` | `si_blurry` | `same_prec_Q15Q15` | `TinyACL_v3_QA-OAS_Q15Q15` vs `DeepSLDA_Plastic_Q15Q15` | `+0.33` | `[+0.02, +0.64]` | `4.403e-02` | ***** | **ns** | **ns** |
| `mv2_50ov` | `si_blurry` | `same_prec_Q15Q15` | `TinyACL_v3_QA-OAS_Q15Q15` vs `FeCAM_Shared_Q15Q15` | `+0.00` | `[-0.59, +0.57]` | `1.000e+00` | **ns** | **ns** | **ns** |
| `mv2_50ov` | `si_blurry` | `iso_sram` | `TinyACL_v3_QA-OAS_Q15Q15` vs `DeepSLDA_Plastic_Q15Q7` | `+0.33` | `[+0.00, +0.66]` | `6.137e-02` | **ns** | **ns** | **—** |
| `mv2_50ov` | `si_blurry` | `iso_sram` | `TinyACL_v3_QA-OAS_Q15Q15` vs `FeCAM_Shared_Q15Q7` | `+0.03` | `[-0.54, +0.61]` | `9.458e-01` | **ns** | **ns** | **—** |
| `dscnn_50ov` | `cil` | `same_prec_Q15Q7` | `TinyACL_v3_QA-OAS_Q15Q7` vs `DeepSLDA_Plastic_Q15Q7` | `+0.08` | `[-0.20, +0.36]` | `6.259e-01` | **ns** | **ns** | **—** |
| `dscnn_50ov` | `cil` | `same_prec_Q15Q7` | `TinyACL_v3_QA-OAS_Q15Q7` vs `FeCAM_Shared_Q15Q7` | `+0.50` | `[-0.12, +1.12]` | `1.227e-01` | **ns** | **ns** | **—** |
| `dscnn_50ov` | `cil` | `same_prec_Q15Q15` | `TinyACL_v3_QA-OAS_Q15Q15` vs `DeepSLDA_Plastic_Q15Q15` | `+0.08` | `[-0.19, +0.35]` | `6.117e-01` | **ns** | **ns** | **ns** |
| `dscnn_50ov` | `cil` | `same_prec_Q15Q15` | `TinyACL_v3_QA-OAS_Q15Q15` vs `FeCAM_Shared_Q15Q15` | `+0.70` | `[+0.07, +1.34]` | `3.020e-02` | ***** | **ns** | **ns** |
| `dscnn_50ov` | `cil` | `iso_sram` | `TinyACL_v3_QA-OAS_Q15Q15` vs `DeepSLDA_Plastic_Q15Q7` | `+0.15` | `[-0.14, +0.44]` | `3.442e-01` | **ns** | **ns** | **—** |
| `dscnn_50ov` | `cil` | `iso_sram` | `TinyACL_v3_QA-OAS_Q15Q15` vs `FeCAM_Shared_Q15Q7` | `+0.57` | `[-0.06, +1.21]` | `7.845e-02` | **ns** | **ns** | **—** |
| `dscnn_50ov` | `si_blurry` | `same_prec_Q15Q7` | `TinyACL_v3_QA-OAS_Q15Q7` vs `DeepSLDA_Plastic_Q15Q7` | `-0.05` | `[-0.33, +0.23]` | `7.821e-01` | **ns** | **ns** | **—** |
| `dscnn_50ov` | `si_blurry` | `same_prec_Q15Q7` | `TinyACL_v3_QA-OAS_Q15Q7` vs `FeCAM_Shared_Q15Q7` | `+0.60` | `[-0.04, +1.24]` | `6.806e-02` | **ns** | **ns** | **—** |
| `dscnn_50ov` | `si_blurry` | `same_prec_Q15Q15` | `TinyACL_v3_QA-OAS_Q15Q15` vs `DeepSLDA_Plastic_Q15Q15` | `+0.07` | `[-0.20, +0.34]` | `6.609e-01` | **ns** | **ns** | **ns** |
| `dscnn_50ov` | `si_blurry` | `same_prec_Q15Q15` | `TinyACL_v3_QA-OAS_Q15Q15` vs `FeCAM_Shared_Q15Q15` | `+0.68` | `[+0.05, +1.31]` | `3.550e-02` | ***** | **ns** | **ns** |
| `dscnn_50ov` | `si_blurry` | `iso_sram` | `TinyACL_v3_QA-OAS_Q15Q15` vs `DeepSLDA_Plastic_Q15Q7` | `+0.21` | `[-0.10, +0.52]` | `2.103e-01` | **ns** | **ns** | **—** |
| `dscnn_50ov` | `si_blurry` | `iso_sram` | `TinyACL_v3_QA-OAS_Q15Q15` vs `FeCAM_Shared_Q15Q7` | `+0.86` | `[+0.23, +1.49]` | `7.810e-03` | ****** | **ns** | **—** |
| `mv2_zero` | `cil` | `same_prec_Q15Q7` | `TinyACL_v3_QA-OAS_Q15Q7` vs `DeepSLDA_Plastic_Q15Q7` | `+0.16` | `[-0.39, +0.69]` | `5.864e-01` | **ns** | **ns** | **—** |
| `mv2_zero` | `cil` | `same_prec_Q15Q7` | `TinyACL_v3_QA-OAS_Q15Q7` vs `FeCAM_Shared_Q15Q7` | `+1.05` | `[+0.40, +1.70]` | `1.427e-03` | ****** | **ns** | **—** |
| `mv2_zero` | `cil` | `same_prec_Q15Q15` | `TinyACL_v3_QA-OAS_Q15Q15` vs `DeepSLDA_Plastic_Q15Q15` | `+0.88` | `[+0.47, +1.29]` | `3.176e-05` | ******* | **Sig** | **Sig** |
| `mv2_zero` | `cil` | `same_prec_Q15Q15` | `TinyACL_v3_QA-OAS_Q15Q15` vs `FeCAM_Shared_Q15Q15` | `+1.81` | `[+1.21, +2.39]` | `2.285e-09` | ******* | **Sig** | **Sig** |
| `mv2_zero` | `cil` | `iso_sram` | `TinyACL_v3_QA-OAS_Q15Q15` vs `DeepSLDA_Plastic_Q15Q7` | `+0.90` | `[+0.49, +1.31]` | `2.166e-05` | ******* | **Sig** | **—** |
| `mv2_zero` | `cil` | `iso_sram` | `TinyACL_v3_QA-OAS_Q15Q15` vs `FeCAM_Shared_Q15Q7` | `+1.79` | `[+1.19, +2.38]` | `3.719e-09` | ******* | **Sig** | **—** |
| `mv2_zero` | `si_blurry` | `same_prec_Q15Q7` | `TinyACL_v3_QA-OAS_Q15Q7` vs `DeepSLDA_Plastic_Q15Q7` | `-0.72` | `[-1.30, -0.14]` | `1.816e-02` | ***** | **ns** | **—** |
| `mv2_zero` | `si_blurry` | `same_prec_Q15Q7` | `TinyACL_v3_QA-OAS_Q15Q7` vs `FeCAM_Shared_Q15Q7` | `+0.50` | `[-0.20, +1.18]` | `1.610e-01` | **ns** | **ns** | **—** |
| `mv2_zero` | `si_blurry` | `same_prec_Q15Q15` | `TinyACL_v3_QA-OAS_Q15Q15` vs `DeepSLDA_Plastic_Q15Q15` | `+0.90` | `[+0.49, +1.31]` | `2.792e-05` | ******* | **Sig** | **Sig** |
| `mv2_zero` | `si_blurry` | `same_prec_Q15Q15` | `TinyACL_v3_QA-OAS_Q15Q15` vs `FeCAM_Shared_Q15Q15` | `+1.81` | `[+1.20, +2.40]` | `2.478e-09` | ******* | **Sig** | **Sig** |
| `mv2_zero` | `si_blurry` | `iso_sram` | `TinyACL_v3_QA-OAS_Q15Q15` vs `DeepSLDA_Plastic_Q15Q7` | `+0.85` | `[+0.42, +1.29]` | `1.744e-04` | ******* | **Sig** | **—** |
| `mv2_zero` | `si_blurry` | `iso_sram` | `TinyACL_v3_QA-OAS_Q15Q15` vs `FeCAM_Shared_Q15Q7` | `+2.07` | `[+1.47, +2.65]` | `7.985e-12` | ******* | **Sig** | **—** |
| `dscnn_zero` | `cil` | `same_prec_Q15Q7` | `TinyACL_v3_QA-OAS_Q15Q7` vs `DeepSLDA_Plastic_Q15Q7` | `+1.78` | `[+1.23, +2.33]` | `4.274e-10` | ******* | **Sig** | **—** |
| `dscnn_zero` | `cil` | `same_prec_Q15Q7` | `TinyACL_v3_QA-OAS_Q15Q7` vs `FeCAM_Shared_Q15Q7` | `+4.81` | `[+4.07, +5.56]` | `1.581e-37` | ******* | **Sig** | **—** |
| `dscnn_zero` | `cil` | `same_prec_Q15Q15` | `TinyACL_v3_QA-OAS_Q15Q15` vs `DeepSLDA_Plastic_Q15Q15` | `+2.60` | `[+2.08, +3.12]` | `1.664e-22` | ******* | **Sig** | **Sig** |
| `dscnn_zero` | `cil` | `same_prec_Q15Q15` | `TinyACL_v3_QA-OAS_Q15Q15` vs `FeCAM_Shared_Q15Q15` | `+5.63` | `[+4.92, +6.36]` | `2.862e-54` | ******* | **Sig** | **Sig** |
| `dscnn_zero` | `cil` | `iso_sram` | `TinyACL_v3_QA-OAS_Q15Q15` vs `DeepSLDA_Plastic_Q15Q7` | `+2.62` | `[+2.09, +3.14]` | `4.599e-22` | ******* | **Sig** | **—** |
| `dscnn_zero` | `cil` | `iso_sram` | `TinyACL_v3_QA-OAS_Q15Q15` vs `FeCAM_Shared_Q15Q7` | `+5.65` | `[+4.94, +6.37]` | `9.324e-54` | ******* | **Sig** | **—** |
| `dscnn_zero` | `si_blurry` | `same_prec_Q15Q7` | `TinyACL_v3_QA-OAS_Q15Q7` vs `DeepSLDA_Plastic_Q15Q7` | `+1.07` | `[+0.49, +1.63]` | `2.888e-04` | ******* | **Sig** | **—** |
| `dscnn_zero` | `si_blurry` | `same_prec_Q15Q7` | `TinyACL_v3_QA-OAS_Q15Q7` vs `FeCAM_Shared_Q15Q7` | `+3.99` | `[+3.25, +4.75]` | `1.483e-25` | ******* | **Sig** | **—** |
| `dscnn_zero` | `si_blurry` | `same_prec_Q15Q15` | `TinyACL_v3_QA-OAS_Q15Q15` vs `DeepSLDA_Plastic_Q15Q15` | `+2.52` | `[+2.00, +3.04]` | `3.317e-21` | ******* | **Sig** | **Sig** |
| `dscnn_zero` | `si_blurry` | `same_prec_Q15Q15` | `TinyACL_v3_QA-OAS_Q15Q15` vs `FeCAM_Shared_Q15Q15` | `+5.57` | `[+4.86, +6.29]` | `2.307e-53` | ******* | **Sig** | **Sig** |
| `dscnn_zero` | `si_blurry` | `iso_sram` | `TinyACL_v3_QA-OAS_Q15Q15` vs `DeepSLDA_Plastic_Q15Q7` | `+2.81` | `[+2.26, +3.36]` | `1.367e-23` | ******* | **Sig** | **—** |
| `dscnn_zero` | `si_blurry` | `iso_sram` | `TinyACL_v3_QA-OAS_Q15Q15` vs `FeCAM_Shared_Q15Q7` | `+5.73` | `[+5.01, +6.45]` | `8.616e-56` | ******* | **Sig** | **—** |
| `kws_all35` | `cil` | `same_prec_Q15Q7` | `TinyACL_v3_QA-OAS_Q15Q7` vs `DeepSLDA_Plastic_Q15Q7` | `+2.21` | `[+1.78, +2.64]` | `1.131e-23` | ******* | **Sig** | **—** |
| `kws_all35` | `cil` | `same_prec_Q15Q7` | `TinyACL_v3_QA-OAS_Q15Q7` vs `FeCAM_Shared_Q15Q7` | `+4.03` | `[+3.48, +4.60]` | `8.244e-45` | ******* | **Sig** | **—** |
| `kws_all35` | `cil` | `same_prec_Q15Q15` | `TinyACL_v3_QA-OAS_Q15Q15` vs `DeepSLDA_Plastic_Q15Q15` | `+2.28` | `[+1.86, +2.70]` | `1.932e-26` | ******* | **Sig** | **Sig** |
| `kws_all35` | `cil` | `same_prec_Q15Q15` | `TinyACL_v3_QA-OAS_Q15Q15` vs `FeCAM_Shared_Q15Q15` | `+4.16` | `[+3.62, +4.72]` | `4.135e-50` | ******* | **Sig** | **Sig** |
| `kws_all35` | `cil` | `iso_sram` | `TinyACL_v3_QA-OAS_Q15Q15` vs `DeepSLDA_Plastic_Q15Q7` | `+2.32` | `[+1.90, +2.74]` | `2.286e-27` | ******* | **Sig** | **—** |
| `kws_all35` | `cil` | `iso_sram` | `TinyACL_v3_QA-OAS_Q15Q15` vs `FeCAM_Shared_Q15Q7` | `+4.14` | `[+3.60, +4.70]` | `1.849e-49` | ******* | **Sig** | **—** |
| `kws_all35` | `si_blurry` | `same_prec_Q15Q7` | `TinyACL_v3_QA-OAS_Q15Q7` vs `DeepSLDA_Plastic_Q15Q7` | `+2.16` | `[+1.74, +2.60]` | `1.737e-22` | ******* | **Sig** | **—** |
| `kws_all35` | `si_blurry` | `same_prec_Q15Q7` | `TinyACL_v3_QA-OAS_Q15Q7` vs `FeCAM_Shared_Q15Q7` | `+3.93` | `[+3.37, +4.50]` | `5.162e-43` | ******* | **Sig** | **—** |
| `kws_all35` | `si_blurry` | `same_prec_Q15Q15` | `TinyACL_v3_QA-OAS_Q15Q15` vs `DeepSLDA_Plastic_Q15Q15` | `+2.35` | `[+1.94, +2.77]` | `5.133e-28` | ******* | **Sig** | **Sig** |
| `kws_all35` | `si_blurry` | `same_prec_Q15Q15` | `TinyACL_v3_QA-OAS_Q15Q15` vs `FeCAM_Shared_Q15Q15` | `+4.22` | `[+3.66, +4.77]` | `5.251e-51` | ******* | **Sig** | **Sig** |
| `kws_all35` | `si_blurry` | `iso_sram` | `TinyACL_v3_QA-OAS_Q15Q15` vs `DeepSLDA_Plastic_Q15Q7` | `+2.44` | `[+2.01, +2.86]` | `1.062e-29` | ******* | **Sig** | **—** |
| `kws_all35` | `si_blurry` | `iso_sram` | `TinyACL_v3_QA-OAS_Q15Q15` vs `FeCAM_Shared_Q15Q7` | `+4.21` | `[+3.65, +4.76]` | `6.021e-51` | ******* | **Sig** | **—** |
| `kws_zero20` | `cil` | `same_prec_Q15Q7` | `TinyACL_v3_QA-OAS_Q15Q7` vs `DeepSLDA_Plastic_Q15Q7` | `+3.78` | `[+3.05, +4.52]` | `3.667e-24` | ******* | **Sig** | **—** |
| `kws_zero20` | `cil` | `same_prec_Q15Q7` | `TinyACL_v3_QA-OAS_Q15Q7` vs `FeCAM_Shared_Q15Q7` | `+7.65` | `[+6.70, +8.61]` | `1.708e-54` | ******* | **Sig** | **—** |
| `kws_zero20` | `cil` | `same_prec_Q15Q15` | `TinyACL_v3_QA-OAS_Q15Q15` vs `DeepSLDA_Plastic_Q15Q15` | `+3.85` | `[+3.14, +4.60]` | `1.091e-25` | ******* | **Sig** | **Sig** |
| `kws_zero20` | `cil` | `same_prec_Q15Q15` | `TinyACL_v3_QA-OAS_Q15Q15` vs `FeCAM_Shared_Q15Q15` | `+8.03` | `[+7.09, +8.99]` | `1.363e-61` | ******* | **Sig** | **Sig** |
| `kws_zero20` | `cil` | `iso_sram` | `TinyACL_v3_QA-OAS_Q15Q15` vs `DeepSLDA_Plastic_Q15Q7` | `+4.11` | `[+3.38, +4.85]` | `9.568e-29` | ******* | **Sig** | **—** |
| `kws_zero20` | `cil` | `iso_sram` | `TinyACL_v3_QA-OAS_Q15Q15` vs `FeCAM_Shared_Q15Q7` | `+7.98` | `[+7.03, +8.94]` | `5.428e-61` | ******* | **Sig** | **—** |
| `kws_zero20` | `si_blurry` | `same_prec_Q15Q7` | `TinyACL_v3_QA-OAS_Q15Q7` vs `DeepSLDA_Plastic_Q15Q7` | `+3.56` | `[+2.82, +4.32]` | `7.427e-21` | ******* | **Sig** | **—** |
| `kws_zero20` | `si_blurry` | `same_prec_Q15Q7` | `TinyACL_v3_QA-OAS_Q15Q7` vs `FeCAM_Shared_Q15Q7` | `+7.59` | `[+6.65, +8.58]` | `4.983e-53` | ******* | **Sig** | **—** |
| `kws_zero20` | `si_blurry` | `same_prec_Q15Q15` | `TinyACL_v3_QA-OAS_Q15Q15` vs `DeepSLDA_Plastic_Q15Q15` | `+3.83` | `[+3.12, +4.58]` | `1.638e-25` | ******* | **Sig** | **Sig** |
| `kws_zero20` | `si_blurry` | `same_prec_Q15Q15` | `TinyACL_v3_QA-OAS_Q15Q15` vs `FeCAM_Shared_Q15Q15` | `+7.98` | `[+7.03, +8.94]` | `1.859e-60` | ******* | **Sig** | **Sig** |
| `kws_zero20` | `si_blurry` | `iso_sram` | `TinyACL_v3_QA-OAS_Q15Q15` vs `DeepSLDA_Plastic_Q15Q7` | `+3.89` | `[+3.18, +4.63]` | `6.432e-26` | ******* | **Sig** | **—** |
| `kws_zero20` | `si_blurry` | `iso_sram` | `TinyACL_v3_QA-OAS_Q15Q15` vs `FeCAM_Shared_Q15Q7` | `+7.92` | `[+6.98, +8.88]` | `7.314e-60` | ******* | **Sig** | **—** |
| `mv2_50ov_std_b50inc50` | `std_b50_inc50 (Novel-50)` | `same_prec_Q15Q7` | `TinyACL_v3_QA-OAS_Q15Q7` vs `DeepSLDA_Plastic_Q15Q7` | `+1.06` | `[+0.56, +1.58]` | `5.003e-05` | ******* | **Sig** | **—** |
| `mv2_50ov_std_b50inc50` | `std_b50_inc50 (Novel-50)` | `same_prec_Q15Q7` | `TinyACL_v3_QA-OAS_Q15Q7` vs `FeCAM_Shared_Q15Q7` | `+0.58` | `[-0.34, +1.52]` | `2.470e-01` | **ns** | **ns** | **—** |
| `mv2_50ov_std_b50inc50` | `std_b50_inc50 (Novel-50)` | `same_prec_Q15Q15` | `TinyACL_v3_QA-OAS_Q15Q15` vs `DeepSLDA_Plastic_Q15Q15` | `+1.20` | `[+0.68, +1.72]` | `6.323e-06` | ******* | **Sig** | **Sig** |
| `mv2_50ov_std_b50inc50` | `std_b50_inc50 (Novel-50)` | `same_prec_Q15Q15` | `TinyACL_v3_QA-OAS_Q15Q15` vs `FeCAM_Shared_Q15Q15` | `+0.48` | `[-0.44, +1.40]` | `3.371e-01` | **ns** | **ns** | **ns** |
| `mv2_50ov_std_b50inc50` | `std_b50_inc50 (Novel-50)` | `iso_sram` | `TinyACL_v3_QA-OAS_Q15Q15` vs `DeepSLDA_Plastic_Q15Q7` | `+1.10` | `[+0.58, +1.64]` | `5.285e-05` | ******* | **Sig** | **—** |
| `mv2_50ov_std_b50inc50` | `std_b50_inc50 (Novel-50)` | `iso_sram` | `TinyACL_v3_QA-OAS_Q15Q15` vs `FeCAM_Shared_Q15Q7` | `+0.62` | `[-0.32, +1.56]` | `2.117e-01` | **ns** | **ns** | **—** |
| `dscnn_50ov_std_b50inc50` | `std_b50_inc50 (Novel-50)` | `same_prec_Q15Q7` | `TinyACL_v3_QA-OAS_Q15Q7` vs `DeepSLDA_Plastic_Q15Q7` | `+0.52` | `[+0.08, +0.98]` | `2.674e-02` | ***** | **ns** | **—** |
| `dscnn_50ov_std_b50inc50` | `std_b50_inc50 (Novel-50)` | `same_prec_Q15Q7` | `TinyACL_v3_QA-OAS_Q15Q7` vs `FeCAM_Shared_Q15Q7` | `+1.12` | `[+0.20, +2.06]` | `2.300e-02` | ***** | **ns** | **—** |
| `dscnn_50ov_std_b50inc50` | `std_b50_inc50 (Novel-50)` | `same_prec_Q15Q15` | `TinyACL_v3_QA-OAS_Q15Q15` vs `DeepSLDA_Plastic_Q15Q15` | `+0.46` | `[+0.06, +0.88]` | `3.802e-02` | ***** | **ns** | **ns** |
| `dscnn_50ov_std_b50inc50` | `std_b50_inc50 (Novel-50)` | `same_prec_Q15Q15` | `TinyACL_v3_QA-OAS_Q15Q15` vs `FeCAM_Shared_Q15Q15` | `+1.18` | `[+0.24, +2.12]` | `1.716e-02` | ***** | **ns** | **ns** |
| `dscnn_50ov_std_b50inc50` | `std_b50_inc50 (Novel-50)` | `iso_sram` | `TinyACL_v3_QA-OAS_Q15Q15` vs `DeepSLDA_Plastic_Q15Q7` | `+0.46` | `[+0.00, +0.94]` | `6.354e-02` | **ns** | **ns** | **—** |
| `dscnn_50ov_std_b50inc50` | `std_b50_inc50 (Novel-50)` | `iso_sram` | `TinyACL_v3_QA-OAS_Q15Q15` vs `FeCAM_Shared_Q15Q7` | `+1.06` | `[+0.12, +2.00]` | `3.264e-02` | ***** | **ns** | **—** |
| `mv2_50ov_std_b50inc50` | `std_b50 (All-100, N=10k)` | `same_prec_Q15Q7` | `TinyACL_v3_QA-OAS_Q15Q7` vs `DeepSLDA_Plastic_Q15Q7` | `+0.19` | `[-0.12, +0.50]` | `2.596e-01` | **ns** | **ns** | **ns** |
| `mv2_50ov_std_b50inc50` | `std_b50 (All-100, N=10k)` | `same_prec_Q15Q7` | `TinyACL_v3_QA-OAS_Q15Q7` vs `FeCAM_Shared_Q15Q7` | `+0.01` | `[-0.58, +0.60]` | `1.000e+00` | **ns** | **ns** | **ns** |
| `mv2_50ov_std_b50inc50` | `std_b50 (All-100, N=10k)` | `same_prec_Q15Q15` | `TinyACL_v3_QA-OAS_Q15Q15` vs `DeepSLDA_Plastic_Q15Q15` | `+0.31` | `[+0.00, +0.62]` | `6.008e-02` | **ns** | **ns** | **ns** |
| `mv2_50ov_std_b50inc50` | `std_b50 (All-100, N=10k)` | `same_prec_Q15Q15` | `TinyACL_v3_QA-OAS_Q15Q15` vs `FeCAM_Shared_Q15Q15` | `-0.02` | `[-0.61, +0.55]` | `9.731e-01` | **ns** | **ns** | **ns** |
| `dscnn_50ov_std_b50inc50` | `std_b50 (All-100, N=10k)` | `same_prec_Q15Q7` | `TinyACL_v3_QA-OAS_Q15Q7` vs `DeepSLDA_Plastic_Q15Q7` | `+0.08` | `[-0.21, +0.36]` | `6.275e-01` | **ns** | **ns** | **ns** |
| `dscnn_50ov_std_b50inc50` | `std_b50 (All-100, N=10k)` | `same_prec_Q15Q7` | `TinyACL_v3_QA-OAS_Q15Q7` vs `FeCAM_Shared_Q15Q7` | `+0.51` | `[-0.11, +1.14]` | `1.154e-01` | **ns** | **ns** | **ns** |
| `dscnn_50ov_std_b50inc50` | `std_b50 (All-100, N=10k)` | `same_prec_Q15Q15` | `TinyACL_v3_QA-OAS_Q15Q15` vs `DeepSLDA_Plastic_Q15Q15` | `+0.06` | `[-0.21, +0.33]` | `7.155e-01` | **ns** | **ns** | **ns** |
| `dscnn_50ov_std_b50inc50` | `std_b50 (All-100, N=10k)` | `same_prec_Q15Q15` | `TinyACL_v3_QA-OAS_Q15Q15` vs `FeCAM_Shared_Q15Q15` | `+0.67` | `[+0.04, +1.30]` | `3.825e-02` | ***** | **ns** | **ns** |

## 4. Gate R56-B3 Fine-Grid LOTO & Cross-Modality `c_q` CV (`r56_cq_fine_cv.csv`)

| Bound Family | CV Scheme | Fold | Held-Out Track(s) | Selected `c_q` | Held-Out Fails (4 Quant Prec / Q7) |
| :--- | :---: | :---: | :--- | :---: | :---: |
| `QA-OAS_single_fine` | `LOTO_10fold` | `fold_01` | `audio_kws_zero_W8_cil` | **`1.5`** | `0/48` / `0/12` |
| `QA-OAS_single_fine` | `LOTO_10fold` | `fold_02` | `audio_kws_zero_W8_si_blurry` | **`1.5`** | `0/48` / `0/12` |
| `QA-OAS_single_fine` | `LOTO_10fold` | `fold_03` | `vision_dscnn_zero_W4_cil` | **`1.5`** | `0/120` / `0/30` |
| `QA-OAS_single_fine` | `LOTO_10fold` | `fold_04` | `vision_dscnn_zero_W4_si_blurry` | **`1.5`** | `0/120` / `0/30` |
| `QA-OAS_single_fine` | `LOTO_10fold` | `fold_05` | `vision_dscnn_zero_W8_cil` | **`1.5`** | `0/120` / `0/30` |
| `QA-OAS_single_fine` | `LOTO_10fold` | `fold_06` | `vision_dscnn_zero_W8_si_blurry` | **`1.5`** | `0/120` / `0/30` |
| `QA-OAS_single_fine` | `LOTO_10fold` | `fold_07` | `vision_mv2_50ov_W4_cil` | **`1.5`** | `0/120` / `0/30` |
| `QA-OAS_single_fine` | `LOTO_10fold` | `fold_08` | `vision_mv2_50ov_W4_si_blurry` | **`1.5`** | `0/120` / `0/30` |
| `QA-OAS_single_fine` | `LOTO_10fold` | `fold_09` | `vision_mv2_50ov_W8_cil` | **`1.5`** | `0/120` / `0/30` |
| `QA-OAS_single_fine` | `LOTO_10fold` | `fold_10` | `vision_mv2_50ov_W8_si_blurry` | **`1.5`** | `0/120` / `0/30` |
| `QA-OAS_single_fine` | `CrossModality_2fold` | `vision_to_audio` | `all_audio_2tracks` | **`1.5`** | `0/96` / `0/24` |
| `QA-OAS_single_fine` | `CrossModality_2fold` | `audio_to_vision` | `all_vision_8tracks` | **`1.25`** | `3/960` / `3/240` |
| `QA-OAS_cum_fine` | `LOTO_10fold` | `fold_01` | `audio_kws_zero_W8_cil` | **`1.0`** | `0/48` / `0/12` |
| `QA-OAS_cum_fine` | `LOTO_10fold` | `fold_02` | `audio_kws_zero_W8_si_blurry` | **`1.0`** | `0/48` / `0/12` |
| `QA-OAS_cum_fine` | `LOTO_10fold` | `fold_03` | `vision_dscnn_zero_W4_cil` | **`1.0`** | `0/120` / `0/30` |
| `QA-OAS_cum_fine` | `LOTO_10fold` | `fold_04` | `vision_dscnn_zero_W4_si_blurry` | **`1.0`** | `0/120` / `0/30` |
| `QA-OAS_cum_fine` | `LOTO_10fold` | `fold_05` | `vision_dscnn_zero_W8_cil` | **`1.0`** | `0/120` / `0/30` |
| `QA-OAS_cum_fine` | `LOTO_10fold` | `fold_06` | `vision_dscnn_zero_W8_si_blurry` | **`1.0`** | `0/120` / `0/30` |
| `QA-OAS_cum_fine` | `LOTO_10fold` | `fold_07` | `vision_mv2_50ov_W4_cil` | **`1.0`** | `0/120` / `0/30` |
| `QA-OAS_cum_fine` | `LOTO_10fold` | `fold_08` | `vision_mv2_50ov_W4_si_blurry` | **`1.0`** | `0/120` / `0/30` |
| `QA-OAS_cum_fine` | `LOTO_10fold` | `fold_09` | `vision_mv2_50ov_W8_cil` | **`1.0`** | `0/120` / `0/30` |
| `QA-OAS_cum_fine` | `LOTO_10fold` | `fold_10` | `vision_mv2_50ov_W8_si_blurry` | **`1.0`** | `0/120` / `0/30` |
| `QA-OAS_cum_fine` | `CrossModality_2fold` | `vision_to_audio` | `all_audio_2tracks` | **`0.75`** | `5/96` / `5/24` |
| `QA-OAS_cum_fine` | `CrossModality_2fold` | `audio_to_vision` | `all_vision_8tracks` | **`1.0`** | `0/960` / `0/240` |

## 5. Gate R56-B1 Leak-Free Base-CV-Tuned Deep SLDA vs Zero-Tuning QA-OAS (`r56_slda_base_cv_summary.csv`)

| Scenario | Prec (S/C) | Base-CV Selected `ε` | Default `1e-4` | Base-CV SLDA (Fails) | Wigner-only `c_q=2` | QA-OAS `c_q=2` | QA-OAS-Cum `c_q'=1.25` | Q15-CV `ε` on Q7 (Fails) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `vision_mv2_50ov` | `q15/q7` | `1e-04, 2e-05, 3e-04` | `50.49%` | `50.45%` (`0/30`) | `50.68%` | `50.68%` | `50.67%` | `50.24%` (`12/30`) |
| `vision_mv2_50ov` | `q15/q15` | `1e-03, 1e-04, 2e-05` | `50.44%` | `50.24%` (`0/30`) | `50.69%` | `50.73%` | `50.74%` | — |
| `vision_mv2_50ov` | `q7_global/q7` | `1e-04, 3e-04` | `48.21%` | `50.15%` (`2/30`) | `50.19%` | `50.19%` | `50.16%` | — |
| `vision_dscnn_zero` | `q15/q7` | `2e-05, 5e-06` | `34.12%` | `35.59%` (`0/30`) | `35.92%` | `35.89%` | `35.89%` | `31.23%` (`30/30`) |
| `vision_dscnn_zero` | `q15/q15` | `1e-06, 5e-06` | `34.15%` | `36.62%` (`0/30`) | `36.76%` | `36.77%` | `36.73%` | — |
| `vision_dscnn_zero` | `q7_global/q7` | `3e-04` | `32.58%` | `32.58%` (`0/30`) | `32.57%` | `32.56%` | `32.17%` | — |
| `audio_kws_zero` | `q15/q7` | `1e-06, 5e-06` | `72.51%` | `76.17%` (`0/12`) | `76.32%` | `76.25%` | `76.28%` | `68.68%` (`12/12`) |
| `audio_kws_zero` | `q15/q15` | `1e-06` | `72.75%` | `76.62%` (`0/12`) | `76.65%` | `76.64%` | `76.67%` | — |
| `audio_kws_zero` | `q7_global/q7` | `3e-04` | `70.80%` | `70.80%` (`0/12`) | `70.38%` | `70.38%` | `70.62%` | — |

## 6. Dual-Backbone Multi-Seed Robustness — Matched Q15/Q15 Deltas (15 Independent Backbones)

| Architecture | Scenario | Protocol | TinyACL Q15/Q15 | Deep SLDA Q15/Q15 | FeCAM-Sh. Q15/Q15 | Base-CV Q15/Q15 | Δ vs SLDA | Δ vs FeCAM | Wins vs SLDA |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Tiny-DSCNN` | `dscnn_zero` | `cil` | `36.29±0.41%` | `33.73±0.36%` | `30.62±0.50%` | — | `+2.56 pp` | `+5.67 pp` | `3/3` |
| `Tiny-DSCNN` | `dscnn_zero` | `si_blurry` | `36.26±0.40%` | `33.73±0.37%` | `30.62±0.50%` | — | `+2.53 pp` | `+5.64 pp` | `3/3` |
| `Tiny-DSCNN` | `dscnn_50ov_std_b50inc50` | `std_b50_inc50` | `43.26±0.51%` | `43.05±0.33%` | `42.64±0.10%` | — | `+0.21 pp` | `+0.62 pp` | `3/3` |
| `Tiny-DSCNN` | `kws_all35` | `cil` | `77.56±0.77%` | `75.16±0.43%` | `73.43±0.16%` | — | `+2.40 pp` | `+4.13 pp` | `3/3` |
| `Tiny-DSCNN` | `kws_all35` | `si_blurry` | `72.87±0.76%` | `68.95±0.37%` | `66.85±0.18%` | — | `+3.92 pp` | `+6.02 pp` | `3/3` |
| `Tiny-DSCNN` | `kws_zero20` | `cil` | `75.69±0.87%` | `72.34±0.48%` | `68.90±0.48%` | — | `+3.35 pp` | `+6.79 pp` | `3/3` |
| `Tiny-DSCNN` | `kws_zero20` | `si_blurry` | `74.69±0.72%` | `71.32±0.63%` | `68.02±0.24%` | — | `+3.37 pp` | `+6.67 pp` | `3/3` |
| `MV2-Tiny` | `mv2_zero` | `cil` | `19.51±0.39%` | `18.55±0.39%` | `17.41±0.32%` | `19.54±0.49%` | `+0.96 pp` | `+2.10 pp` | `3/3` |
| `MV2-Tiny` | `mv2_zero` | `si_blurry` | `19.50±0.39%` | `18.56±0.40%` | `17.41±0.32%` | `19.61±0.40%` | `+0.94 pp` | `+2.09 pp` | `3/3` |
| `MV2-Tiny` | `mv2_50ov` | `cil` | `50.62±0.20%` | `50.41±0.07%` | `50.52±0.28%` | `49.47±0.21%` | `+0.21 pp` | `+0.10 pp` | `3/3` |
| `MV2-Tiny` | `mv2_50ov` | `si_blurry` | `50.64±0.20%` | `50.40±0.06%` | `50.52±0.27%` | `50.25±0.09%` | `+0.24 pp` | `+0.12 pp` | `3/3` |
| `MV2-Tiny` | `mv2_50ov_std_b50inc50` | `std_b50_inc50` | `40.10±0.14%` | `39.18±0.26%` | `39.49±0.41%` | `35.50±0.17%` | `+0.92 pp` | `+0.61 pp` | `3/3` |

## 7. Phase P3 + Gate R56-C / R3-C Physical STM32F412ZG (256 KB SRAM1) + INA219 Silicon Validation (`docs/board_f412_results.md`)

| Suite / Stage (`STM32F412ZGT6 @ 100 MHz`, ALL LEDs OFF, `INA219` DWT-Calibrated) | Config | Static RAM (incl. 8 KB stack) | DWT Latency | `E_tot ± U95` (`E_dyn` vs WFI) | Silicon Scope & Verification |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Stage 1: Head-Only (`MV2-Tiny`) | `D=179 Q15/Q7` | `124.15 KB` (`+131.85 KB` free) | `batch48`: `2.90 ms/s`, `XIP`: `0.776 ms`, `commit`: `1.88 s` | `205±3 µJ/s` / `81.4±2.1 µJ` / `99.0±2.1 mJ` | G7a `8.17e-6`; VCP `E8-Val` `66.71/45.50%`, cold-boot PASS |
| Stage 1: Head-Only (`Tiny-DSCNN`, $n=3$ repeats) | `D=192 Q15/Q15` | `158.50 KB` (`+97.50 KB` free) | `batch48`: `3.45 ms/s`, `XIP`: `0.831 ms`, `commit`: `3.04 s` | `251±4 µJ/s` / `96.5±1.3 µJ` / `182±4 mJ` | Run CV `0.07–0.20%`; Full 8 KB stack `2,384 B / 8,192 B` |
| **Gate R3-C: Half-SRAM `<128 KB SRAM` + Single-Sector** | **`D=192 Q7/Q7`** | **`121.65 KB` (`<128 KB` SRAM; Flash `758.6 KB`)** | `batch48`: `3.32 ms/s`, `XIP`: `0.757 ms`, **`commit`: `1.83 s`** | `249±3 µJ/s` / `82.2±1.1 µJ` / **`95.9±2.1 mJ` (-47%)** | **200-mb obs. max**: `QA-OAS-Cum` **`0/20` ret (281.8 ms)** vs `OAS-only` **`20/20` (87 ret, 341.5 ms)**; 8 KB stack `2,336 B` |
| **Gate R56-C4: Dense Deep SLDA Baseline ($n=3$)** | `D=192 Q15/Q15` | `194.20 KB` (**naive dense `L`: OOM `+10,064 B`**) | `samp`: `21.7 ms`, `batch48`: `3.22 ms/s`, `cons`: `345 ms` *(no OAS)* | `1.53±0.03 mJ` / `222±3 µJ/s` / `23.9±0.3 mJ` | `+35.7 KB` vs Q15/Q15 (`+72.6 KB` vs Q7/Q7); Run CV `0.09–0.50%` |
| Stage 2 W2–W5 ($n=3$ cold-reset repeats) | `D=192 Q15/Q15` | **`158.50 KB` (+0 B `.bss` Overlay)** | `BB`: `294.7 ms`, `E2E`: `295.5 ms`, `W5`: `17.46 s` | `22.15±0.33 mJ` / `22.18±0.33 mJ` / **`1.26±0.02 J`** | Run CV `0.15–0.31%`; `build_d192_q15` `.su` app frames `≤1,736 B`; 8 KB stack `2,384 B` |
| **Gate R56-C1a: On-Board KWS Registration (Route B, low-data)** | `D=192 Q15/Q15` | **`158.50 KB` (+0 B `.bss`)** | `17.16–17.34 s` / word (`294.5+0.36 ms` infer) | — | Single-run low-data (`32–48`/word): Base-15 (`96.0%→95.0%`) + `yes/stop/left` (`85.33%`), All **`90.86%`** (`N=1,050`, **`100.00%` match vs same-protocol PT**), 0 ret |
| **Gate R56-C1b: On-Board KWS Zero-20 (Route B, low-data)** | `D=192 Q15/Q15` | **`158.50 KB` (+0 B `.bss`)** | `2.76–2.82 s` commit (`294.5+0.40 ms` infer) | — | Single-run low-data (`32`/word, `640` raw), Cold-Boot Held-Out (`N=1,000`): **`AIA 67.19%` / `Last 66.10%`** (`same-protocol PT 66.10%`, `99.70%` match), 0 ret |
