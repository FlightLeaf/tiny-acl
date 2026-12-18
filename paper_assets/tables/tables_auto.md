# Auto-Generated Round 3 SSOT Markdown Tables

> Generated automatically by `scripts/generate_paper_assets.py` from `results_summary/`.
> **Dual-Track SRAM Transparency (R2-B1 + R3-A3)**: reports BOTH **Actual Code Layout** (`baselines.py` / C99 `sizeof`) and **Packed Lower-Bound** across all 4 task shapes including `KWS Zero-20 (D=192, K=20)` (`127.8 KB` Q15/Q7). All rows assume Flash-XIP `W` uniformly and `Peak = State + max(Arena, Workspace) + 8 KB Stack + 5 KB HAL`.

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
| **TinyACL v3.0 (Q7/Q7, <128 KB)** | **Packed Lower-Tri Q7 + Q7 C** | 34.4 / **112.4** | 38.0 / **125.7** | 25.1 / **112.7** | 22.1 / **109.7** |
| **TinyACL v3.0 (Q15/Q7)** | **Packed Lower-Tri Q15 + Q7 C** | 50.1 / **128.2** | 56.1 / **143.8** | 43.2 / **130.8** | 40.2 / **127.8** |
| **TinyACL v3.0 (Q15/Q15)** | **Packed Lower-Tri Q15 + Q15 C** | 67.6 / **145.6** | 74.9 / **162.5** | 49.7 / **137.4** | 43.9 / **131.6** |
| TinyACL FP32 Reference | Packed Lower-Tri FP32 + FP32 C | 134.0 / **212.1** | 148.6 / **236.2** | 99.0 / **186.7** | 87.6 / **175.2** |

## 2. Gate C Exact OAS Ablation (`p1_1_oas_ablation_summary.csv` — W8 CIL 3 Tracks = 72 Solves/Prec; Full 10 Tracks = 264/Prec, 1,320 Total)

| Shrinkage Rule (Online Welford Cov.) | Prec. | Vision 50%-Ov. (MV2, 30t) | Vision Zero-Ov. (DSCNN, 30t) | Audio Zero-Ov. (KWS, 12t) | 3-Track Fails |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Naive Fixed (`2e-5`) | `Q15` | `50.76±0.01%` (0/30, 0 ret) | `35.38±0.06%` (0/30, 0 ret) | `75.24±0.03%` (0/12, 0 ret) | `0/72` |
| Fixed-Shrinkage SLDA (`1e-4`, online cov) | `Q15` | `50.49±0.01%` (0/30, 0 ret) | `34.12±0.01%` (0/30, 0 ret) | `72.50±0.02%` (0/12, 0 ret) | `0/72` |
| **OAS-only (`c_q=0`)** | `Q15` | `50.69±0.01%` (0/30, 0 ret) | `35.96±0.06%` (0/30, 0 ret) | `76.44±0.10%` (0/12, 0 ret) | `0/72` |
| **Wigner-only (`c_q=2.0`, no OAS)** | `Q15` | `50.68±0.02%` (0/30, 0 ret) | `35.92±0.03%` (0/30, 0 ret) | `76.32±0.02%` (0/12, 0 ret) | `0/72` |
| QA-OAS (`c_q=1.0`) | `Q15` | `50.68±0.01%` (0/30, 0 ret) | `35.94±0.05%` (0/30, 0 ret) | `76.39±0.01%` (0/12, 0 ret) | `0/72` |
| QA-OAS (`c_q=1.5`) | `Q15` | `50.68±0.01%` (0/30, 0 ret) | `35.92±0.05%` (0/30, 0 ret) | `76.30±0.03%` (0/12, 0 ret) | `0/72` |
| **QA-OAS (`c_q=2.0`, Min Safe)** | `Q15` | `50.68±0.00%` (0/30, 0 ret) | `35.90±0.03%` (0/30, 0 ret) | `76.25±0.01%` (0/12, 0 ret) | `0/72` |
| QA-OAS (`c_q=4.0`) | `Q15` | `50.68±0.02%` (0/30, 0 ret) | `35.91±0.03%` (0/30, 0 ret) | `76.25±0.04%` (0/12, 0 ret) | `0/72` |
| Naive Fixed (`2e-5`) | `Q10` | `50.60±0.07%` (0/30, 0 ret) | `34.60±0.11%` (20/30, 27 ret) | `73.68±0.25%` (11/12, 14 ret) | `31/72` |
| Fixed-Shrinkage SLDA (`1e-4`, online cov) | `Q10` | `50.55±0.12%` (0/30, 0 ret) | `34.10±0.06%` (0/30, 0 ret) | `72.61±0.13%` (0/12, 0 ret) | `0/72` |
| **OAS-only (`c_q=0`)** | `Q10` | `50.55±0.16%` (0/30, 0 ret) | `34.11±0.60%` (30/30, 60 ret) | `74.33±0.25%` (12/12, 24 ret) | `42/72` |
| **Wigner-only (`c_q=2.0`, no OAS)** | `Q10` | `50.59±0.07%` (0/30, 0 ret) | `34.43±0.10%` (0/30, 0 ret) | `72.88±0.09%` (0/12, 0 ret) | `0/72` |
| QA-OAS (`c_q=1.0`) | `Q10` | `50.66±0.03%` (0/30, 0 ret) | `32.70±1.94%` (0/30, 0 ret) | `74.29±0.24%` (0/12, 0 ret) | `0/72` |
| QA-OAS (`c_q=1.5`) | `Q10` | `50.59±0.07%` (0/30, 0 ret) | `34.63±0.18%` (0/30, 0 ret) | `73.57±0.29%` (0/12, 0 ret) | `0/72` |
| **QA-OAS (`c_q=2.0`, Min Safe)** | `Q10` | `50.59±0.05%` (0/30, 0 ret) | `34.43±0.08%` (0/30, 0 ret) | `72.87±0.11%` (0/12, 0 ret) | `0/72` |
| QA-OAS (`c_q=4.0`) | `Q10` | `50.42±0.08%` (0/30, 0 ret) | `33.48±0.07%` (0/30, 0 ret) | `71.67±0.13%` (0/12, 0 ret) | `0/72` |
| Naive Fixed (`2e-5`) | `Q7` | `50.20±0.22%` (29/30, 76 ret) | `31.21±0.03%` (30/30, 96 ret) | `68.61±0.10%` (12/12, 39 ret) | `71/72` |
| Fixed-Shrinkage SLDA (`1e-4`, online cov) | `Q7` | `48.21±3.46%` (6/30, 6 ret) | `32.58±0.16%` (30/30, 49 ret) | `70.77±0.12%` (12/12, 22 ret) | `48/72` |
| **OAS-only (`c_q=0`)** | `Q7` | `50.10±0.29%` (30/30, 82 ret) | `31.27±0.03%` (30/30, 103 ret) | `68.68±0.06%` (12/12, 43 ret) | `72/72` |
| **Wigner-only (`c_q=2.0`, no OAS)** | `Q7` | `50.19±0.03%` (0/30, 0 ret) | `32.57±0.17%` (0/30, 0 ret) | `70.38±0.11%` (0/12, 0 ret) | `0/72` |
| QA-OAS (`c_q=1.0`) | `Q7` | `50.04±0.26%` (0/30, 0 ret) | `33.09±0.16%` (16/30, 16 ret) | `71.21±0.07%` (3/12, 3 ret) | `19/72` |
| QA-OAS (`c_q=1.5`) | `Q7` | `50.20±0.13%` (0/30, 0 ret) | `33.09±0.14%` (0/30, 0 ret) | `71.24±0.08%` (0/12, 0 ret) | `0/72` |
| **QA-OAS (`c_q=2.0`, Min Safe)** | `Q7` | `50.19±0.04%` (0/30, 0 ret) | `32.56±0.17%` (0/30, 0 ret) | `70.38±0.11%` (0/12, 0 ret) | `0/72` |
| QA-OAS (`c_q=4.0`) | `Q7` | `49.90±0.04%` (0/30, 0 ret) | `31.36±0.04%` (0/30, 0 ret) | `68.51±0.03%` (0/12, 0 ret) | `0/72` |

## 3. Round 3/4 Paired Statistical Significance (`r3_paired_significance.csv` — Exact McNemar + 10k Bootstrap 95% CI + Holm-Bonferroni FWER=0.05)

| Scenario | Protocol | Basis | Method A vs Method B | Δ (pp) | 95% Bootstrap CI | McNemar $p$ | Raw Sig | Holm-112 | Holm-28 (Q15/Q15) |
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
| `mv2_50ov_std_b50inc50` | `std_b50_inc50` | `same_prec_Q15Q7` | `TinyACL_v3_QA-OAS_Q15Q7` vs `DeepSLDA_Plastic_Q15Q7` | `+1.06` | `[+0.56, +1.58]` | `5.003e-05` | ******* | **Sig** | **—** |
| `mv2_50ov_std_b50inc50` | `std_b50_inc50` | `same_prec_Q15Q7` | `TinyACL_v3_QA-OAS_Q15Q7` vs `FeCAM_Shared_Q15Q7` | `+0.58` | `[-0.34, +1.52]` | `2.470e-01` | **ns** | **ns** | **—** |
| `mv2_50ov_std_b50inc50` | `std_b50_inc50` | `same_prec_Q15Q15` | `TinyACL_v3_QA-OAS_Q15Q15` vs `DeepSLDA_Plastic_Q15Q15` | `+1.20` | `[+0.68, +1.72]` | `6.323e-06` | ******* | **Sig** | **Sig** |
| `mv2_50ov_std_b50inc50` | `std_b50_inc50` | `same_prec_Q15Q15` | `TinyACL_v3_QA-OAS_Q15Q15` vs `FeCAM_Shared_Q15Q15` | `+0.48` | `[-0.44, +1.40]` | `3.371e-01` | **ns** | **ns** | **ns** |
| `mv2_50ov_std_b50inc50` | `std_b50_inc50` | `iso_sram` | `TinyACL_v3_QA-OAS_Q15Q15` vs `DeepSLDA_Plastic_Q15Q7` | `+1.10` | `[+0.58, +1.64]` | `5.285e-05` | ******* | **Sig** | **—** |
| `mv2_50ov_std_b50inc50` | `std_b50_inc50` | `iso_sram` | `TinyACL_v3_QA-OAS_Q15Q15` vs `FeCAM_Shared_Q15Q7` | `+0.62` | `[-0.32, +1.56]` | `2.117e-01` | **ns** | **ns** | **—** |
| `dscnn_50ov_std_b50inc50` | `std_b50_inc50` | `same_prec_Q15Q7` | `TinyACL_v3_QA-OAS_Q15Q7` vs `DeepSLDA_Plastic_Q15Q7` | `+0.52` | `[+0.08, +0.98]` | `2.674e-02` | ***** | **ns** | **—** |
| `dscnn_50ov_std_b50inc50` | `std_b50_inc50` | `same_prec_Q15Q7` | `TinyACL_v3_QA-OAS_Q15Q7` vs `FeCAM_Shared_Q15Q7` | `+1.12` | `[+0.20, +2.06]` | `2.300e-02` | ***** | **ns** | **—** |
| `dscnn_50ov_std_b50inc50` | `std_b50_inc50` | `same_prec_Q15Q15` | `TinyACL_v3_QA-OAS_Q15Q15` vs `DeepSLDA_Plastic_Q15Q15` | `+0.46` | `[+0.06, +0.88]` | `3.802e-02` | ***** | **ns** | **ns** |
| `dscnn_50ov_std_b50inc50` | `std_b50_inc50` | `same_prec_Q15Q15` | `TinyACL_v3_QA-OAS_Q15Q15` vs `FeCAM_Shared_Q15Q15` | `+1.18` | `[+0.24, +2.12]` | `1.716e-02` | ***** | **ns** | **ns** |
| `dscnn_50ov_std_b50inc50` | `std_b50_inc50` | `iso_sram` | `TinyACL_v3_QA-OAS_Q15Q15` vs `DeepSLDA_Plastic_Q15Q7` | `+0.46` | `[+0.00, +0.94]` | `6.354e-02` | **ns** | **ns** | **—** |
| `dscnn_50ov_std_b50inc50` | `std_b50_inc50` | `iso_sram` | `TinyACL_v3_QA-OAS_Q15Q15` vs `FeCAM_Shared_Q15Q7` | `+1.06` | `[+0.12, +2.00]` | `3.264e-02` | ***** | **ns** | **—** |

## 4. Round 3 10-Fold LOTO & 2-Fold Cross-Modality `c_q` CV (`r3_cq_loto_cv.csv`)

| CV Scheme | Fold | Held-Out Track(s) | Train Fails (`c_q=1.0 / 2.0`) | Selected `c_q` | Held-Out Fails (5 Prec / Q7) |
| :--- | :---: | :--- | :---: | :---: | :---: |
| `LOTO_10fold` | `fold_01` | `audio_kws_zero_W8_cil` | `58 / 0` | **`2.0`** | `0/60` / `0/12` |
| `LOTO_10fold` | `fold_02` | `audio_kws_zero_W8_si_blurry` | `58 / 0` | **`2.0`** | `0/60` / `0/12` |
| `LOTO_10fold` | `fold_03` | `vision_dscnn_zero_W4_cil` | `43 / 0` | **`2.0`** | `0/150` / `0/30` |
| `LOTO_10fold` | `fold_04` | `vision_dscnn_zero_W4_si_blurry` | `53 / 0` | **`2.0`** | `0/150` / `0/30` |
| `LOTO_10fold` | `fold_05` | `vision_dscnn_zero_W8_cil` | `45 / 0` | **`2.0`** | `0/150` / `0/30` |
| `LOTO_10fold` | `fold_06` | `vision_dscnn_zero_W8_si_blurry` | `48 / 0` | **`2.0`** | `0/150` / `0/30` |
| `LOTO_10fold` | `fold_07` | `vision_mv2_50ov_W4_cil` | `61 / 0` | **`2.0`** | `0/150` / `0/30` |
| `LOTO_10fold` | `fold_08` | `vision_mv2_50ov_W4_si_blurry` | `61 / 0` | **`2.0`** | `0/150` / `0/30` |
| `LOTO_10fold` | `fold_09` | `vision_mv2_50ov_W8_cil` | `61 / 0` | **`2.0`** | `0/150` / `0/30` |
| `LOTO_10fold` | `fold_10` | `vision_mv2_50ov_W8_si_blurry` | `61 / 0` | **`2.0`** | `0/150` / `0/30` |
| `CrossModality_2fold` | `vision_to_audio` | `all_audio_2tracks` | `55 / 0` | **`2.0`** | `0/120` / `0/24` |
| `CrossModality_2fold` | `audio_to_vision` | `all_vision_8tracks` | `6 / 0` | **`2.0`** | `0/1200` / `0/240` |

## 5. Round 3 Fixed-Shrinkage 7-Point Sweep vs QA-OAS (`r3_fixed_shrink_sweep_summary.csv`)

| Scenario | Prec. | Rule | Last Acc ± std (%) | Init Fails (Retries) |
| :--- | :---: | :--- | :---: | :---: |
| `vision_mv2_50ov` | `q15` | `Fixed_2e-05` | `50.76±0.01%` | `0/30` (0 ret) |
| `vision_mv2_50ov` | `q15` | `Fixed_1e-04` | `50.49±0.01%` | `0/30` (0 ret) |
| `vision_mv2_50ov` | `q15` | `Fixed_3e-04` | `50.12±0.01%` | `0/30` (0 ret) |
| `vision_mv2_50ov` | `q15` | `Fixed_1e-03` | `49.66±0.00%` | `0/30` (0 ret) |
| `vision_mv2_50ov` | `q15` | `Fixed_3e-03` | `49.49±0.00%` | `0/30` (0 ret) |
| `vision_mv2_50ov` | `q15` | `Fixed_1e-02` | `49.21±0.00%` | `0/30` (0 ret) |
| `vision_mv2_50ov` | `q15` | `Fixed_3e-02` | `48.88±0.01%` | `0/30` (0 ret) |
| `vision_mv2_50ov` | `q15` | `QA-OAS_cq2.0` | `50.68±0.00%` | `0/30` (0 ret) |
| `vision_mv2_50ov` | `q10` | `Fixed_2e-05` | `50.58±0.06%` | `0/30` (0 ret) |
| `vision_mv2_50ov` | `q10` | `Fixed_1e-04` | `50.55±0.12%` | `0/30` (0 ret) |
| `vision_mv2_50ov` | `q10` | `Fixed_3e-04` | `50.20±0.04%` | `0/30` (0 ret) |
| `vision_mv2_50ov` | `q10` | `Fixed_1e-03` | `49.67±0.02%` | `0/30` (0 ret) |
| `vision_mv2_50ov` | `q10` | `Fixed_3e-03` | `49.49±0.03%` | `0/30` (0 ret) |
| `vision_mv2_50ov` | `q10` | `Fixed_1e-02` | `49.21±0.00%` | `0/30` (0 ret) |
| `vision_mv2_50ov` | `q10` | `Fixed_3e-02` | `48.88±0.01%` | `0/30` (0 ret) |
| `vision_mv2_50ov` | `q10` | `QA-OAS_cq2.0` | `50.59±0.05%` | `0/30` (0 ret) |
| `vision_mv2_50ov` | `q7_global` | `Fixed_2e-05` | `50.20±0.22%` | `29/30` (76 ret) |
| `vision_mv2_50ov` | `q7_global` | `Fixed_1e-04` | `48.21±3.46%` | `6/30` (6 ret) |
| `vision_mv2_50ov` | `q7_global` | `Fixed_3e-04` | `50.17±0.03%` | `0/30` (0 ret) |
| `vision_mv2_50ov` | `q7_global` | `Fixed_1e-03` | `49.63±0.06%` | `0/30` (0 ret) |
| `vision_mv2_50ov` | `q7_global` | `Fixed_3e-03` | `49.50±0.03%` | `0/30` (0 ret) |
| `vision_mv2_50ov` | `q7_global` | `Fixed_1e-02` | `49.24±0.02%` | `0/30` (0 ret) |
| `vision_mv2_50ov` | `q7_global` | `Fixed_3e-02` | `48.87±0.02%` | `0/30` (0 ret) |
| `vision_mv2_50ov` | `q7_global` | `QA-OAS_cq2.0` | `50.19±0.04%` | `0/30` (0 ret) |
| `vision_dscnn_zero` | `q15` | `Fixed_2e-05` | `35.39±0.06%` | `0/30` (0 ret) |
| `vision_dscnn_zero` | `q15` | `Fixed_1e-04` | `34.12±0.01%` | `0/30` (0 ret) |
| `vision_dscnn_zero` | `q15` | `Fixed_3e-04` | `32.31±0.01%` | `0/30` (0 ret) |
| `vision_dscnn_zero` | `q15` | `Fixed_1e-03` | `30.35±0.00%` | `0/30` (0 ret) |
| `vision_dscnn_zero` | `q15` | `Fixed_3e-03` | `28.05±0.00%` | `0/30` (0 ret) |
| `vision_dscnn_zero` | `q15` | `Fixed_1e-02` | `25.05±0.00%` | `0/30` (0 ret) |
| `vision_dscnn_zero` | `q15` | `Fixed_3e-02` | `22.95±0.00%` | `0/30` (0 ret) |
| `vision_dscnn_zero` | `q15` | `QA-OAS_cq2.0` | `35.90±0.03%` | `0/30` (0 ret) |
| `vision_dscnn_zero` | `q10` | `Fixed_2e-05` | `34.60±0.11%` | `20/30` (27 ret) |
| `vision_dscnn_zero` | `q10` | `Fixed_1e-04` | `34.10±0.06%` | `0/30` (0 ret) |
| `vision_dscnn_zero` | `q10` | `Fixed_3e-04` | `32.40±0.09%` | `0/30` (0 ret) |
| `vision_dscnn_zero` | `q10` | `Fixed_1e-03` | `30.40±0.02%` | `0/30` (0 ret) |
| `vision_dscnn_zero` | `q10` | `Fixed_3e-03` | `28.06±0.01%` | `0/30` (0 ret) |
| `vision_dscnn_zero` | `q10` | `Fixed_1e-02` | `25.05±0.01%` | `0/30` (0 ret) |
| `vision_dscnn_zero` | `q10` | `Fixed_3e-02` | `22.95±0.00%` | `0/30` (0 ret) |
| `vision_dscnn_zero` | `q10` | `QA-OAS_cq2.0` | `34.43±0.08%` | `0/30` (0 ret) |
| `vision_dscnn_zero` | `q7_global` | `Fixed_2e-05` | `31.21±0.03%` | `30/30` (96 ret) |
| `vision_dscnn_zero` | `q7_global` | `Fixed_1e-04` | `32.58±0.16%` | `30/30` (49 ret) |
| `vision_dscnn_zero` | `q7_global` | `Fixed_3e-04` | `32.58±0.16%` | `0/30` (0 ret) |
| `vision_dscnn_zero` | `q7_global` | `Fixed_1e-03` | `30.37±0.06%` | `0/30` (0 ret) |
| `vision_dscnn_zero` | `q7_global` | `Fixed_3e-03` | `28.11±0.03%` | `0/30` (0 ret) |
| `vision_dscnn_zero` | `q7_global` | `Fixed_1e-02` | `25.06±0.03%` | `0/30` (0 ret) |
| `vision_dscnn_zero` | `q7_global` | `Fixed_3e-02` | `22.97±0.03%` | `0/30` (0 ret) |
| `vision_dscnn_zero` | `q7_global` | `QA-OAS_cq2.0` | `32.56±0.17%` | `0/30` (0 ret) |
| `audio_kws_zero` | `q15` | `Fixed_2e-05` | `75.25±0.06%` | `0/12` (0 ret) |
| `audio_kws_zero` | `q15` | `Fixed_1e-04` | `72.51±0.03%` | `0/12` (0 ret) |
| `audio_kws_zero` | `q15` | `Fixed_3e-04` | `70.45±0.03%` | `0/12` (0 ret) |
| `audio_kws_zero` | `q15` | `Fixed_1e-03` | `67.44±0.04%` | `0/12` (0 ret) |
| `audio_kws_zero` | `q15` | `Fixed_3e-03` | `65.22±0.07%` | `0/12` (0 ret) |
| `audio_kws_zero` | `q15` | `Fixed_1e-02` | `63.34±0.09%` | `0/12` (0 ret) |
| `audio_kws_zero` | `q15` | `Fixed_3e-02` | `62.12±0.07%` | `0/12` (0 ret) |
| `audio_kws_zero` | `q15` | `QA-OAS_cq2.0` | `76.25±0.01%` | `0/12` (0 ret) |
| `audio_kws_zero` | `q10` | `Fixed_2e-05` | `73.68±0.25%` | `11/12` (14 ret) |
| `audio_kws_zero` | `q10` | `Fixed_1e-04` | `72.61±0.13%` | `0/12` (0 ret) |
| `audio_kws_zero` | `q10` | `Fixed_3e-04` | `70.50±0.06%` | `0/12` (0 ret) |
| `audio_kws_zero` | `q10` | `Fixed_1e-03` | `67.51±0.04%` | `0/12` (0 ret) |
| `audio_kws_zero` | `q10` | `Fixed_3e-03` | `65.23±0.06%` | `0/12` (0 ret) |
| `audio_kws_zero` | `q10` | `Fixed_1e-02` | `63.30±0.09%` | `0/12` (0 ret) |
| `audio_kws_zero` | `q10` | `Fixed_3e-02` | `62.12±0.07%` | `0/12` (0 ret) |
| `audio_kws_zero` | `q10` | `QA-OAS_cq2.0` | `72.87±0.11%` | `0/12` (0 ret) |
| `audio_kws_zero` | `q7_global` | `Fixed_2e-05` | `68.62±0.09%` | `12/12` (39 ret) |
| `audio_kws_zero` | `q7_global` | `Fixed_1e-04` | `70.80±0.10%` | `12/12` (22 ret) |
| `audio_kws_zero` | `q7_global` | `Fixed_3e-04` | `70.80±0.10%` | `0/12` (0 ret) |
| `audio_kws_zero` | `q7_global` | `Fixed_1e-03` | `67.54±0.10%` | `0/12` (0 ret) |
| `audio_kws_zero` | `q7_global` | `Fixed_3e-03` | `65.24±0.08%` | `0/12` (0 ret) |
| `audio_kws_zero` | `q7_global` | `Fixed_1e-02` | `63.32±0.06%` | `0/12` (0 ret) |
| `audio_kws_zero` | `q7_global` | `Fixed_3e-02` | `62.12±0.08%` | `0/12` (0 ret) |
| `audio_kws_zero` | `q7_global` | `QA-OAS_cq2.0` | `70.38±0.11%` | `0/12` (0 ret) |

## 6. Round 3 Multi-Backbone-Seed Robustness (`r3_multiseed_backbone_summary.csv` — 3 Independent Training Seeds: 42/101/202)

| Scenario | Protocol | Method | Last Acc ± std (%) | Δ vs SLDA Q15/Q7 (min, wins) | Δ vs FeCAM Q15/Q7 (wins) |
| :--- | :---: | :--- | :---: | :---: | :---: |
| `dscnn_zero` | `cil` | `O-FSCIL_Proto_INT8` | `20.56±0.18%` | `-13.23` (min `-13.38`, 0/3) | `-10.00` (0/3) |
| `dscnn_zero` | `cil` | `DeepSLDA_Plastic_Q15Q7` | `33.79±0.29%` | `+0.00` (min `+0.00`, 0/3) | `+3.23` (3/3) |
| `dscnn_zero` | `cil` | `DeepSLDA_Plastic_Q15Q15` | `33.73±0.36%` | `-0.06` (min `-0.12`, 1/3) | `+3.17` (3/3) |
| `dscnn_zero` | `cil` | `FeCAM_Shared_Q15Q7` | `30.56±0.48%` | `-3.23` (min `-3.42`, 0/3) | `+0.00` (0/3) |
| `dscnn_zero` | `cil` | `FeCAM_Shared_Q15Q15` | `30.62±0.50%` | `-3.17` (min `-3.45`, 0/3) | `+0.06` (2/3) |
| `dscnn_zero` | `cil` | `TinyACL_v3_QA-OAS_Q7Q7` | `31.92±0.45%` | `-1.87` (min `-2.10`, 0/3) | `+1.36` (3/3) |
| `dscnn_zero` | `cil` | `TinyACL_v3_QA-OAS_Q15Q7` | `35.38±0.49%` | `+1.59` (min `+1.35`, 3/3) | `+4.82` (3/3) |
| `dscnn_zero` | `cil` | `TinyACL_v3_QA-OAS_Q15Q15` | `36.29±0.41%` | `+2.50` (min `+2.40`, 3/3) | `+5.73` (3/3) |
| `dscnn_zero` | `si_blurry` | `O-FSCIL_Proto_INT8` | `20.56±0.18%` | `-12.84` (min `-13.13`, 0/3) | `-9.90` (0/3) |
| `dscnn_zero` | `si_blurry` | `DeepSLDA_Plastic_Q15Q7` | `33.40±0.49%` | `+0.00` (min `+0.00`, 0/3) | `+2.94` (3/3) |
| `dscnn_zero` | `si_blurry` | `DeepSLDA_Plastic_Q15Q15` | `33.73±0.37%` | `+0.34` (min `+0.15`, 3/3) | `+3.28` (3/3) |
| `dscnn_zero` | `si_blurry` | `FeCAM_Shared_Q15Q7` | `30.46±0.51%` | `-2.94` (min `-2.96`, 0/3) | `+0.00` (0/3) |
| `dscnn_zero` | `si_blurry` | `FeCAM_Shared_Q15Q15` | `30.62±0.50%` | `-2.77` (min `-2.80`, 0/3) | `+0.17` (3/3) |
| `dscnn_zero` | `si_blurry` | `TinyACL_v3_QA-OAS_Q7Q7` | `31.80±0.52%` | `-1.59` (min `-1.63`, 0/3) | `+1.35` (3/3) |
| `dscnn_zero` | `si_blurry` | `TinyACL_v3_QA-OAS_Q15Q7` | `34.34±0.62%` | `+0.94` (min `+0.81`, 3/3) | `+3.88` (3/3) |
| `dscnn_zero` | `si_blurry` | `TinyACL_v3_QA-OAS_Q15Q15` | `36.26±0.40%` | `+2.87` (min `+2.76`, 3/3) | `+5.81` (3/3) |
| `dscnn_50ov_std_b50inc50` | `std_b50_inc50` | `O-FSCIL_Proto_INT8` | `37.94±0.09%` | `-5.12` (min `-5.57`, 0/3) | `-4.74` (0/3) |
| `dscnn_50ov_std_b50inc50` | `std_b50_inc50` | `DeepSLDA_Plastic_Q15Q7` | `43.06±0.33%` | `+0.00` (min `+0.00`, 0/3) | `+0.38` (3/3) |
| `dscnn_50ov_std_b50inc50` | `std_b50_inc50` | `DeepSLDA_Plastic_Q15Q15` | `43.05±0.33%` | `-0.01` (min `-0.06`, 2/3) | `+0.38` (3/3) |
| `dscnn_50ov_std_b50inc50` | `std_b50_inc50` | `FeCAM_Shared_Q15Q7` | `42.68±0.16%` | `-0.38` (min `-0.57`, 0/3) | `+0.00` (0/3) |
| `dscnn_50ov_std_b50inc50` | `std_b50_inc50` | `FeCAM_Shared_Q15Q15` | `42.64±0.10%` | `-0.42` (min `-0.69`, 0/3) | `-0.04` (1/3) |
| `dscnn_50ov_std_b50inc50` | `std_b50_inc50` | `TinyACL_v3_QA-OAS_Q7Q7` | `42.43±0.30%` | `-0.63` (min `-0.71`, 0/3) | `-0.25` (0/3) |
| `dscnn_50ov_std_b50inc50` | `std_b50_inc50` | `TinyACL_v3_QA-OAS_Q15Q7` | `43.27±0.56%` | `+0.21` (min `+0.03`, 3/3) | `+0.59` (3/3) |
| `dscnn_50ov_std_b50inc50` | `std_b50_inc50` | `TinyACL_v3_QA-OAS_Q15Q15` | `43.26±0.51%` | `+0.20` (min `+0.06`, 3/3) | `+0.58` (3/3) |
| `kws_all35` | `cil` | `O-FSCIL_Proto_INT8` | `67.87±0.78%` | `-7.23` (min `-8.31`, 0/3) | `-5.59` (0/3) |
| `kws_all35` | `cil` | `DeepSLDA_Plastic_Q15Q7` | `75.11±0.38%` | `+0.00` (min `+0.00`, 0/3) | `+1.64` (3/3) |
| `kws_all35` | `cil` | `DeepSLDA_Plastic_Q15Q15` | `75.16±0.43%` | `+0.05` (min `-0.05`, 2/3) | `+1.69` (3/3) |
| `kws_all35` | `cil` | `FeCAM_Shared_Q15Q7` | `73.47±0.13%` | `-1.64` (min `-1.89`, 0/3) | `+0.00` (0/3) |
| `kws_all35` | `cil` | `FeCAM_Shared_Q15Q15` | `73.43±0.16%` | `-1.67` (min `-1.89`, 0/3) | `-0.03` (0/3) |
| `kws_all35` | `cil` | `TinyACL_v3_QA-OAS_Q7Q7` | `74.23±0.19%` | `-0.88` (min `-1.04`, 0/3) | `+0.76` (3/3) |
| `kws_all35` | `cil` | `TinyACL_v3_QA-OAS_Q15Q7` | `77.31±0.82%` | `+2.20` (min `+1.71`, 3/3) | `+3.84` (3/3) |
| `kws_all35` | `cil` | `TinyACL_v3_QA-OAS_Q15Q15` | `77.56±0.77%` | `+2.46` (min `+2.12`, 3/3) | `+4.10` (3/3) |
| `kws_all35` | `si_blurry` | `O-FSCIL_Proto_INT8` | `57.25±1.02%` | `-11.62` (min `-12.86`, 0/3) | `-9.65` (0/3) |
| `kws_all35` | `si_blurry` | `DeepSLDA_Plastic_Q15Q7` | `68.87±0.31%` | `+0.00` (min `+0.00`, 0/3) | `+1.97` (3/3) |
| `kws_all35` | `si_blurry` | `DeepSLDA_Plastic_Q15Q15` | `68.95±0.37%` | `+0.08` (min `-0.09`, 2/3) | `+2.05` (3/3) |
| `kws_all35` | `si_blurry` | `FeCAM_Shared_Q15Q7` | `66.90±0.14%` | `-1.97` (min `-2.16`, 0/3) | `+0.00` (0/3) |
| `kws_all35` | `si_blurry` | `FeCAM_Shared_Q15Q15` | `66.85±0.18%` | `-2.02` (min `-2.19`, 0/3) | `-0.05` (0/3) |
| `kws_all35` | `si_blurry` | `TinyACL_v3_QA-OAS_Q7Q7` | `67.54±0.25%` | `-1.33` (min `-1.39`, 0/3) | `+0.64` (3/3) |
| `kws_all35` | `si_blurry` | `TinyACL_v3_QA-OAS_Q15Q7` | `72.79±0.91%` | `+3.92` (min `+3.31`, 3/3) | `+5.89` (3/3) |
| `kws_all35` | `si_blurry` | `TinyACL_v3_QA-OAS_Q15Q15` | `72.87±0.76%` | `+4.00` (min `+3.71`, 3/3) | `+5.97` (3/3) |
| `kws_zero20` | `cil` | `O-FSCIL_Proto_INT8` | `61.47±1.03%` | `-10.87` (min `-11.96`, 0/3) | `-7.48` (0/3) |
| `kws_zero20` | `cil` | `DeepSLDA_Plastic_Q15Q7` | `72.33±0.34%` | `+0.00` (min `+0.00`, 0/3) | `+3.39` (3/3) |
| `kws_zero20` | `cil` | `DeepSLDA_Plastic_Q15Q15` | `72.34±0.48%` | `+0.01` (min `-0.13`, 1/3) | `+3.40` (3/3) |
| `kws_zero20` | `cil` | `FeCAM_Shared_Q15Q7` | `68.94±0.48%` | `-3.39` (min `-3.88`, 0/3) | `+0.00` (0/3) |
| `kws_zero20` | `cil` | `FeCAM_Shared_Q15Q15` | `68.90±0.48%` | `-3.43` (min `-3.92`, 0/3) | `-0.04` (0/3) |
| `kws_zero20` | `cil` | `TinyACL_v3_QA-OAS_Q7Q7` | `70.44±0.23%` | `-1.89` (min `-2.04`, 0/3) | `+1.50` (3/3) |
| `kws_zero20` | `cil` | `TinyACL_v3_QA-OAS_Q15Q7` | `75.21±0.92%` | `+2.88` (min `+1.95`, 3/3) | `+6.27` (3/3) |
| `kws_zero20` | `cil` | `TinyACL_v3_QA-OAS_Q15Q15` | `75.69±0.87%` | `+3.36` (min `+2.29`, 3/3) | `+6.75` (3/3) |
| `kws_zero20` | `si_blurry` | `O-FSCIL_Proto_INT8` | `60.76±0.83%` | `-10.54` (min `-11.51`, 0/3) | `-7.33` (0/3) |
| `kws_zero20` | `si_blurry` | `DeepSLDA_Plastic_Q15Q7` | `71.30±0.60%` | `+0.00` (min `+0.00`, 0/3) | `+3.21` (3/3) |
| `kws_zero20` | `si_blurry` | `DeepSLDA_Plastic_Q15Q15` | `71.32±0.63%` | `+0.02` (min `-0.04`, 1/3) | `+3.23` (3/3) |
| `kws_zero20` | `si_blurry` | `FeCAM_Shared_Q15Q7` | `68.09±0.25%` | `-3.21` (min `-3.69`, 0/3) | `+0.00` (0/3) |
| `kws_zero20` | `si_blurry` | `FeCAM_Shared_Q15Q15` | `68.02±0.24%` | `-3.27` (min `-3.78`, 0/3) | `-0.06` (0/3) |
| `kws_zero20` | `si_blurry` | `TinyACL_v3_QA-OAS_Q7Q7` | `69.39±0.50%` | `-1.91` (min `-2.24`, 0/3) | `+1.30` (3/3) |
| `kws_zero20` | `si_blurry` | `TinyACL_v3_QA-OAS_Q15Q7` | `74.17±1.00%` | `+2.87` (min `+1.46`, 3/3) | `+6.08` (3/3) |
| `kws_zero20` | `si_blurry` | `TinyACL_v3_QA-OAS_Q15Q15` | `74.69±0.72%` | `+3.39` (min `+2.16`, 3/3) | `+6.60` (3/3) |

## 7. Phase P3 Physical STM32F412ZG (256 KB SRAM1) + INA219 Stage 1 & Stage 2 End-to-End (`docs/board_f412_results.md`)

| Stage / Window (`STM32F412ZGT6 @ 100 MHz`, ALL LEDs OFF, DWT-calibrated `INA219`) | Config | Static RAM (incl. 8 KB stack) | DWT Latency | `E_tot` (`E_dyn` vs WFI) | Key Verification |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Stage 1: Head-Only (`MV2-Tiny`) | `D=179 Q15/Q7` | `124.15 KB` (`+131.85 KB` free) | `batch48`: `2.90 ms/s`, `XIP`: `0.776 ms`, `commit`: `1.88 s` | `204.8 µJ/s` / `81.4 µJ` / `99.0 mJ` | G7a `8.17e-6`; VCP `E8-Val` `66.71/45.50%`, cold-boot PASS |
| Stage 1: Head-Only (`Tiny-DSCNN`) | `D=192 Q15/Q7` | `139.75 KB` (`+116.25 KB` free) | `batch48`: `3.50 ms/s`, `XIP`: `0.830 ms`, `commit`: `2.99 s` | `252.8 µJ/s` / `94.1 µJ` / `187.1 mJ` | G7a `4.80e-5`, `0` retries, `888 B` stack |
| Stage 1: Head-Only (`Tiny-DSCNN Lossless`) | `D=192 Q15/Q15` | `158.50 KB` (`+97.50 KB` free) | `batch48`: `3.32 ms/s`, `XIP`: `0.831 ms`, `commit`: `3.05 s` | `247.4 µJ/s` / `85.6 µJ` / `187.3 mJ` | G7a `1.50e-5`, `0` retries, `888 B` stack |
| Stage 2 W2: `BACKBONE_ONLY` (`Tiny-DSCNN INT8`) | `D=192 Q15/Q15` | **`158.50 KB` (+0 B Arena Overlay)** | `295.17 ms/infer` | `22.270 mJ` (`15.525 mJ`) | G7b `4.47e-8`, `cos_sim=0.9999996–1.0000001` |
| Stage 2 W3: `E2E_PREDICT` (Backbone + 100-cls XIP) | `D=192 Q15/Q15` | **`158.50 KB` (+0 B)** | `295.94 ms/pred` | `22.394 mJ` (`15.632 mJ`) | Head share: `+0.26%` latency / `+0.56%` energy |
| Stage 2 W4: `E2E_SAMPLE_UPDATE` (Backbone + Update) | `D=192 Q15/Q15` | **`158.50 KB` (+0 B)** | `322.56 ms/sample` | `24.206 mJ` (`16.835 mJ`) | Head share: `+8.49%` latency / `+8.00%` energy |
| Stage 2 W5: `E2E_ENROLL_48` (48 Raw + A/B Commit) | `D=192 Q15/Q15` | **`158.50 KB` (+0 B)** | `17.479 s/enroll` | **`1,268.67 mJ`** (`869.27 mJ`) | TinyACL share: `199.73 mJ (15.7%)`; agrees `0.25%` w/ Stage 1 |
