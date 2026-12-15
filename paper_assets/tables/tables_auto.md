# Auto-Generated Round 2 SSOT Markdown Tables

> Generated automatically by `scripts/generate_paper_assets.py` from `results_summary/`.
> **Dual-Track SRAM Transparency (R2-B1)**: reports BOTH **Actual Code Layout** (`baselines.py` / C99 `sizeof`) and **Packed Lower-Bound** (if baselines were manually ported with TinyACL's packed lower-triangle storage & no resident inverse). All rows assume Flash-XIP `W` uniformly and `Peak = State + max(Arena, Workspace) + 8 KB Stack + 5 KB HAL`.

## 1. Dual-Track Unified SRAM Ledger (`State / Peak KB`)

| Method | Storage Layout (Actual Code) | MV2 D=179 K=100<br>(Actual / Packed LB) | DSCNN D=192 K=100<br>(Actual / Packed LB) | KWS 35w D=192 K=35<br>(Actual / Packed LB) |
| :--- | :--- | :---: | :---: | :---: |
| O-FSCIL (INT8 Proto)† | Q7 Prototypes only | 17.9 / **94.9** | 19.1 / **68.1** | 6.7 / **55.7** |
| CORE-ACL (SeedRP512, r=32) | Q15 Low-Rank + Q7 C | 85.1 / **162.1** | 85.1 / **134.1** | 52.6 / **101.6** |
| Raw Ridge (Clean Q15) | Packed Q15 + Q7 C | 49.6 / **127.7** | 55.7 / **143.3** | 43.5 / **131.1** |
| Deep SLDA (Dense FP32) | Full D×D FP32 `sigma` + `mu` | 195.9/**273.9 OOM** *(LB 134.0/212.1)* | 219.8/**307.4 OOM** *(LB 148.6/236.2)* | 170.5/**258.1 OOM** *(LB 99.0/186.7)* |
| Deep SLDA (Dense Q15/Q7) | Full D×D Q15 `sigma` + Q7 `mu` | 81.2/**159.3** *(LB 50.1/128.2)* | 91.9/**179.6** *(LB 56.1/143.8)* | 79.0/**166.6** *(LB 43.2/130.8)* |
| Deep SLDA (Dense Q7/Q7) | Full D×D Q7 `sigma` + Q7 `mu` | 49.9/**128.0** *(LB 34.4/112.4)* | 55.9/**143.6** *(LB 38.0/125.7)* | 43.0/**130.6** *(LB 25.1/112.7)* |
| FeCAM-Shared (Dense+Prec FP32) | Full `shared_S` + `shared_prec` | 321.0/**399.1 OOM** *(LB 134.0/212.1)* | 363.8/**451.4 OOM** *(LB 148.6/236.2)* | 314.5/**402.1 OOM** *(LB 99.0/186.7)* |
| FeCAM-Shared (Dense Q15/Q7) | Full Q15 `shared_S`, no `prec` | 81.2/**159.3** *(LB 50.1/128.2)* | 91.9/**179.6** *(LB 56.1/143.8)* | 79.0/**166.6** *(LB 43.2/130.8)* |
| FeCAM (Per-Class, Dense+Prec) | 2×K full D×D FP32 (`S`+`prec`) | **24.5 MB OOM** / (6.2 MB) | **28.2 MB OOM** / (7.1 MB) | **9.9 MB OOM** / (2.5 MB) |
| **TinyACL v3.0 (Q15/Q7)** | **Packed Lower-Tri Q15 + Q7 C** | 50.1 / **128.2** | 56.1 / **143.8** | 43.2 / **130.8** |
| **TinyACL v3.0 (Q15/Q15)** | **Packed Lower-Tri Q15 + Q15 C** | 67.6 / **145.6** | 74.9 / **162.5** | 49.7 / **137.4** |
| TinyACL FP32 Reference | Packed Lower-Tri FP32 + FP32 C | 134.0 / **212.1** | 148.6 / **236.2** | 99.0 / **186.7** |

## 2. Gate C Exact OAS Ablation (`p1_1_oas_ablation_summary.csv` — W8 CIL 3 Tracks = 72 Solves/Prec; Full 10 Tracks = 264/Prec, 1,320 Total)

| Shrinkage Rule (Online Welford Cov.) | Prec. | Vision 50%-Ov. (MV2, 30t) | Vision Zero-Ov. (DSCNN, 30t) | Audio Zero-Ov. (KWS, 12t) | 3-Track Fails |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Naive Fixed (`2e-5`) | `Q15` | `50.76±0.01%` (0/30, 0 ret) | `35.38±0.06%` (0/30, 0 ret) | `75.24±0.03%` (0/12, 0 ret) | `0/72` |
| Fixed-Shrinkage SLDA (`1e-4`, online cov) | `Q15` | `50.49±0.01%` (0/30, 0 ret) | `34.12±0.01%` (0/30, 0 ret) | `72.50±0.02%` (0/12, 0 ret) | `0/72` |
| **OAS-only (`c_q=0`)** | `Q15` | `50.69±0.01%` (0/30, 0 ret) | `35.96±0.06%` (0/30, 0 ret) | `76.44±0.10%` (0/12, 0 ret) | `0/72` |
| QA-OAS (`c_q=1.0`) | `Q15` | `50.68±0.01%` (0/30, 0 ret) | `35.94±0.05%` (0/30, 0 ret) | `76.39±0.01%` (0/12, 0 ret) | `0/72` |
| **QA-OAS (`c_q=2.0`, Min Safe)** | `Q15` | `50.68±0.01%` (0/30, 0 ret) | `35.89±0.04%` (0/30, 0 ret) | `76.24±0.05%` (0/12, 0 ret) | `0/72` |
| QA-OAS (`c_q=4.0`) | `Q15` | `50.68±0.02%` (0/30, 0 ret) | `35.91±0.03%` (0/30, 0 ret) | `76.25±0.04%` (0/12, 0 ret) | `0/72` |
| Naive Fixed (`2e-5`) | `Q10` | `50.60±0.07%` (0/30, 0 ret) | `34.60±0.11%` (20/30, 27 ret) | `73.68±0.25%` (11/12, 14 ret) | `31/72` |
| Fixed-Shrinkage SLDA (`1e-4`, online cov) | `Q10` | `50.55±0.12%` (0/30, 0 ret) | `34.10±0.06%` (0/30, 0 ret) | `72.61±0.13%` (0/12, 0 ret) | `0/72` |
| **OAS-only (`c_q=0`)** | `Q10` | `50.55±0.16%` (0/30, 0 ret) | `34.11±0.60%` (30/30, 60 ret) | `74.33±0.25%` (12/12, 24 ret) | `42/72` |
| QA-OAS (`c_q=1.0`) | `Q10` | `50.66±0.03%` (0/30, 0 ret) | `32.70±1.94%` (0/30, 0 ret) | `74.29±0.24%` (0/12, 0 ret) | `0/72` |
| **QA-OAS (`c_q=2.0`, Min Safe)** | `Q10` | `50.59±0.05%` (0/30, 0 ret) | `34.43±0.08%` (0/30, 0 ret) | `72.87±0.14%` (0/12, 0 ret) | `0/72` |
| QA-OAS (`c_q=4.0`) | `Q10` | `50.42±0.08%` (0/30, 0 ret) | `33.48±0.07%` (0/30, 0 ret) | `71.67±0.13%` (0/12, 0 ret) | `0/72` |
| Naive Fixed (`2e-5`) | `Q7` | `50.20±0.22%` (29/30, 76 ret) | `31.21±0.03%` (30/30, 96 ret) | `68.61±0.10%` (12/12, 39 ret) | `71/72` |
| Fixed-Shrinkage SLDA (`1e-4`, online cov) | `Q7` | `48.21±3.46%` (6/30, 6 ret) | `32.58±0.16%` (30/30, 49 ret) | `70.77±0.12%` (12/12, 22 ret) | `48/72` |
| **OAS-only (`c_q=0`)** | `Q7` | `50.10±0.29%` (30/30, 82 ret) | `31.27±0.03%` (30/30, 103 ret) | `68.68±0.06%` (12/12, 43 ret) | `72/72` |
| QA-OAS (`c_q=1.0`) | `Q7` | `50.04±0.26%` (0/30, 0 ret) | `33.09±0.16%` (16/30, 16 ret) | `71.21±0.07%` (3/12, 3 ret) | `19/72` |
| **QA-OAS (`c_q=2.0`, Min Safe)** | `Q7` | `50.19±0.04%` (0/30, 0 ret) | `32.56±0.17%` (0/30, 0 ret) | `70.38±0.09%` (0/12, 0 ret) | `0/72` |
| QA-OAS (`c_q=4.0`) | `Q7` | `49.90±0.04%` (0/30, 0 ret) | `31.36±0.04%` (0/30, 0 ret) | `68.51±0.03%` (0/12, 0 ret) | `0/72` |
