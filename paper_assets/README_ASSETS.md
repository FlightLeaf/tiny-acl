# TinyACL v3.0 Paper Figures & Automated LaTeX/Markdown Tables

Generated reproducibly from verified local CSV/JSON outputs via `scripts/generate_paper_assets.py`.
All peak SRAM numbers follow the unified symmetric formula in `src/tinyacl/utils/sram_estimator.py`:
`Peak SRAM = Persistent_State + max(Forward_Arena, FP32_Cholesky_Workspace) + Stack (8 KB) + HAL (5 KB)`.

All figures comply with top-venue `figure-designer` standards: vector PDF (`fonttype=42`), 300 DPI PNG preview, two-column exact sizing (`7.2 in`), Okabe-Ito colorblind-safe palette + dual marker/hatch encoding, honest axis ranges, and rigorous terminology.

## Self-Contained Captions (First Sentence States Core Finding)

- **Figure 1 (`fig1_motivated_example.pdf`)**: *Linear random projection expansion hurts sub-256 KB MCU continual learning, while first-order prototypes degrade sharply under zero-overlap transfer.* (a) Across 3-seed vision (CIFAR-100) and audio (Speech Commands v2) CIL benchmarks, TinyACL v3.0 (fixed $c_q=2$, no per-dataset tuning) outperforms our head-only O-FSCIL re-implementation by up to +14.9 pp (vision zero-overlap) and +16.2 pp (audio zero-overlap), whereas Raw Ridge drops severely on imbalanced 35-word KWS. (b) In our pre-registered E0 iso-byte audit under unified Peak SRAM accounting, expanding native features ($D=179$) via SeedRP ($M=512/1024$) degrades accuracy and triggers severe ill-conditioning ($\kappa=4.48\times 10^{16}$) or exceeds the 256 KB SRAM ceiling.
- **Figure 2 (`fig2_architecture_sram.pdf`)**: *TinyACL v3.0 executes zero-`malloc` second-order continual learning within 128–163 KB unified peak SRAM (50%–63% of a 256 KB MCU).* (a) Bare-metal Cortex-M4F/M7 pipeline coupling native-dimension Chan/Welford PSD Q15/Q7 accumulation, closed-form Wigner QA-OAS shrinkage ($c_q=2$), decoupled FP32 FPU in-place packed Cholesky overlaying the forward activation arena, and CRC32-protected Flash consolidation records (HAL Flash driver scheduled in Phase P2). (b) Unified byte-level static `.bss` SRAM breakdown verified by C99 `sizeof` at both $D=179$ and $D=192$, Host Gate G4 (`8.05e-6` max relative logit error), and STM32H7A3 real-silicon verification (`8.17e-6`, PASS).
- **Figure 3 (`fig3_pareto_multimodal.pdf`)**: *TinyACL v3.0 extends the sub-256 KB accuracy–SRAM Pareto frontier across vision and audio modalities.* Using an 80 KB INT8 Tiny-DSCNN backbone, TinyACL v3.0 remains comfortably within 256 KB unified peak SRAM (127.8–162.5 KB, including the 74.6 KB Cholesky workspace and 13 KB stack+HAL overhead) across CIFAR-100 50%-Overlap, CIFAR-100 Zero-Overlap, and Speech Commands v2 Zero-Overlap while matching the FP32 reference within 0.01–0.17 pp.
- **Figure 4 (`fig4_wigner_bitwidth_cliff.pdf`)**: *Quantization-noise-aware shrinkage (QA-OAS, $c_q=2$) eliminates low-bitwidth initial Cholesky factorization failures across vision and audio.* Naive fixed small regularization ($\alpha=2\times 10^{-5}$) triggers 60%–100% initial Cholesky failures (requiring jitter fallback) at Q10/Q7—dropping 5.99 pp with 25× higher variance on Vision Zero-Overlap Q7—whereas QA-OAS maintains 0% initial failures from FP32 down to Q7 across both W8 and W4 backbones (vision: 3 seeds; audio: seed=42).

## Automated Booktabs LaTeX & Markdown Tables (Single Source of Truth)
- `tables/table1_vision_2x2.tex` — Complete 2×2 Vision CIFAR-100 3-seed main table with unified State & Peak SRAM columns.
- `tables/table2_audio_kws.tex` — Complete Audio Speech Commands v2 3-seed main table with unified State & Peak SRAM columns.
- `tables/table3_e4_bitwidth_and_g4.tex` — Cross-modal E4 bit-width stability cliff table.
- `tables/tables_auto.md` — Auto-generated Markdown tables (SRAM ledger + full E4 matrix) to eliminate hand-copy discrepancies.
