# TinyACL v3.0 Paper Figures & Automated LaTeX Tables

Generated reproducibly from verified local CSV/JSON outputs via `scripts/generate_paper_assets.py`.
All figures comply with `figure-designer` top-venue standards: vector PDF (`fonttype=42`), 300 DPI PNG preview, two-column exact sizing (`7.15 in`), Okabe-Ito colorblind-safe palette + dual marker/hatch encoding, honest axis ranges, and zero chartjunk.

## Self-Contained Captions (First Sentence States Core Finding)

- **Figure 1 (`fig1_motivated_example.pdf`)**: *Random projection expansion hurts sub-256 KB MCU continual learning, while first-order prototypes collapse under zero-overlap transfer.* (a) Across 3-seed vision (CIFAR-100) and audio (Speech Commands v2) benchmarks, TinyACL v3.0 (zero-tuning QA-OAS) beats O-FSCIL by up to +14.9 pp (vision) and +16.2 pp (audio), whereas Raw Ridge collapses under real-world audio class imbalance. (b) In our pre-registered E0 iso-byte audit, expanding native features ($D=179$) via SeedRP ($M=512/1024$) degrades accuracy and triggers ill-conditioning ($\kappa=4.48\times 10^{16}$) or exceeds the 256 KB SRAM ceiling.
- **Figure 2 (`fig2_architecture_sram.pdf`)**: *TinyACL v3.0 executes zero-`malloc`, zero-tuning second-order continual learning within 100–123 KB total static SRAM.* (a) End-to-end Cortex-M4F/M7 pipeline coupling native-dimension Chan/Welford PSD Q15/Q7 accumulation, closed-form Wigner QA-OAS shrinkage, decoupled FP32 FPU in-place packed Cholesky, and CRC32-protected Dual-Sector Ping-Pong NOR Flash consolidation. (b) Exact byte-level static `.bss` SRAM breakdown verified by C99 `sizeof` and Host Gate G4 (`8.05e-6` max relative logit error vs. PyTorch).
- **Figure 3 (`fig3_pareto_multimodal.pdf`)**: *TinyACL v3.0 strictly dominates the sub-128 KB Accuracy–SRAM Pareto frontier across vision and audio modalities.* Using an 80 KB INT8 Tiny-DSCNN backbone, TinyACL v3.0 stays below 128 KB peak SRAM (92–127 KB) across CIFAR-100 B50-Inc50, CIFAR-100 Zero-Overlap, and Speech Commands v2 Zero-Overlap while matching FP32 upper bounds within 0.01–0.07 pp.
- **Figure 4 (`fig4_wigner_bitwidth_cliff.pdf`)**: *Wigner quantization-noise-aware shrinkage (QA-OAS) eliminates low-bitwidth Cholesky failures across vision and audio.* Naive fixed small regularization ($\alpha=2\times 10^{-5}$) suffers 60%–100% Cholesky failures at Q10/Q7 (and loses 5.99 pp with 25× higher variance on Vision Zero-Overlap Q7), whereas QA-OAS sustains 0% failures from FP32 down to Q7 across both W8 and W4 quantized backbones.

## Automated Booktabs LaTeX Tables
- `tables/table1_vision_2x2.tex` — Complete 2×2 Vision CIFAR-100 3-seed main table (11 rows × 8 columns).
- `tables/table2_audio_kws.tex` — Complete Audio Speech Commands v2 3-seed main table (35-word B15-Inc20 & 20-word Zero-Overlap).
- `tables/table3_e4_bitwidth_and_g4.tex` — Cross-modal E4 Wigner bit-width stability cliff table.
