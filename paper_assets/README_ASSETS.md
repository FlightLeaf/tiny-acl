# TinyACL v3.0 Paper Figures & Automated LaTeX/Markdown Tables (Phase P1+P2 SSOT)

Generated reproducibly from git-tracked `results_summary/` CSV/JSON files via `scripts/generate_paper_assets.py`.
All peak SRAM numbers follow the unified symmetric formula in `src/tinyacl/utils/sram_estimator.py`:
`Peak SRAM = Persistent_State + max(Forward_Arena, FP32_Cholesky_Workspace) + Stack (8 KB) + HAL (5 KB)`.

## Self-Contained Captions (First Sentence States Core Finding)

- **Figure 1 (`fig1_motivated_example.pdf`)**: *TinyACL v3.0 outperforms both first-order prototypes and full-precision Deep SLDA across vision and audio, while linear random projection expansion degrades sub-256 KB MCU continual learning.* (a) Across 3-ordering vision (CIFAR-100 Standard B50-Inc50 & Zero-Overlap) and 3-seed audio (Speech Commands v2) CIL benchmarks, TinyACL v3.0 (QA-OAS, fixed $c_q=2$) beats O-FSCIL$^\dagger$ by up to +16.2 pp and FP32 Deep SLDA by up to +3.9 pp while using clean per-class scaled Q15/Q7 Raw Ridge for fair comparison. (b) In our automated pre-registered E0 iso-byte audit (Branch B selected), expanding native features ($D=179$) via linear SeedRP ($M=512/1024$) degrades accuracy and triggers ill-conditioning ($\kappa=4.48\times 10^{16}$) or exceeds 256 KB SRAM.
- **Figure 2 (`fig2_architecture_sram.pdf`)**: *TinyACL v3.0 executes zero-`malloc` second-order continual learning within 128–163 KB unified peak SRAM (50%–63% of STM32F412ZG's 256 KB SRAM1).* (a) Bare-metal Cortex-M4F/M7 pipeline coupling native-dimension Chan/Welford PSD Q15/Q7|Q15 accumulation, closed-form Wigner QA-OAS shrinkage ($c_q=2$), decoupled FP32 FPU in-place packed Cholesky overlaying the forward activation arena, and Dual-Sector A/B Ping-Pong Flash consolidation with XIP `W` execution. (b) Exact C99 `sizeof`-verified static SRAM breakdown at $D=179$ and $D=192$ (`Q15/Q7` and `Q15/Q15`).
- **Figure 3 (`fig3_pareto_multimodal.pdf`)**: *TinyACL v3.0 extends the sub-256 KB accuracy–SRAM Pareto frontier across vision and audio, dominating FP32 Deep SLDA and FeCAM-Shared with 44–92 KB less peak SRAM.* Across Standard B50-Inc50, Vision Zero-Overlap (3 distinct class orderings), and Audio KWS Zero-Overlap (Si-Blurry), TinyACL v3.0 stays within 127.8–162.5 KB unified peak SRAM while matching the FP32 reference within 0.01–0.13 pp.
- **Figure 4 (`fig4_wigner_bitwidth_cliff.pdf`)**: *Isolating the Wigner quantization noise-floor term proves that pure OAS ($c_q=0$) suffers 100% initial Cholesky failures at Q10/Q7, whereas QA-OAS ($c_q=2$) achieves 0/72 failures across vision and audio.* Across 3-seed vision (30 tasks) and 3-seed audio (12 tasks), `OAS-only` fails 72/72 times (228 jitter retries) at Q7, fixed Deep SLDA ($10^{-4}$) loses 1.8–3.7 pp at Q15 while still failing at Q7, and $c_q=1$ leaks 19/72 failures at Q7—establishing $c_q=2$ as the minimal integer safety factor.

## Automated Booktabs LaTeX & Markdown Tables
- `tables/table1_vision_2x2.tex` — Vision 2×2 True Multi-Ordering (3 distinct class orders) incl. Deep SLDA & FeCAM.
- `tables/table2_audio_kws.tex` — Audio KWS Speech Commands v2 (3 seeds) incl. Deep SLDA, FeCAM & clean Raw Ridge.
- `tables/table3_e4_bitwidth_and_g4.tex` — Decisive 3-seed Vision & 3-seed Audio `OAS-only` vs `QA-OAS` bit-width cliff.
- `tables/table4_std_b50inc50.tex` — Literature-standard CIFAR-100 `B50-Inc50` (`T0=50 + 10×5`, 3 novel orderings).
- `tables/tables_auto.md` — Auto-generated Markdown tables synced directly to stage reports.
