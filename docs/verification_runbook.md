# TinyACL v3.0 离线可复现核验手册（Verification Runbook）

> **更新日期**：2026-12-20（自 [`phase3_stage_report.md`](phase3_stage_report.md) 拆分独立维护，覆盖 Gate G4、统一 SRAM、Holm 检验、Gate R56-B 理论/归因复现与 Fig. 1–7 / Table 1–8 一键生成）

在本地工作区（`d:\Desktop\L-model\tiny-acl`）无需云 GPU 或连接开发板，即可按以下 6 步独立复核全部代码、统计、理论与资产产物。

---

## 步骤 1：核验纯 C99 裸机引擎双编译器回归与内存字节（Host Gate G4）
```powershell
cd d:\Desktop\L-model\tiny-acl
make -C firmware/tinyacl_mcu test_all
D:\miniconda3\envs\torch_env\python.exe scripts/run_host_gate_all.py
```
*预期核验点*：GCC 与 Clang 均 0 warnings；`sizeof(tinyacl_state_t)` 为 `51,336 B / 57,472 B / 76,672 B`，`sizeof(tinyacl_workspace_t)` 为 `66,588 B / 76,416 B`；`max_rel_logit_err` 分别为 `8.05e-6 / 4.79e-5 / 1.51e-5`；2 项编译期 `#error` 负例均被拦截；`test_e8_val` 与 PyTorch 差 `0.000 pp`。

## 步骤 2：核验双轨统一 SRAM 模型
```powershell
D:\miniconda3\envs\torch_env\python.exe -c "
import sys; sys.path.insert(0, 'src')
from tinyacl.utils.sram_estimator import unified_method_sram_kb
for m in ['TinyACL_v3_QA-OAS_Q7Q7','TinyACL_v3_QA-OAS_Q15Q7','TinyACL_v3_QA-OAS_Q15Q15','DeepSLDA_Plastic_Q15Q7','DeepSLDA_Plastic_Q15Q15','DeepSLDA_Plastic_FP32']:
    for name, D, K, ar in [('MV2',179,100,64.0),('DSCNN',192,100,36.0),('KWS35',192,35,36.0),('KWS20',192,20,36.0)]:
        print(f'{m:28s} {name:6s} impl={unified_method_sram_kb(m,D,K,ar,\"impl\")} lb={unified_method_sram_kb(m,D,K,ar,\"packed_lb\")}')
"
```
*预期核验点*：与 [`paper_assets/tables/tables_auto.md`](../paper_assets/tables/tables_auto.md) §1 逐行一致。

## 步骤 3：复现 Gate R56-B 全部理论、归因与确定性单调性实验（零云 GPU）
```powershell
D:\miniconda3\envs\torch_env\python.exe scripts/run_r56_gate_b_suite.py
D:\miniconda3\envs\torch_env\python.exe scripts/run_r56_e2_e3_supplements.py
D:\miniconda3\envs\torch_env\python.exe scripts/run_r56_export_e0c_and_ina_budget.py
D:\miniconda3\envs\torch_env\python.exe scripts/run_r56_doc_audit.py
```
*预期产出（全部落盘至 `results_summary/`）*：
- `r56_std_b50_last_paired_significance.csv`（Table 4 全 100 类 `Last` 与 `Novel-50` 双终点配对检验）
- `r56_fixed_shrink_extended_summary.csv`、`r56_slda_base_cv_summary.csv`、`r56_e3_full_base_cv_summary.csv`、`r56_alpha_magnitude_audit.csv`（9 点扩展扫描、全 14 组无泄漏 `base-CV` 调优 `Deep SLDA` 与实际 $\alpha$ 量级表）
- `r56_e2_small_n_oas_ablation.csv`（小样本 $N\sim D$ 单任务与增量流双分离消融）
- `r56_a8_spectral_audit.csv`、`r56_a8_microbatch_audit.csv`（A8 1,056 步四路误差分解与累积重量化界验证）
- `r56_dim_scaling_audit.csv`、`r56_cq_fine_cv.csv`（受控合成 $\sqrt{D}$ 缩放与细网格 LOTO/跨模态 CV）
- `r56_deterministic_ablation_cond.csv`（单环境 CPU IEEE-754 严格单调性 + 条件数/谱余量分布）
- `e0c_subtraction_vs_welford_summary.csv`、`r56_ina219_uncertainty_budget.csv`
- `run_r56_doc_audit.py` 输出：`Red-line hits=0 | Broken links=0`

## 步骤 4：一键重生成全部论文插图（Fig. 1–7）与 LaTeX 表格（Table 1–8）
```powershell
D:\miniconda3\envs\torch_env\python.exe scripts/generate_paper_assets.py
```
*预期核验点*：`paper_assets/figures/fig1..fig7.{pdf,png}`、`paper_assets/tables/table1..table8_*.tex` 与 `tables_auto.md` 零报错生成，且 Table 4 加粗严格绑定 `Novel-50` 实际检验终点。

## 步骤 5：核验 112 组配对 McNemar 与 Holm–Bonferroni 校正计数
```powershell
D:\miniconda3\envs\torch_env\python.exe -c "
import csv
rows = list(csv.DictReader(open('results_summary/r3_paired_significance.csv', encoding='utf-8')))
p = [float(r['mcnemar_p']) for r in rows]
def holm_count(idxs):
    m = len(idxs); order = sorted(idxs, key=lambda i: p[i]); ok = 0
    for r, idx in enumerate(order):
        if p[idx] <= 0.05 / (m - r): ok += 1
        else: break
    return ok
q15 = [i for i, r in enumerate(rows) if r['comparison_type'] == 'same_prec_Q15Q15']
print('All 112: raw=', sum(x<0.05 for x in p), 'holm112=', holm_count(range(len(rows))))
print('Primary Q15/Q15 (28): raw=', sum(p[i]<0.05 for i in q15), 'holm28=', holm_count(q15))
"
```
*预期输出*：`All 112: raw= 76 holm112= 64` 与 `Primary Q15/Q15 (28): raw= 22 holm28= 17`。

## 步骤 6：检查工作区与版本追踪
```powershell
git status -s
```
确认所有新产生的 `results_summary/*.csv`、更新后的图表/文档与勘误表均已纳入追踪，且原始串口日志 `docs/logs/*.log` 未含事后插注。
