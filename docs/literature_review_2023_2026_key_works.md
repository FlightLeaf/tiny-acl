# TinyACL 领域关键文献检索报告（2023–2026）

> **检索截止**：2026-12-16  
> **阅读依据**：[phase3_stage_report.md](phase3_stage_report.md)、[paper_skeleton.md](../paper_skeleton.md)、[contribution_positioning_20261216.md](contribution_positioning_20261216.md)、[iccad_submission_plan_20261216.md](iccad_submission_plan_20261216.md)  
> **主清单**：26 篇，发表/预印年份均在 2023–2026 内；全部逐篇核对题名、作者、年份、venue 或 arXiv 编号。2025–2026 预印本单独标注，不等同于已录用论文。  
> **定位**：为 TinyACL 的 Related Work、 novelty 辩护、评审预判和实验对照提供可追溯的 2023–2026 文献底稿；不是对整个持续学习领域的穷尽式综述。

---

## 摘要

2023–2026 年的相关工作呈现出三条清楚但彼此分离的线：一是 MCU/边缘持续学习系统，主要通过回放、元学习或稀疏反向传播降低端侧成本；二是解析/二阶持续学习算法，主要通过协方差原型、随机投影、低秩分解和闭式更新提升精度与可扩展性；三是低比特数值分析，主要处理 Cholesky 分解、协方差估计和量化误差的稳定性。三条线在 2026 年开始出现向“内存受限的解析学习”与“自适应低精度 Cholesky”靠拢的迹象，但**在本轮检索范围内，尚无工作明确报告同时覆盖 ≤256 KB SRAM、冻结极小 INT8 骨干上的头端二阶解析学习、Q7/Q15 定点协方差、Cholesky 零失败和裸机 Flash XIP 这五个条件**。

对 TinyACL 最重要的四篇文献是：CORE-ACL（2026 预印本，内存预算下的解析持续学习，MiB 级）[17]、LoRanPAC（2025，低秩随机特征与数值稳定性）[14]、Zhang & Lyashev（2024，有限位宽 Cholesky 的对角加载）[19]、Scott & Tůma（2024，低精度不完全分解的 breakdown 规避）[20]。它们分别从**内存预算、随机投影与条件数、位宽相关正则化、分解失效**四个方向直接质疑 TinyACL 的叙事边界。TinyACL 的创新点应被重新表述为：在 KiB 级 MCU 预算下，将量化底噪感知的收缩、PSD 累加、打包存储与 Flash XIP 运行时集成为一个可硅验证的系统；而不是“首个位宽感知正则化”“随机投影普遍无效”或“Cholesky 绝不失败”。

---

## 1. 研究 brief 与检索问题

**主题**：TinyACL 所在的交叉领域，即资源受限 MCU 上的持续学习、解析/二阶持续学习与低比特数值稳定性。

**研究问题**：

- **RQ1**：2023–2026 年真正面向 MCU 的持续学习系统采用了哪些学习机制与资源策略？它们是否已经覆盖二阶解析头端学习？
- **RQ2**：2023–2026 年解析/二阶持续学习在内存压缩和数值稳定性上推进到了什么程度？CORE-ACL、LoRanPAC 等工作如何改变 TinyACL 的新颖性边界？
- **RQ3**：2023–2026 年低比特 Cholesky、量化协方差和收缩估计的数值分析已经解决了什么？TinyACL 的 QA-OAS 还能主张什么，必须放弃什么？

**读者**：准备 ICCAD 2027 / ESWEEK 2027 或 IEEE TCAD 扩展版的 TinyACL 作者团队；尤其面向需要写 Related Work、回复“与 CORE-ACL / LoRanPAC / 位宽正则化有何不同”的审稿意见。

**分析角度**：不按“方法名字”罗列，而按**资源档位**和**数值失效机制**组织。因为 2023–2026 年文献中最大的混淆是：把智能手机/边缘 GPU 上的 “on-device CL” 与 ≤256 KB SRAM 的 “MCU CL” 当成同一件事；把“位宽感知对角加载”与“协方差量化底噪的随机矩阵刻画”当成同一件事。

---

## 2. 检索与核验方法

### 2.1 检索视角

1. **MCU/嵌入式持续学习系统**：`microcontroller continual learning`、`on-device class-incremental learning`、`edge continual learning memory`、`few-shot class-incremental MCU`。
2. **解析/二阶持续学习**：`analytic continual learning`、`second-order continual learning`、`covariance prototype continual learning`、`random projection continual learning`、`memory-budgeted analytic continual learning`。
3. **低比特数值分析**：`low precision Cholesky`、`finite bit width Cholesky`、`quantized covariance estimation`、`rounding error analysis covariance`、`diagonal loading Cholesky`。
4. **音频/KWS 应用**：`incremental keyword spotting`、`continual learning speech commands`、`on-device personalized keyword spotting`。
5. **综述/系统边界**：`on-device training survey`、`TinyML survey`、`edge continual learning survey`。

检索工具以 OpenAlex API、arXiv、NeurIPS/AAAI/ICML/ACM/IEEE 出版页为主；Semantic Scholar 本次请求被限流，DBLP 搜索页被人机校验拦截，因此未做全量文献库导出。每条主清单文献都以出版页或 arXiv 页面核对题名、作者、年份与 venue；2026 年预印本另标“preprint”。

### 2.2 纳入与排除

**纳入**：2023–2026 年发表或预印；与 TinyACL 的四个子问题之一直接相关；有可核实的题名、作者、venue/arXiv；优先顶级系统/机器学习/EDA 会议与期刊。

**排除**：纯 LLM 持续学习、联邦持续学习、图持续学习、医疗/遥感等应用型增量学习；只做通用量化/网络压缩、与矩阵数值稳定性无关的工作；无法核实作者或发表信息的结果。Miro、Chameleon、PockEngine 虽主要是移动/边缘系统而非 256 KB MCU，但因“内存层次”“边缘回放”“端侧微调”与 TinyACL 的系统论证直接相关，保留在系统线中并明确标注其资源档次。

**边界**：2026 年文献仍在快速更新；本报告对 2026 年预印本只按当前版本摘要与元数据判断，投稿前应再次核对最终版本与录用状态。

---

## 3. 总体图景：三条线在“资源档位”上分叉

| 资源档位 | 持续学习系统 | 解析/二阶持续学习 |
| :--- | :--- | :--- |
| **≤256 KB SRAM（TinyACL 目标）** | **本轮 2023–2026 主清单中未见明确报告 ≤256 KB SRAM 占用的系统论文**；O-FSCIL 在 GAP9 上验证，但其摘要未涉及头端二阶协方差或 ≤256 KB SRAM 占用[4] | **本轮 2023–2026 主清单中未见同档解析二阶 CL 论文**；TinyACL 的 127.8–162.5 KB（Q15/Q7 与 Q15/Q15 跨配置）与 109.7–125.7 KB（Q7/Q7）位于此档 |
| **MCU 级（部署验证，不限定 ≤256 KB）** | O-FSCIL（GAP9）[4]；Structured Sparse BP（RISC-V 多核 MCU，最 demanding 配置 4.63 MB）[5]；LifeLearner（edge devices + MCU）[1]；TinyTrain（≤1 MB MCU 级内存）[7] | 未见同档解析二阶 CL；这些工作依赖回放、元学习、稀疏梯度或原型，而非定点二阶统计量 |
| **MB 级移动/边缘 SoC** | Miro 在内存层次上做回放与能耗自适应[2]；Chameleon 做双记忆回放[3]；PockEngine 在移动 CPU/GPU/DSP 上做稀疏反向传播[6] | 未见以该档为主要目标的解析二阶 CL 论文；多数解析 CL 工作假设 GPU 与 MiB–GiB 级状态 |
| **MiB–GB 级 GPU/服务器** | 不是这一档的主战场 | FeCAM（每类协方差）[10]、RanPAC（随机投影）[11]、DS-AL/GACL（闭式解析学习）[12][13]、LoRanPAC（低秩随机特征）[14]、AnaCP（解析对比投影）[15]、CIFNet（RRLS + 校准缓冲）[16]、CORE-ACL（内存预算的随机码 + 秩 q 压缩，35.9 MiB）[17]、TESSAL（深层解析学习的张量草图，0.40 GB 状态）[18] |

**关键判断**：2023–2026 年 “on-device CL” 论文数量不少，但**真正报告 ≤256 KB SRAM 下二阶解析头端学习的工作极少**。多数系统论文依赖回放、元学习或稀疏梯度，且不少 “edge” 工作实际运行在 MB 级移动 SoC 上。这一区分应当成为 TinyACL 相关工作的第一条轴线，而不是用笼统的 “TinyML 持续学习” 把不同预算混在一起。

| 2023–2026 年最需要正面处理的六篇文献 | 为什么重要 | TinyACL 可以如何区分 |
| :--- | :--- | :--- |
| **CORE-ACL（2026，preprint）**[17] | 固定内存预算下的解析 CL，保留精确方差、压缩非对角协方差；35.9 MiB vs 385.3 MiB；在 16–80 MiB 预算下系统性研究宽度 M 与秩 q 的取舍 | TinyACL 是 128–256 KB SRAM、原生维 M=D、Q7/Q15 定点、Q7 协方差状态减半；CORE-ACL 的 M 扩维和 rank-q 压缩针对 MiB 级预算，二者资源档位不同，不能互证“随机投影有益/有害” |
| **LoRanPAC（2025）**[14] | 低秩随机特征 + SVD 截断，直接回应随机投影带来的病态条件数；可处理数百个任务 | TinyACL 不采用 SVD 截断，而以量化底噪 + OAS 闭式收缩保证低位宽分解；需在 Related Work 中解释为何不用低秩子空间也能在 KB 级预算下稳定 |
| **Zhang & Lyashev（2024）**[19] | 面向有限位宽 Cholesky，提出改进的概率舍入误差分析和对所有正定矩阵适用的对角加载，并转成指数形式 | “位宽相关对角加载”并非 TinyACL 首创；TinyACL 的差异必须落在**协方差充分统计量的量化底噪闭式项 + OAS 叠加 + 流式 LDA + 打包定点实现**上 |
| **Scott & Tůma（2024）**[20] | 系统讨论低精度不完全分解中的 breakdown 与避免策略 | TinyACL 的 Cholesky 失败不是“工程小 bug”，而是低位宽因子分解的已知数值现象；应在 Related Work 中承认这一谱系 |
| **O-FSCIL（2024）**[4] | MCU 上 few-shot class-incremental learning，60 mW GAP9、12 mJ/class，是“MCU 上能做在线 CL”的直接先例 | O-FSCIL 是一阶原型；TinyACL 应强调二阶协方差建模、零重叠场景和定点稳定性，而不是把 “MCU 上首次 CL” 当卖点 |
| **FeCAM（2023）**[10] | 每类协方差 + 各向异性 Mahalanobis 距离，是二阶原型的强基线 | 原版 FeCAM 是每类协方差；TinyACL 的 FeCAM-Shared 是共享协方差受限复现，不能把二者混写 |

---

## 4. 分支 A：MCU/嵌入式持续学习系统（2023–2026）

### 4.1 这一支解决了什么

这一支的共同问题是“在端侧有限内存、有限标注、有限能量下，模型如何持续适应”。2023–2026 年的代表性方案大多是**梯度更新、回放、元学习或稀疏反向传播**，而非闭式二阶判别。它们提供了三方面可比证据：端侧部署可行性、延迟/能耗量级、以及不同资源策略的权衡。

| 文献 | 机制与资源策略 | 关键结果/边界 | 与 TinyACL 的关系 |
| :--- | :--- | :--- | :--- |
| LifeLearner（SenSys 2023）[1] | meta-learning + rehearsal；lossless/lossy 压缩；硬件感知系统 | 相对 SOTA Meta CL 内存减少 178.7×，端到端延迟/能耗降低 80.8–94.2%，精度距 Oracle 仅 2.8%；部署于两台 edge devices 与一个 MCU | 证明 MCU 级 CL 系统可行，但仍依赖回放/元学习；不涉及二阶协方差的定点稳定性 |
| Miro（MobiCom 2023）[2] | 分层内存上的回放；在线 profiling；精度–能耗自适应 | 作者称其为首个系统研究 edge 上分层内存回放 CL 设计空间的工作；强调精度与能耗的 cost-effectiveness | 与 TinyACL 的 Flash/SRAM 层次设计同属系统线；但 Miro 是回放系统，不是解析头端 |
| Chameleon（IEEE TCAD 2024；DATE 2023）[3] | 双记忆回放用于 edge 上的在线 CL | 针对边缘设备在线 CL 的记忆与回放设计 | 作为“回放路线”的代表；用于说明 TinyACL 选择无回放解析路线的差异 |
| O-FSCIL（DATE 2024）[4] | 预训练 + meta-learned 特征提取器；显式原型记忆；在线扩展新类 | 60 mW GAP9 上 12 mJ/新类；FSCIL CIFAR-100 平均 68.62% | 最直接的 MCU 在线 CL 对照之一；但只建模原型，不建模类内协方差 |
| Structured Sparse Back-propagation（CVPRW 2024）[5] | 结构化稀疏权重更新 + latent replay；仅保留部分激活 | 最多 1.3× 延迟/内存降低，约 2% 精度下降；最 demanding 配置 4.63 MB（已远高于 256 KB 档）；RISC-V 多核 MCU 上 2 个新类 18 分钟 | 证明 MCU 上可用梯度/回放做类增量；与 TinyACL 的“零梯度、零回放、闭式二阶头端”形成清晰对照 |
| PockEngine（MICRO 2023）[6] | 稀疏反向传播图、编译期优化、多后端；移动 CPU/GPU/DSP | 相比 TensorFlow 最高 15× 加速，Jetson AGX Orin 上 5.6× 反向传播内存节省 | 是“端侧微调系统”的代表，但不是 MCU（更不是 256 KB）场景；用于背景而非直接对手 |
| TinyTrain（ICML 2024）[7] | 任务自适应稀疏更新；按内存/计算/数据联合选择更新层/通道 | ≤1 MB MCU 级内存；反向内存最高降低 1,098×、计算降低 7.68×；训练快 9.5×、能效 3.5× | 显示 1 MB 级端侧训练已被系统化研究；TinyACL 的位置应更窄：head-level、二阶、解析、≤256 KB |
| On-device Training: A First Overview（ACM TOSN 2024）[8] | 综述端侧训练系统 | 用于梳理系统层指标与设计空间 | 可作为 Related Work 的系统综述引用，不宜作为单一竞争基线 |
| From TinyML to Tiny Deep Learning: A Survey（ACM CSUR 2025）[9] | TinyML/TinyDL 综述 | 覆盖推理、训练、部署与资源约束 | 适合引言/背景；不用于直接比较精度 |

### 4.2 这一支留下的空白

- **“MCU 级”不等于 “256 KB 级”**。LifeLearner、O-FSCIL、Structured Sparse BP、TinyTrain 都说明 MCU 上能做某种形式的在线学习，但它们的机制分别是 meta/rehearsal、一阶原型、稀疏梯度 + 回放、稀疏微调；都没有回答“冻结 INT8 骨干上，仅用打包定点二阶统计量，能否在 ≤256 KB 且零回放下完成类增量”。
- **能源指标的对比方式尚未统一**。O-FSCIL 给出 `mJ/class`，LifeLearner 给出相对延迟/能耗降低比例；TinyACL 若要主打音频 KWS，应尽量与 O-FSCIL 的 `mJ/class` 口径对齐，并报告扣除/不扣除静态基底电流的两列。
- **回放/梯度路线的“系统完整性”高于算法简洁性**。TinyACL 的差异化不是“我们也能在 MCU 上跑”，而是“在极小预算下，用闭式二阶统计量替代回放和梯度”。

---

## 5. 分支 B：解析/二阶持续学习（2023–2026）

### 5.1 从原型到协方差，再到内存预算

2023–2026 年，解析 CL 的主线从“用原型/闭式最小二乘避免梯度遗忘”推进到“如何扩展特征、如何压缩内存、如何处理病态条件数”。FeCAM 把类内协方差和 Mahalanobis 距离带回原型分类；RanPAC 用随机投影增强线性可分性；DS-AL/GACL 把解析学习推广到更一般的类增量设定；LoRanPAC 用低秩随机特征和 SVD 截断处理条件数；AnaCP 进一步在不做梯度更新的前提下适应特征；CORE-ACL 和 TESSAL 则直接把“内存预算”作为一级目标。

| 文献 | 机制 | 关键结果/资源特征 | 对 TinyACL 的意义 |
| :--- | :--- | :--- | :--- |
| FeCAM（NeurIPS 2023）[10] | 每类协方差 + 各向异性 Mahalanobis 距离；无 exemplar | 证明特征分布异质，欧氏原型次优；在多个 CIL/域增量基准上 SOTA | 二阶原型的最强参照；原版每类协方差内存很大，TinyACL 的 FeCAM-Shared 是受 256 KB 约束的共享协方差变体 |
| RanPAC（NeurIPS 2023）[11] | 冻结随机投影层（带非线性激活）+ 原型积累；类原型去相关 | 相比当时 ViT-B/16 上的 CL 方法，7 个 CIL 基准错误率降低 20–62%；无回放 | 直接对应 TinyACL 的 E0 “固定线性随机投影”问题；但 RanPAC 的摘要设定以预训练 ViT-B/16 为主，未涉及 256 KB 预算 |
| DS-AL（AAAI 2024）[12] | 双流解析学习：C-RLS 主流 + 双激活补偿流 | 无 exemplar；CIFAR-100、ImageNet-100/Full；500 个 phase 的 ImageNet 仍与 5-phase 同水平 | 说明解析学习的“相位不变性”和闭式解优势；但摘要未涉及 MCU 级验证，其 C-RLS 仍需维护大矩阵 |
| GACL（NeurIPS 2024）[13] | 广义解析持续学习；对混合类别、未知样本量分布的 GCIL 给出闭式解 | 声称 weight-invariant，即增量学习与联合训练的等价性 | 解析 CL 领域的重要工作；TinyACL 需要引用其“闭式等价”主张，并解释自己为何采用流式 LDA 而不是完整 RLS |
| LoRanPAC（ICLR 2025）[14] | 低秩随机特征；对 lifted features 的 SVD 持续截断；有递推关系与误差理论 | 能处理数百个任务；显式针对随机投影后的病态条件数和数值不稳定 | 直接封堵“随机投影只是扩维”的简单观点；TinyACL 若批评 RP，必须限定在固定线性 RP + <256 KB + 低秩压缩 |
| AnaCP（NeurIPS 2025）[15] | 解析对比投影；不依赖梯度的特征适应 | 保留解析分类器的效率，同时让特征表示适应 CIL 任务；接近联合训练水平 | 说明 2025 年解析 CL 开始解决“冻结特征表达不足”；TinyACL 的冻结骨干是明确边界，应在 Limitations 中承认 |
| CIFNet（arXiv 2025，v2 2026；preprint）[16] | 正则化递归最小二乘（RRLS）；隐空间校准缓冲；密度感知过采样 | CIFAR-100、ImageNet-100、CORe50；无原始图像存储或梯度更新；报告最高 20× 能耗降低 | 解析学习与能效的直接连接；但摘要未涉及 MCU 或极端内存预算，不能替代 MCU 实测 |
| CORE-ACL（arXiv 2026；preprint）[17] | 精确保留每坐标方差与类统计，仅对非对角协方差做 streaming rank-q 因子；Woodbury 求解完整法方程 | 5 个 CIL 基准、冻结 ViT-B/16；35.9 MiB vs 385.3 MiB（−90.7%）；16–80 MiB 预算下，宽度 M 优于协方差秩 q（17/18 配置） | **2026 年最直接的 memory-budgeted ACL 工作**；证明“随机扩维 + 协方差压缩”在 MiB 级预算下有效，反向约束 TinyACL 的 E0 结论必须注明成立条件 |
| TESSAL（arXiv 2026；preprint）[18] | 深层解析学习；Chain TensorSketch 将 L 阶外积压成 O(m²) 统计量；变量投影 | 七个 ViT-B/16 基准；三条百万级数据流（ImageNet-1K、Places365、iNat21）；0.40 GB 状态；匹配或超过 10–21× 更大的 full replay | 说明 2026 年解析 CL 进一步向“深度 + 内存压缩”推进；TinyACL 与之相比是浅层线性头端、KB 级预算和定点实现 |

### 5.2 必须处理的张力：随机投影到底有没有用

TinyACL 的 E0 在 ≤96 KB 解析状态预算下发现：固定线性 SeedRP（M=512/1024）加低秩/分块压缩，精度低于原生维 M=D，且制造大量零特征值（条件数 4.48×10¹⁶）。但 2023–2026 年的 RanPAC、LoRanPAC、CORE-ACL 展示了另一面：

- 在 **MiB–GB 级**内存预算和 **ViT-B/16** 特征上，把特征提升到更高维、再对协方差做低秩/秩 q 压缩，可以显著提升线性可分性；CORE-ACL 在 16–80 MiB 的等内存预算下甚至发现“优先增加宽度 M 比优先增加协方差秩 q 更有效”[17]。
- 在 **KB 级**内存预算和 **原生 D≈179–192** 的极小冻结特征上，固定线性投影的秩不超过 D，M>D 的额外维度在精确算术下是零空间；低秩压缩又会与已经很低的内存预算冲突。这两组结论**并不矛盾**，因为预算、特征维度和投影方式不同。
- 因此，TinyACL 不应写成“随机投影持续学习无效”或“不要做 RP 扩维”，而应写成：“在固定线性 RP、M>D、低秩压缩、≤256 KB 的设定下，扩维不优；在 MiB 级预算和更高维特征上，已有工作证明扩维与低秩压缩可以互补。”这既诚实，也把 TinyACL 的 E0 负结果变成了有边界的科学结论。

### 5.3 解析 CL 与二阶 CL 不是同一分类

FeCAM、TinyACL 关注的是**类内协方差/马氏度量**；DS-AL、GACL、LoRanPAC、CORE-ACL 关注的是**闭式最小二乘/递归最小二乘的充分统计量**。二者都“解析”，但对象不同。TinyACL 的最近对手是 Deep SLDA 与 FeCAM；GACL/CORE-ACL 则是“同属解析范式、但目标和矩阵结构不同”的邻居。Related Work 中应避免把“所有解析 CL 都是二阶协方差方法”混写。

---

## 6. 分支 C：低比特 Cholesky、量化协方差与收缩估计（2023–2026）

### 6.1 这一支已经解决了什么

这一支的关键结论是：**低位宽下 Cholesky 分解失败和协方差矩阵不正定，已有成熟的数值分析传统；位宽相关的对角加载也不是新概念。** TinyACL 的贡献不能建立在“首次发现/首次解决”上，而必须建立在一个更窄的、与二阶持续学习统计量结构相关的命题上。

| 文献 | 内容 | 对 TinyACL 的直接意味 |
| :--- | :--- | :--- |
| Zhang & Lyashev（Sib. Electron. Math. Izv. 2024）[19] | 针对有限位宽计算，改进概率舍入误差分析，选择最优对角加载；声称给出对所有正定矩阵适用的对角加载，并转成指数形式以减少乘法 | **最直接的先例**：位宽相关对角加载不是 TinyACL 首创。TinyACL 应逐项比较其加载尺度与 `c_q sqrt(D/3) * ‖S‖_∞ / (N(2^{b-1}-1))`，说明后者为何是与协方差充分统计量、OAS 和流式 LDA 结构耦合的闭式项 |
| Scott & Tůma（ACM TOMS 2024）[20] | 低精度不完全分解的 breakdown 与避免策略 | 说明分解失败是低精度线性代数的系统性问题；虽然多数是不完全分解而 TinyACL 用完整 Cholesky，但 breakdown 机制与保护策略有共通性。TinyACL 的“零初始 Cholesky 失败”应作为工程验证结果，而不是与既有数值分析传统割裂的“新现象” |
| Osinsky et al.（DSPA 2024）[21] | 低比特宽 Cholesky 分解中最小二乘误差的概率分析 | 为“低位宽分解误差可以用概率工具刻画”提供直接支撑；TinyACL 的 Wigner 半圆律分析应放在这一谱系中，而不是孤立提出 |
| Chen, Ng & Wang（IEEE TIT 2023）[22] | 重尾数据量化对统计估计的影响：近极小极大速率、协变量量化、均匀恢复 | 说明量化误差进入统计估计后需要单独建模；支持 TinyACL 把“量化噪声”纳入收缩估计，而不是只量化后直接求逆 |
| Kulkarni, Demmel & Grigori（arXiv 2026）[23] | 自适应精度 Cholesky 与误差保证；INT8 定点 Ozaki 方案、低精度 GEMM/TRSM、对角扰动 | 2026 年的最前沿已把“固定点 Cholesky + 误差保证 + breakdown 后的对角扰动”作为正式研究对象；其中“若分解失败，对角扰动仍可得到有效预条件子，但失去误差保证”与本文明确定位**概率性边界而非最坏情况保证**高度相关 |

### 6.2 本轮未检得直接对应项

在 2023–2026 年主清单中，没有发现一篇同时做到以下全部条件的工作：以 Wigner 半圆律显式刻画**量化后的对称协方差误差矩阵**的负谱边界、将该边界与 OAS 相加形成闭式收缩、并用于流式 LDA 的定点 Cholesky 稳定性。`[unconfirmed: 本轮检索未检得；检索截止 2026-12-16，不能据此断言不存在]`

这既是 TinyACL 的理论机会，也是审稿风险：

- 机会：QA-OAS 可能是把“随机矩阵谱边界”与“二阶持续学习的最小二乘收缩”真正接起来的一环。
- 风险：若论文把它表述为“deterministic guarantee”或“对所有数据成立的最坏情况界”，会被 Zhang & Lyashev 这类“对所有正定矩阵的对角加载”工作直接对比；TinyACL 的 Wigner 项本质上是**渐近、随机、均匀独立量化近似**，不是 worst-case bound。
- 必须补充：有限 D、Tracy–Widom 外溢、非 i.i.d. 量化误差、与 OAS 项的交互；A7/A8 消融（Wigner-only、c_q=1.5、实测 λ_min vs 理论线）应被视为理论兑现的必要条件，而不是可选项。

---

## 7. 分支 D：音频/KWS 的端侧持续学习（2023–2026）

TinyACL 的音频 KWS 不是“附带应用”，而是最有希望避开 CIFAR-100 绝对精度偏低、转而讲述真实 MCU 应用价值的主场景。2023–2026 年 KWS 持续学习文献大致分两类：回放/蒸馏路线和端侧自学习/BNN 路线；两者都提示了存储与训练数据的核心成本。

| 文献 | 机制 | 关键结果/边界 | 对 TinyACL 的意义 |
| :--- | :--- | :--- | :--- |
| DE-KWS（ICASSP 2025）[24] | 回放 + 暗知识蒸馏；用 ground truth 与存储的 logits 共同维持旧类性能 | 在 Google Speech Commands 上优于现有 CL 基线，模型规模不增加；仍依赖 memory buffer | 最直接的 KWS CL 对照；说明 KWS 场景的“记忆缓冲”往往是刚性开销，而 TinyACL 以统计量替代样本缓冲 |
| Self-Learning for Personalized KWS（IEEE IoT J 2025）[25] | 用户录音的伪标签自学习；在部署后做个性化微调；MCU 音频传感器系统 | ≤0.5 M 参数模型；相对初始预训练模型精度提升 +19.2%/+16.0%；always-on 平均 8.2 mW；在 MCU 上做端侧训练 | 与 TinyACL 的 KWS 场景高度重合，但它走梯度微调/伪标签，不是无梯度解析头端；可作为“应用价值与能耗口径”的参照 |
| BNN-KWS（IEEE SAS 2025）[26] | 二值网络 + 七种 CL 技术；16 类用例 | 单个新增关键词 >95%，四个新增类最高 86%；batch-based 方法对 CL 数据量敏感，计算复杂度差异不显著 | 说明低比特 KWS CL 已有人做，但主要不是二阶协方差/解析头端；TinyACL 可引用其“低比特 + CL”的可行性，同时强调自己处理的是 Q7/Q15 协方差而非 BNN 权重 |

**判断**：在 KWS 场景中，TinyACL 的“无梯度、无回放、无原始样本缓冲”的主张比在 CIFAR-100 上更有说服力。建议把 KWS 的 `mJ/enroll`、新增 20 词后的 Last/AIA、端到端时延与 O-FSCIL 的 `12 mJ/class` 对齐报告；同时说明与 DE-KWS、Self-learning KWS 的任务协议差异（冻结 INT8 特征 + head-level 二阶解析 vs 端到端微调/回放）。

---

## 8. 交叉综合：三条线之间的真实缺口

### 8.1 缺口一：资源档位错位

2023–2026 年的解析 CL 工作把重点放到了“在 MiB–GB 级预算下，如何用随机投影、低秩分解、张量草图提高记忆容量”；系统 CL 工作把重点放到了“在 MCU/edge 上用回放、元学习、稀疏梯度降低端侧成本”。二者的交集，即“≤256 KB SRAM、冻结 INT8 特征、二阶解析头端、定点 Cholesky”，在检索范围内没有形成成熟文献簇。TinyACL 的空白是真实的，但原因是**工程与数值门槛高**，不是别人没想到；因此论文必须证明“为什么这个档位值得单独研究”，而不是只证明“别人没做过”。

### 8.2 缺口二：novelty 需要拆成“组件增量”和“系统增量”

从文献看，TinyACL 的组件几乎都有先例：

- 二阶 LDA/收缩：Deep SLDA（2020）与其后续；FeCAM（2023）把协方差原型推到更强。
- 解析学习/递归最小二乘：DS-AL（2024）、GACL（2024）、LoRanPAC（2025）。
- 随机投影：RanPAC（2023）、LoRanPAC（2025）、CORE-ACL（2026）。
- 位宽相关对角加载：Zhang & Lyashev（2024）；低精度 Cholesky 误差分析：Scott & Tůma（2024）、Osinsky et al.（2024）。
- 端侧微调/持续学习系统：PockEngine（2023）、TinyTrain（2024）、LifeLearner（2023）、O-FSCIL（2024）。

因此，贡献不能写成“我们提出了一个全新的二阶解析 CL 算法”或“我们首次处理了位宽问题”。更稳妥的写法是：**组件层面的增量是“把量化底噪作为可解析项纳入 OAS 收缩”，系统层面的增量是“把 PSD 累加、打包下三角、定点 Q7/Q15、FP32 Cholesky、Flash XIP 和掉电恢复组成一个在 ≤256 KB MCU 上可验证的闭环”**。这与 [contribution_positioning_20261216.md](contribution_positioning_20261216.md) 已经提出的方向一致，但 2023–2026 文献使“组件增量”这一表述更重要。

### 8.3 缺口三：评价协议与能源口径

- 系统论文（LifeLearner、O-FSCIL、TinyTrain）已经习惯报告内存、延迟、能耗；解析 CL 论文（GACL、LoRanPAC、CORE-ACL）更多报告精度与状态大小。TinyACL 同时跨两套评价体系，应避免“只跟解析 CL 比精度、只跟系统论文比内存”的错位对比。
- TinyACL 的 `Q15/Q15`、`Q15/Q7`、`Q7/Q7` 三档与基线三档应始终并列；FeCAM 原版每类协方差应作为上界/不可行点，而不是被共享协方差变体替代后仍叫 FeCAM。
- O-FSCIL 的 12 mJ/class 与 TinyACL 计划中的 `mJ/enroll` 是最自然的跨论文比较；但必须说明特征提取器、模型规模、任务协议不同，不能直接说“我们更省电”。

---

## 9. 对 TinyACL 的直接建议

### 9.1 最小引用集（12 篇，按优先级）

| 优先级 | 文献 | 建议放在 | 引用目的 |
| :---: | :--- | :--- | :--- |
| 1 | CORE-ACL（2026）[17] | Related Work 2.2 / Intro | 2026 年最直接的 memory-budgeted ACL；解释 MiB 与 KB 的资源档位差异 |
| 2 | LoRanPAC（2025）[14] | Related Work 2.2 | 低秩随机特征与条件数；与 E0 和 Cholesky 稳定性对话 |
| 3 | Zhang & Lyashev（2024）[19] | Related Work 2.3 / Method 边界 | 位宽相关对角加载的直接先例；必须说明 QA-OAS 的差异 |
| 4 | Scott & Tůma（2024）[20] | Related Work 2.3 | 低精度分解 breakdown 的数值分析谱系 |
| 5 | FeCAM（2023）[10] | Related Work 2.2 / 主表 | 每类协方差的原型基线；区分 FeCAM 与 FeCAM-Shared |
| 6 | RanPAC（2023）[11] | Related Work 2.2 / E0 讨论 | 随机投影的代表；限定 E0 的适用范围 |
| 7 | O-FSCIL（2024）[4] | Related Work 2.1 / 音频实验 | MCU few-shot CL 的直接先例；`mJ/class` 口径 |
| 8 | LifeLearner（2023）[1] | Related Work 2.1 | MCU/edge CL 系统级代表；回放/元学习路线 |
| 9 | Structured Sparse BP（2024）[5] | Related Work 2.1 | MCU 上稀疏梯度 + latent replay 的直接对照 |
| 10 | GACL（2024）[13] | Related Work 2.2 | 解析 CL 的闭式等价性；与二阶 LDA 区分 |
| 11 | DS-AL（2024）[12] | Related Work 2.2 | 解析 CL 的相位不变性；DS-AL/GACL 谱系 |
| 12 | TinyTrain（2024）[7] | Related Work 2.1 | 1 MB 级端侧训练；说明 TinyACL 的 256 KB 更窄 |

### 9.2 最可能被审稿人拿来质疑的六篇

| 审稿人可能的说法 | 应该引用的文献 | 建议的回应方式 |
| :--- | :--- | :--- |
| “CORE-ACL 已经在做内存预算的解析 CL，你的内存优势在哪里？” | [17] | 强调 35.9 MiB vs 127.8–162.5 KB；随机码 M≫D vs 原生 M=D；ViT-B/16 + MiB 级状态 vs INT8 极小骨干；CORE-ACL 摘要未涉及定点 Cholesky/Flash XIP/MCU 能耗 |
| “LoRanPAC 已经用低秩随机特征解决病态问题，你为什么需要 Wigner 项？” | [14] | LoRanPAC 处理的是 lifted feature 的条件数，并在高维 lifted feature 上做 SVD 截断；TinyACL 处理的是**协方差充分统计量的量化噪声**，且状态只有 Q7/Q15 固定点，不在 MCU 上维护 lifted feature 的 SVD 因子 |
| “低比特 Cholesky 的对角加载早有工作，你的 QA-OAS 新在哪里？” | [19][20][21] | 承认对角加载不是新概念；新在**把量化底噪的谱边界写成 D、b、N、‖S‖∞ 的闭式函数**，与 OAS 相加，并在流式 LDA、打包下三角和 MCU 上验证；同时说明概率性而非最坏情况保证 |
| “FeCAM 的每类协方差强得多，你为何只比 FeCAM-Shared？” | [10] | 明确 FeCAM 原版每类协方差在 256 KB 下 OOM；FeCAM-Shared 是受约束的共享协方差基线；不要暗示 TinyACL 击败原版 FeCAM |
| “O-FSCIL 已经在 MCU 上做在线 CL，你只是把模型换成了二阶？” | [4] | O-FSCIL 是一阶原型、few-shot、GAP9；TinyACL 是零重叠/类增量、二阶协方差、定点 Cholesky、Q7/Q15 位宽稳定性；同时承认 O-FSCIL 在 MCU 部署和 `mJ/class` 指标上的先例 |
| “随机投影在 RanPAC/CORE-ACL 里明明有效，你的 E0 负结果是不是以偏概全？” | [11][14][17] | 把 E0 限定在“固定线性 RP + M>D + 低秩/分块压缩 + ≤256 KB”；说明 MiB 级预算下结论相反；在论文中给出预算区间，而不是普适结论 |

### 9.3 不能写与建议改写

| 不建议的写法 | 建议的写法 |
| :--- | :--- |
| “首个在 MCU 上实现持续学习的系统” | “据本轮检索，未见在 ≤256 KB SRAM 上同时实现头端二阶解析 CL、Q7/Q15 定点协方差与 Cholesky 稳定性的公开工作；本文实现……”（限定年份、检索范围、关键条件） |
| “随机投影扩维无效” | “在固定线性 RP、M>D、低秩压缩和 ≤256 KB 预算下，扩维不优；在 MiB 级预算与更高维特征上，RP 可能有益（[11][14][17]）” |
| “Wigner 边界保证 Cholesky 成功” | “在均匀独立量化近似下给出概率性谱边界；用 2× 安全裕量在 1,320 次求解中实现 0 次初始失败；这不是 worst-case 确定性保证” |
| “本文首次提出位宽感知的正则化” | “位宽相关对角加载已有数值分析先例 [19][20][21]；本文将其具体化为协方差量化底噪的闭式项，并与 OAS 结合用于流式 LDA” |
| “我们超过了 FeCAM” | “在共享协方差、≤256 KB 的受约束设定下与 FeCAM-Shared 比较；原版 FeCAM 的每类协方差作为不可行的上界对照 [10]” |
| “O-FSCIL 不如我们” | “O-FSCIL† 是仅头端的简化复现；原版 O-FSCIL 的一阶原型 + GAP9 部署是 MCU few-shot 的独立证据 [4]” |
| “CORE-ACL 与本文无关” | “CORE-ACL 是 MiB 级 memory-budgeted ACL；本文与其正交之处在于 KB 级 MCU、原生维、定点 Cholesky 与 Flash XIP” |

### 9.4 可直接改写的 Related Work 定位句（英文，供起草）

1. “Unlike replay- or gradient-based MCU continual learning systems [1][4][5], TinyACL updates only a closed-form second-order classifier head and stores no exemplars.”
2. “Recent analytic continual learning methods reduce memory at the MiB–GiB scale [14][17][18]; we target the 128–256 KB SRAM regime, where fixed-point covariance quantization rather than random expansion is the dominant constraint.”
3. “Bit-width-dependent diagonal loading for Cholesky factorization is not new [19][20][21]; our contribution is a covariance-specific quantization-noise floor derived from the Wigner edge and combined with OAS in a streaming LDA head.”

> 注意：第 2 句中的 “128–256 KB” 是 TinyACL 的目标区间；实际证据目前是 H7A3 的 120.26–154.60 KB 静态 RAM 与 F412 的待测规划，不应在正文中暗示 F412 已完成。相关口径应严格以 [phase3_stage_report.md](phase3_stage_report.md) 为准。

---

## 10. 开放问题与下一步检索/实验

1. **理论闭环**：完成 A7（Wigner-only、`c_q=1.5`）与 A8（理论谱边界 vs 实测 λ_min），并检查有限 D、Tracy–Widom 外溢、非 i.i.d. 量化误差；把“概率性边界”写清楚。与 [19] 的对角加载、[23] 的自适应精度 Cholesky 做界面对比。
2. **对标 CORE-ACL**：在论文中加入一段“资源档位不可比”的说明，必要时做一个小规模 MiB 级 sanity check，证明同一随机投影在充足预算下确实有收益，以支撑“E0 结论是预算条件性的”。
3. **音频主场景**：将 KWS 的 `mJ/enroll`、零重叠 20 词 Last/AIA、端到端时延与 O-FSCIL 的 12 mJ/class 对齐；说明与 DE-KWS、Self-learning KWS 的协议差异。
4. **系统测量**：F412 的 256 KB 端到端、INA219 能耗、100 次掉电注入、F411 的 128 KB 档与 WCET 分布。参考文献已经表明，系统论文的审稿预期不仅是精度，还包括内存层次、能耗和确定性延迟 [1][2][4][7]。
5. **文献更新**：关注 2026 年预印本的正式录用版本；尤其 CORE-ACL、TESSAL、Kulkarni et al. 的后续版本。若其中的公式或资源数字变化，应同步更新本文和论文引用。
6. **尚未检索的方向**：片上 NOR Flash 的 XIP 性能、嵌入式文件系统掉电一致性、Cortex-M4F 定点 Cholesky 的周期级 WCET、以及与 2026 年更多 “memory-budgeted ACL” 预印本的交叉。这些方向与本项目工程强相关，但本轮未作为主清单展开。

---

## 11. 结论：三个 RQ 的回答

**RQ1**：2023–2026 年确实出现了 O-FSCIL、LifeLearner、Structured Sparse BP、TinyTrain 等 MCU/嵌入式持续学习系统，但它们分别依赖一阶原型、meta-rehearsal、稀疏梯度 + latent replay、稀疏微调；没有一篇**明确报告**在 ≤256 KB SRAM 上完成“冻结 INT8 骨干 + 头端二阶协方差 + 定点 Cholesky 零失败 + Flash XIP”的组合。TinyACL 的空白是真实的，但必须用“条件明确的检索结论”来表达，不能写成泛泛的“首个 MCU 持续学习”。

**RQ2**：解析 CL 在 2023–2026 年从原型/最小二乘推进到了随机投影、低秩特征、广义解析学习、闭式特征适应和内存预算；CORE-ACL 与 LoRanPAC 是最接近 2026 年前沿的工作。但它们的资源档位是 MiB–GB，不是 KB。TinyACL 的 E0 “RP 负结果”应被限定为固定线性 RP + 低秩压缩 + ≤256 KB 的结论；在 MiB 级预算下，已有相反证据。TinyACL 的差异化应落在“极小预算下的定点二阶数值稳定性与系统闭环”。

**RQ3**：低比特 Cholesky 的对角加载、概率误差分析和 breakdown 规避已有直接工作；Zhang & Lyashev（2024）、Scott & Tůma（2024）、Osinsky et al.（2024）是最重要的对照。TinyACL 可以主张的是一个更窄的命题：**在均匀独立量化近似下，用 Wigner 半圆律给出协方差量化底噪的闭式谱边界，并与 OAS 相加，形成跨位宽、跨模态的流式 LDA 收缩**。但不能主张“首次位宽感知对角加载”，也不能把 `c_q=2` 说成 worst-case 保证。A7/A8 与有限维、非 i.i.d. 的讨论，是这一命题成立的前提。

---

## 12. 参考文献（主清单 26 篇，均为 2023–2026）

[1] Young D. Kwon, Jagmohan Chauhan, Hong Jia, Stylianos I. Venieris, Cecilia Mascolo. **LifeLearner: Hardware-Aware Meta Continual Learning System for Embedded Computing Platforms.** ACM SenSys 2023. DOI: [10.1145/3625687.3625804](https://doi.org/10.1145/3625687.3625804). arXiv: [2311.11420](https://arxiv.org/abs/2311.11420).

[2] Xinyue Ma, Suyeon Jeong, Minjia Zhang, Di Wang, Jonghyun Choi, Myeongjae Jeon. **Cost-effective On-device Continual Learning over Memory Hierarchy with Miro.** ACM MobiCom 2023. DOI: [10.1145/3570361.3613297](https://doi.org/10.1145/3570361.3613297). arXiv: [2308.06053](https://arxiv.org/abs/2308.06053).

[3] Shivam Aggarwal, Kuluhan Binici, Tulika Mitra. **Chameleon: Dual Memory Replay for Online Continual Learning on Edge Devices.** IEEE Transactions on Computer-Aided Design of Integrated Circuits and Systems (TCAD), 2024. DOI: [10.1109/TCAD.2023.3347640](https://doi.org/10.1109/TCAD.2023.3347640).

[4] Yoga Esa Wibowo, Cristian Cioflan, Thorir Mar Ingolfsson, Michael Hersche, Leo Zhao, Abbas Rahimi, Luca Benini. **12 mJ per Class On-Device Online Few-Shot Class-Incremental Learning.** IEEE DATE 2024. DOI: [10.23919/DATE58400.2024.10546598](https://doi.org/10.23919/DATE58400.2024.10546598). arXiv: [2403.07851](https://arxiv.org/abs/2403.07851).

[5] Francesco Paissan, Davide Nadalini, Manuele Rusci, Alberto Ancilotto, Francesco Conti, Luca Benini, Elisabetta Farella. **Structured Sparse Back-propagation for Lightweight On-Device Continual Learning on Microcontroller Units.** IEEE/CVF CVPR Workshops (CVPRW) 2024. DOI: [10.1109/CVPRW63382.2024.00222](https://doi.org/10.1109/CVPRW63382.2024.00222).

[6] Ligeng Zhu, Lanxiang Hu, Ji Lin, Wei-Ming Chen, Wei-Chen Wang, Chuang Gan, Song Han. **PockEngine: Sparse and Efficient Fine-tuning in a Pocket.** IEEE/ACM MICRO 2023. DOI: [10.1145/3613424.3614307](https://doi.org/10.1145/3613424.3614307).

[7] Young D. Kwon, Rui Li, Stylianos I. Venieris, Jagmohan Chauhan, Nicholas D. Lane, Cecilia Mascolo. **TinyTrain: Resource-Aware Task-Adaptive Sparse Training of DNNs at the Data-Scarce Edge.** ICML 2024. arXiv: [2307.09988](https://arxiv.org/abs/2307.09988).

[8] Shuai Zhu, Thiemo Voigt, Fatemeh Rahimian, JeongGil Ko. **On-device Training: A First Overview on Existing Systems.** ACM Transactions on Sensor Networks, 2024. DOI: [10.1145/3696003](https://doi.org/10.1145/3696003).

[9] Shriyank Somvanshi, Md Monzurul Islam, Gaurab Chhetri, et al. **From Tiny Machine Learning to Tiny Deep Learning: A Survey.** ACM Computing Surveys, 2025. DOI: [10.1145/3776588](https://doi.org/10.1145/3776588).

[10] Dipam Goswami, Yuyang Liu, Bartłomiej Twardowski, Joost van de Weijer. **FeCAM: Exploiting the Heterogeneity of Class Distributions in Exemplar-Free Continual Learning.** NeurIPS 2023. DOI: [10.52202/075280-0288](https://doi.org/10.52202/075280-0288). arXiv: [2309.14062](https://arxiv.org/abs/2309.14062).

[11] Mark D. McDonnell, Dong Gong, Amin Parvaneh, Ehsan Abbasnejad, Anton van den Hengel. **RanPAC: Random Projections and Pre-trained Models for Continual Learning.** NeurIPS 2023. DOI: [10.52202/075280-0526](https://doi.org/10.52202/075280-0526). arXiv: [2307.02251](https://arxiv.org/abs/2307.02251).

[12] Huiping Zhuang, Run He, Kai Tong, Ziqian Zeng, Cen Chen, Zhiping Lin. **DS-AL: A Dual-Stream Analytic Learning for Exemplar-Free Class-Incremental Learning.** AAAI 2024. DOI: [10.1609/aaai.v38i15.29670](https://doi.org/10.1609/aaai.v38i15.29670).

[13] Huiping Zhuang, Yizhu Chen, Di Fang, Run He, Kai Tong, Hongxin Wei, Ziqian Zeng, Cen Chen. **GACL: Exemplar-Free Generalized Analytic Continual Learning.** NeurIPS 2024. DOI: [10.52202/079017-2641](https://doi.org/10.52202/079017-2641).

[14] Liangzu Peng, Juan Elenter, Joshua Agterberg, Alejandro Ribeiro, René Vidal. **LoRanPAC: Low-rank Random Features and Pre-trained Models for Bridging Theory and Practice in Continual Learning.** ICLR 2025. arXiv: [2410.00645](https://arxiv.org/abs/2410.00645).

[15] Saleh Momeni, Changnan Xiao, Bing Liu. **AnaCP: Toward Upper-Bound Continual Learning via Analytic Contrastive Projection.** NeurIPS 2025. DOI: [10.52202/085713-2444](https://doi.org/10.52202/085713-2444).

[16] Alejandro Dopico-Castro, Oscar Fontenla-Romero, Bertha Guijarro-Berdiñas, Amparo Alonso-Betanzos. **CIFNet: An Analytic Neural Learning Framework for Efficient and Calibrated Class-Incremental Learning.** arXiv: [2509.11285](https://arxiv.org/abs/2509.11285), 2025 (v2: 2026). Preprint.

[17] Elena Voss, Pixel Nomand, Marcus Hale, Sofia Reyes. **Variance Restoration over Covariance Rank: Memory-Budgeted Analytic Continual Learning（CORE-ACL）.** arXiv: [2611.23040](https://arxiv.org/abs/2611.23040), 2026. Preprint; 作者与最终录用信息请在投稿前复核.

[18] Owen Whitaker, Meilin Chen, Arjun Subramanian, Clara Lindholm, Henrik Solberg. **TESSAL: Chain Tensor-Sketched Deep Analytic Continual Learning.** arXiv: [2611.36006](https://arxiv.org/abs/2611.36006), 2026. Preprint.

[19] Z. Zhang, V. Lyashev. **Regularized Cholesky decomposition method for finite bit width computing.** Siberian Electronic Mathematical Reports, 21(2): A70–A81, 2024. DOI: [10.33048/semi.2024.21.A04](https://doi.org/10.33048/semi.2024.21.A04).

[20] Jennifer Scott, Miroslav Tůma. **Avoiding Breakdown in Incomplete Factorizations in Low Precision Arithmetic.** ACM Transactions on Mathematical Software, 2024. DOI: [10.1145/3651155](https://doi.org/10.1145/3651155).

[21] Alexander Osinsky, Roman Bychkov, Mikhail Trefilov, Vladimir Lyashev, Andrey Ivanov. **Probabilistic Examination of Least Squares Error in Low-Bitwidth Cholesky Decomposition.** IEEE DSPA 2024. DOI: [10.1109/DSPA60853.2024.10510135](https://doi.org/10.1109/DSPA60853.2024.10510135).

[22] Junren Chen, Michael K. Ng, Di Wang. **Quantizing Heavy-Tailed Data in Statistical Estimation: (Near) Minimax Rates, Covariate Quantization, and Uniform Recovery.** IEEE Transactions on Information Theory, 2023. DOI: [10.1109/TIT.2023.3329240](https://doi.org/10.1109/TIT.2023.3329240).

[23] Sudhanva Kulkarni, James W. Demmel, Laura Grigori. **Adaptive Precision Cholesky with Error Guarantees.** arXiv: [2611.19687](https://arxiv.org/abs/2611.19687), 2026. Preprint.

[24] Tianyi Peng, Yang Xiao. **Dark Experience for Incremental Keyword Spotting.** IEEE ICASSP 2025. DOI: [10.1109/ICASSP49660.2025.10890228](https://doi.org/10.1109/ICASSP49660.2025.10890228). arXiv: [2409.08153](https://arxiv.org/abs/2409.08153).

[25] Manuele Rusci, Francesco Paci, Marco Fariselli, Eric Flamand, Tinne Tuytelaars. **Self-Learning for Personalized Keyword Spotting on Ultralow-Power Audio Sensors.** IEEE Internet of Things Journal, 2025 (online 2024). DOI: [10.1109/JIOT.2024.3515143](https://doi.org/10.1109/JIOT.2024.3515143).

[26] Quynh Nguyen-Phuong Vu, Luciano Sebastian Martinez-Rau, Yuxuan Zhang, Nho-Duc Tran, Bengt Oelmann, Michele Magno, Sebastian Bader. **Efficient Continual Learning in Keyword Spotting using Binary Neural Networks.** IEEE Sensors Applications Symposium (SAS) 2025. DOI: [10.1109/SAS65169.2025.11105106](https://doi.org/10.1109/SAS65169.2025.11105106). arXiv: [2505.02469](https://arxiv.org/abs/2505.02469).

---

## 附录：窗口外但 Methods/Related Work 仍需保留的基石（不计入 26 篇）

以下工作早于 2023 年，但按用户“2023–2026 关键文献”的要求不纳入主清单；它们仍是 TinyACL 方法的直接前置，建议在正文中保留引用并在引用年份上如实呈现：

| 基石 | 用途 |
| :--- | :--- |
| Deep SLDA（Hayes & Kanan, CVPRW 2020） | 流式二阶判别头端；TinyACL 的主同源基线 |
| ACIL（NeurIPS 2022） | 解析类增量学习的代表性前身；TinyACL 骨架中的 ACIL 谱系 |
| OAS（Chen et al., IEEE TSP 2010） | 闭式收缩估计；QA-OAS 的统计项来源 |
| Welford（1962）/ Chan et al.（1979） | 在线均值/散度合并恒等式；PSD 累加的数学基础 |
| Wigner（1955/1958） | 随机矩阵半圆律；QA-OAS 的谱边界来源 |
| Higham（2002 及后续） | 舍入误差与数值稳定性分析；本文只把它作为背景，2023–2026 的直接延伸见 [19]–[23] |
| MCUNetV2（2021）、MCUNetV3（2022）、TTE（2022） | 早期 TinyML 推理/端侧训练系统；本报告聚焦 2023–2026 的后续系统工作 [6]–[9] |

> **引用边界提醒**：TinyACL 论文的 “Related Work” 可以同时包含 2023 年前后的基石与 2023–2026 的新工作；但本次检索报告的主清单严格限定在 2023–2026。若在 rebuttal 中声称“最近工作没有覆盖某点”，应明确写出检索日期、数据库与检索词，并避免把“本轮未检得”写成“领域不存在”。

---

## 13. Gate R56-D3 核验增补（2026-12-21：12 篇最小核心集 + 10 篇同伴/基石全网核验与 BibTeX 入库）

> **核验状态**：✅ **PASS**（独立逐篇复核出版页、arXiv、ACM DL、IEEE Xplore、NeurIPS/ICLR/AAAI/ICML 官网与 Math-Net.Ru）；标准 BibTeX 已导出至 [`paper_assets/references_r56_verified.bib`](../paper_assets/references_r56_verified.bib)（共 22 条）。  
> **与正文同步说明**：上文 §9.4 与 §10 中 2026-12-16 的早期状态提示（“F412 待测 / A7/A8 未完成 / Q7 未上硅”）均已于 2026-12-21 在 [`docs/phase4_stage_report.md`](phase4_stage_report.md) 与 [`docs/board_f412_results.md`](board_f412_results.md) 中全部闭环完成；文中早期记号 `‖S‖_∞` 在正式论文与现行 SSOT 中已统一修正为 entrywise max 范数 $\|S\|_{\max}$。

| 优先级 | BibTeX Key | 文献简称与核验结果（作者 / Venue / 标识符） | 核验勘误与论文放置位置 |
| :---: | :--- | :--- | :--- |
| **1** | `voss2026coreacl` | **CORE-ACL** — Voss, Nomand, Hale, Reyes (2026, `arXiv:2611.23040` preprint) | ✅ 已核实 UW–Madison/UW 预印本；定稿前复核录用 venue；放 Intro & RW 2.2 |
| **2** | `peng2025loranpac` | **LoRanPAC** — Peng, Elenter, Agterberg, Ribeiro, Vidal (ICLR 2025, `arXiv:2410.00645`) | ✅ 全字段核实；放 RW 2.2（与 E0 线性 RP 边界对话） |
| **3** | `zhang2024regularized` | **Zhang & Lyashev** — *Sib. Electron. Math. Rep.* 21(2):A70–A81 (2024, `10.33048/semi.2024.21.A04`) | ✅ Math-Net.Ru 核实；放 RW 2.3 & Method（区分对角加载先例） |
| **4** | `scott2024avoiding` | **Scott & Tůma** — *ACM TOMS* 50(2):Art. 9 (2024, `10.1145/3651155`, `arXiv:2401.17957`) | ✅ 勘误并修正作者拼写 `Tûma → Tůma` 及卷期号 `50(2):9`；放 RW 2.3 |
| **5** | `goswami2023fecam` | **FeCAM** — Goswami, Liu, Twardowski, van de Weijer (NeurIPS 2023, `arXiv:2309.14062`) | ✅ NeurIPS 官网核实；放 RW 2.2 & 主表（明确区分 `FeCAM-Shared`） |
| **6** | `mcdonnell2023ranpac` | **RanPAC** — McDonnell, Gong, Parvaneh, Abbasnejad, van den Hengel (NeurIPS 2023, `arXiv:2307.02251`) | ✅ NeurIPS 官网核实；放 RW 2.2 & E0 边界声明 |
| **7** | `wibowo2024ofscil` | **O-FSCIL** — Wibowo et al. (IEEE DATE 2024, `10.23919/DATE58400.2024.10546598`, `arXiv:2403.07851`) | ✅ 全字段核实；放 RW 2.1 & 硬件/音频主表 |
| **8** | `kwon2023lifelearner` | **LifeLearner** — Kwon, Chauhan, Jia, Venieris, Mascolo (ACM SenSys 2023, `10.1145/3625687.3625804`) | ✅ DOI 与作者核实；放 RW 2.1 |
| **9** | `paissan2024structured` | **Structured Sparse BP** — Paissan et al. (CVPRW 2024, `10.1109/CVPRW63382.2024.00222`) | ✅ OpenReview / IEEE DOI 核实；放 RW 2.1 |
| **10** | `zhuang2024gacl` | **GACL** — Zhuang et al. (NeurIPS 2024, `10.52202/079017-2641`) | ✅ NeurIPS 官网核实；放 RW 2.2（与流式 LDA 范式区分） |
| **11** | `zhuang2024dsal` | **DS-AL** — Zhuang et al. (AAAI 2024, `10.1609/aaai.v38i15.29670`) | ✅ AAAI 官网核实；放 RW 2.2 |
| **12** | `kwon2024tinytrain` | **TinyTrain** — Kwon et al. (ICML 2024, `arXiv:2307.09988`) | ✅ ICML 官网核实；放 RW 2.1 |
| **同伴 13–16** | `osinsky2024probabilistic`, `kulkarni2026adaptive`, `peng2025dekws`, `whitaker2026tessal` | **Osinsky (DSPA 2024, `arXiv:2404.05082`)**、**Kulkarni/Demmel/Grigori (`arXiv:2611.19687`)**、**DE-KWS (ICASSP 2025, `arXiv:2409.08153`)**、**TESSAL (`arXiv:2611.36006`)** | ✅ 全部独立核实；补充 `arXiv:2404.05082` 与 KWS / 低精度 Cholesky 前沿对照 |
| **基石 17–22** | `hayes2020deepslda`, `zhuang2022acil`, `chen2010oas`, `chan1983algorithms`, `higham2002accuracy`, `wigner1958distribution` | **Deep SLDA (CVPRW 2020)**、**ACIL (NeurIPS 2022)**、**OAS (IEEE TSP 2010)**、**Chan–Golub–LeVeque (Am. Stat. 1983)**、**Higham (SIAM 2002)**、**Wigner (Ann. Math. 1958)** | ✅ 补全全部精确页码、卷期与 DOI（修正 Chan 1983 正式刊名题名） |
